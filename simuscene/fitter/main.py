"""
SimuScene stage-2 / S1: FDP object fitter (FoundationPose-refiner initialisation).

For every scene, loads the per-object SAM3D meshes (<stage>/<mesh_source>/<id>/
sam3d.glb + transforms.pkl), runs the FDP initialisation (pre-FDP multistart
alignment + FoundationPose refiner with best-of-last-K pose selection and an
isotropic scale retry, rotation/translation only = ``fdp-noscale``) against the
input view, and writes the result as

    <stage>/post_mesh_fitting/<exp_name>/final/<id>/optimized_mesh.glb
                                                   /optimized_transform.pkl

Only the ``--dump_init_as_final`` path is supported: the FDP initialisation is
written directly as the final pose (no gradient-based optimisation).

Usage:
    python main.py --batch_dir <RUN_ROOT> --stage_dir stage2_input_v3 \
        --exp_name <exp>_fdp_only --mesh_source meshes --init-mode fdp-noscale \
        --only_input_view --fdp-mode single --enable-initial-alignment \
        --collider-cache-dir-name vhacd_cache --collider-threshold 100000 \
        --collider-gemini-threshold 200000 --n_gpu 1 --cur_idx 0 --force_rerun
"""

import sys
import argparse
import json
import shutil
from pathlib import Path
from typing import Optional

import yaml
import torch

from data_loader import ObjectFitterDataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root (for simuscene.*)
from simuscene.common.scene_distributor import get_scene_dirs


# =============================================================================
# Configuration
# =============================================================================

def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from yaml file."""
    default_config_path = Path(__file__).parent / "default_config.yaml"
    with open(default_config_path, 'r') as f:
        config = yaml.safe_load(f)
    if config_path is not None and config_path.exists():
        with open(config_path, 'r') as f:
            custom_config = yaml.safe_load(f)
        config = deep_merge(config, custom_config)
    return config


def deep_merge(base: dict, override: dict) -> dict:
    """Deep merge two dictionaries."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def run_optimization(
    config: dict,
    scene_dir: Path,
    exp_name: str,
    verbose: bool = False,
    only_input_view: bool = True,
    object_ids: Optional[list] = None,
):
    """FDP initialisation, saved directly as the final result (``dump_init_as_final``)."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Experiment: {exp_name}")

    # ==== Only-input-view mode config overrides ====
    # When only_input_view is enabled, we have no novel views, so:
    # - Strengthen geometric constraints (PCD depth) for better single-view fitting
    # - Add asymmetric mask loss (penalize under-rendering more than over-rendering)
    if only_input_view:
        print("\n=== Applying only-input-view config overrides ===")

        # 1. PCD depth: stronger weight for better depth alignment
        if 'pcd_depth' in config['loss']:
            config['loss']['pcd_depth']['weight'] = 5.0
            print("  PCD depth: weight=5.0 (was 3.0)")

        # 2. Asymmetric mask loss: penalize under-rendering more than over-rendering
        if 'mask_loss' in config['loss']:
            config['loss']['mask_loss']['asymmetric'] = {
                'enabled': True,
                'over_weight': 0.5,   # Lower penalty for over-rendering (protrusion)
                'under_weight': 2.0,  # Higher penalty for under-rendering (needs fill)
            }
            print("  Mask loss: asymmetric enabled (over=0.5x, under=2.0x)")

    # ==== Output directory ====
    output_base_dir = scene_dir / config['logging']['output_subdir']

    # ==== Resolve stage-relative paths (scene_dir is <scene>/<stage_dir>) ====
    _stage_dir_name = config['data'].get('stage_dir_name', 'stage2_input')
    _mesh_source = config['data'].get('mesh_source', 'meshes')
    if scene_dir.name == _stage_dir_name:
        _stage_root = scene_dir          # already at stage dir
    else:
        _stage_root = scene_dir / _stage_dir_name

    vlm_source_mesh_root = _stage_root / _mesh_source

    # ==== Resolve collider cache promotion params (optional) ====
    # See logger.save_final_results(): when set, fitter promotes canonical
    # CoACD/VHACD parts → world-space coacd_world/ alongside optimized_mesh.glb
    # so the simulator's load_world_parts_if_fresh fast-path hits.
    _collider_cache_dir_name = config.get('_cli_options', {}).get('collider_cache_dir_name', None)
    _collider_threshold = config.get('_cli_options', {}).get('collider_threshold', None)
    _collider_gemini_threshold = config.get('_cli_options', {}).get('collider_gemini_threshold', None)
    collider_cache_dir = (
        _stage_root / _collider_cache_dir_name
        if _collider_cache_dir_name else None
    )
    _nvs_mode_for_save = config.get('data', {}).get('nvs_mode', False)

    def _save_final_kwargs():
        """Build the kwargs spread into every save_final_results call.

        Lazily reads gemini_obj_ids_for_save (hoisted right after
        load_input_meshes) so the collider promotion picks the right
        threshold per object.
        """
        return dict(
            source_mesh_root=vlm_source_mesh_root,
            collider_cache_dir=collider_cache_dir,
            collider_threshold=_collider_threshold,
            collider_gemini_threshold=_collider_gemini_threshold,
            gemini_obj_ids=gemini_obj_ids_for_save,
            nvs_mode=_nvs_mode_for_save,
        )

    # ==== Pass only_input_view to config ====
    config['data']['only_input_view'] = only_input_view

    # ==== Save config ====
    output_dir = output_base_dir / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'config.yaml', 'w') as f:
        yaml.dump(config, f)

    # ==== Load data ====
    print("\n=== Loading Data ===")
    data_loader = ObjectFitterDataLoader(scene_dir, config)

    object_states = data_loader.load_input_meshes()
    if not object_states:
        print("No objects to optimize")
        return

    # Eagerly load gemini classification (NVS-1-indexed set) so collider cache
    # promotion on save_final_results can pick the right threshold even when
    # the init/optimization path doesn't load it itself (e.g. dump_init_as_final
    # without --init-mode). Empty set if mesh_mapping.json missing.
    try:
        _mm_for_save = data_loader.load_mesh_mapping()
        gemini_obj_ids_for_save = _mm_for_save.get('gemini_obj_ids', set())
    except Exception:
        gemini_obj_ids_for_save = set()

    # Filter to specific objects if requested (for parallel FDP)
    if object_ids is not None:
        object_ids_set = set(object_ids)
        filtered = {k: v for k, v in object_states.items() if k in object_ids_set}
        print(f"  --object_ids filter: {len(filtered)}/{len(object_states)} objects "
              f"(requested {sorted(object_ids_set)}, found {sorted(filtered.keys())})")
        object_states = filtered
        if not object_states:
            print("No matching objects after filter")
            return

    if not only_input_view:
        raise ValueError("Only --only_input_view is supported in this release")
    print("--only_input_view: skipping novel view camera loading")
    input_camera = data_loader.load_input_camera_and_mask()

    from logger import snapshot_object_states

    init_config = config.get('initialization', {})
    init_mode = init_config.get('init_mode', 'default')
    if init_mode != 'fdp-noscale':
        raise ValueError(f"Only init_mode='fdp-noscale' is supported in this release (got {init_mode!r})")
    if not init_config.get('enabled', False):
        raise ValueError("initialization.enabled must be true")

    print("\n=== Running Initialization ===")
    # sv-sam3d (mesh_source='meshes'): use MoGe (depth, K) — same source the mesh was positioned with.
    mesh_source = config['data'].get('mesh_source', 'meshes')
    input_depth, input_depth_intrinsics, _ = data_loader.load_input_depth()
    print(f"Loaded MoGe input depth for initialization: {input_depth.shape}")

    # Gemini (empty-image) objects: identified via mesh_mapping.json
    mesh_mapping = data_loader.load_mesh_mapping()
    gemini_obj_ids = mesh_mapping['gemini_obj_ids']

    # Load Gemini depth, mask, and RGB if Gemini meshes exist
    gemini_depth = None
    gemini_mask = None
    gemini_rgb = None
    if gemini_obj_ids:
        gemini_result = data_loader.load_gemini_depth()
        if gemini_result is not None:
            gemini_depth, _, _ = gemini_result
        gemini_mask = data_loader.load_gemini_mask(gemini_obj_ids)
        # Load Gemini RGB (filled.png = inpainted empty image with Gemini objects)
        gemini_rgb_path = data_loader.scene_dir.parent / 'gemini_empty_img' / '0' / 'filled.png'
        if gemini_rgb_path.exists():
            import cv2 as _cv2
            gemini_rgb_bgr = _cv2.imread(str(gemini_rgb_path))
            if gemini_rgb_bgr is not None:
                gemini_rgb = _cv2.cvtColor(gemini_rgb_bgr, _cv2.COLOR_BGR2RGB)
                print(f"  Loaded Gemini RGB: {gemini_rgb_path}")

    fdp_object_states = object_states
    fdp_gemini_ids = gemini_obj_ids

    # ==== Dump init config + routing decision for debugging ====
    init_dump_dir = output_dir / 'initialization'
    init_dump_dir.mkdir(parents=True, exist_ok=True)
    with open(init_dump_dir / 'full_config.yaml', 'w') as _f:
        yaml.dump(config, _f, default_flow_style=False, sort_keys=False)
    with open(init_dump_dir / 'init_config.yaml', 'w') as _f:
        yaml.dump(init_config, _f, default_flow_style=False, sort_keys=False)
    _routing = {
        'init_mode': init_mode,
        'dump_init_as_final': True,
        'all_obj_ids': sorted(int(k) for k in object_states.keys()),
        'gemini_obj_ids': sorted(int(k) for k in gemini_obj_ids),
        'fdp_obj_ids': sorted(int(k) for k in fdp_object_states.keys()),
        'fdp_gemini_ids': sorted(int(k) for k in fdp_gemini_ids),
        'pre_init_translations': {
            int(oid): os.translation.detach().cpu().numpy().tolist()
            for oid, os in object_states.items()
        },
    }
    with open(init_dump_dir / 'init_routing.json', 'w') as _f:
        json.dump(_routing, _f, indent=2)

    _ps_cfg = (config.get('fdp', {}) or {}).get('pose_selection', {}) or {}
    _sa_cfg = (config.get('fdp', {}) or {}).get('scale_adjust', {}) or {}
    _ia_cfg = (config.get('fdp', {}) or {}).get('initial_alignment', {}) or {}

    # Snapshot state BEFORE initial alignment (used by the optional FDP viz only).
    pre_align_snapshot = snapshot_object_states(fdp_object_states)
    per_view_states = None

    # ---- Pre-FDP rough (t, s) alignment (gd_multistart), enabled by --enable-initial-alignment ----
    if _ia_cfg.get('enable', False) and input_depth is not None:
        from fdp.initial_alignment import run_initial_alignment_pass
        try:
            _ia_result = run_initial_alignment_pass(
                object_states=fdp_object_states,
                input_depth=input_depth,
                input_intrinsics=input_depth_intrinsics,
                data_loader=data_loader,
                mesh_source=mesh_source,
                pose_source=getattr(data_loader, 'nvs_pose_source', None),
                stage_dir_name=config['data'].get('stage_dir_name', 'stage2_input'),
                method=str(_ia_cfg.get('method', 'icp')),
                n_iter=int(_ia_cfg.get('n_iter', 50)),
                target_subsample=int(_ia_cfg.get('target_subsample', 2000)),
                scale_reg_alpha=float(_ia_cfg.get('scale_reg_alpha', 0.3)),
                scale_reg_lambda=float(_ia_cfg.get('scale_reg_lambda', 1.0)),
                gd_lr=float(_ia_cfg.get('gd_lr', 0.01)),
                gd_scale_lr=(float(_ia_cfg['gd_scale_lr'])
                             if _ia_cfg.get('gd_scale_lr') is not None else None),
                multistart_factors=tuple(_ia_cfg.get('multistart_factors', [1.0, 0.75, 0.5])),
                multistart_selection=str(_ia_cfg.get('multistart_selection', 'combined')),
                multistart_coverage_metric=str(_ia_cfg.get('multistart_coverage_metric', 'recall')),
                multistart_iou_weight=float(_ia_cfg.get('multistart_iou_weight', 0.5)),
                multistart_bi_w_t2m=float(_ia_cfg.get('multistart_bi_w_t2m', 1.0)),
                multistart_bi_w_m2t=float(_ia_cfg.get('multistart_bi_w_m2t', 0.2)),
                rollback_if_worse=bool(_ia_cfg.get('rollback_if_worse', True)),
                trim_ratio=float(_ia_cfg.get('trim_ratio', 0.0)),
                min_visible_verts=int(_ia_cfg.get('min_visible_verts', 100)),
                output_dir=output_dir,
            )
        except Exception as _e:
            print(f"  [WARN] initial_alignment pass failed (non-fatal): {_e}")
            import traceback as _tb; _tb.print_exc()

    # ---- FoundationPose refiner ----
    if _ps_cfg.get('enable', False):
        # Selection path: best-of-last-K pose selection (Chamfer) + isotropic scale retry.
        from fdp.fdp_initialization_sel import run_fdp_initialization_sel as run_fdp_initialization
        _sel_kwargs = {
            'pose_selection_cfg': {
                'last_k': int(_ps_cfg.get('last_k', 10)),
                'noise_rel': float(_ps_cfg.get('noise_rel', 0.02)),
                'num_points': int((_ps_cfg.get('chamfer', {}) or {}).get('num_points', 2000)),
                'min_valid': int(_ps_cfg.get('min_valid', 200)),
            },
            'scale_adjust': bool(_sa_cfg.get('enable', False)),
            'scale_adjust_mv': bool(_sa_cfg.get('mv_enable', False)),
            'scale_factor_down': float(_sa_cfg.get('factor_down', 0.95)),
            'scale_factor_up': float(_sa_cfg.get('factor_up', 1.05)),
        }
    else:
        from fdp.fdp_initialization import run_fdp_initialization
        _sel_kwargs = {}
    fdp_config = dict(init_config)
    fdp_config['scale_enabled'] = False  # fdp-noscale
    run_fdp_initialization(
        object_states=fdp_object_states,
        input_camera=input_camera,
        input_depth=input_depth,
        input_intrinsics=input_depth_intrinsics,
        config=fdp_config,
        output_dir=output_dir,
        device=device,
        render_size=config['data']['render_size'],
        gemini_depth=gemini_depth,
        gemini_mask=gemini_mask,
        gemini_obj_ids=fdp_gemini_ids,
        gemini_rgb=gemini_rgb,
        data_loader=data_loader,
        skip_viz=True,
        pre_align_snapshot=pre_align_snapshot,
        per_view_states=per_view_states,
        **_sel_kwargs,
    )

    # ==== Dump post-init object states for debugging ====
    with open(init_dump_dir / 'post_init_object_states.json', 'w') as _f:
        json.dump({
            'translations': {int(oid): os.translation.detach().cpu().numpy().tolist()
                             for oid, os in object_states.items()},
            'log_bbox_scales': {int(oid): os.log_bbox_scale.detach().cpu().numpy().tolist()
                                for oid, os in object_states.items()},
        }, _f, indent=2)

    # ==== Save initialization result as final ====
    print("\n=== Saving initialization as final result ===")
    from logger import Logger
    dump_logger = Logger(
        output_dir=output_base_dir,
        config=config,
        exp_name=exp_name,
        use_wandb=False,
        verbose=verbose,
    )
    with open(init_dump_dir / 'pre_save_final_translations.json', 'w') as _f:
        json.dump({int(oid): os.translation.detach().cpu().numpy().tolist()
                   for oid, os in object_states.items()}, _f, indent=2)
    dump_logger.save_final_results(object_states, **_save_final_kwargs())

    print("=" * 60)
    print("Done! Output at:")
    print(f"  {output_dir}")
    print("=" * 60)


def process_single_scene(scene_dir: Path, args, base_config: dict):
    """Process a single scene (scene_dir = <scene>/<stage_dir>)."""
    import copy
    config = base_config.copy()
    config['data'] = base_config['data'].copy()
    config['logging'] = base_config['logging'].copy()
    config['loss'] = copy.deepcopy(base_config['loss'])
    config['data']['scene_dir'] = str(scene_dir)
    config['data']['mesh_source'] = args.mesh_source
    config['data']['stage_dir_name'] = args.stage_dir
    config['data']['nvs_camera_subdir'] = args.nvs_camera_subdir
    config['data']['nvs_pose_source'] = args.nvs_pose_source
    config['data']['no_gemini_init'] = False
    # Layout: <scene>/<stage_dir>/post_mesh_fitting/<exp_name>/
    config['data']['nvs_mode'] = True
    config['data']['video_source'] = '_nvs_videos'
    config['logging']['output_subdir'] = 'post_mesh_fitting'

    output_dir = scene_dir / config['logging']['output_subdir'] / args.exp_name
    if args.force_rerun and output_dir.exists():
        print(f"--force_rerun: Removing existing output directory: {output_dir}")
        shutil.rmtree(output_dir)

    run_optimization(
        config=config,
        scene_dir=scene_dir,
        exp_name=args.exp_name,
        verbose=args.verbose,
        only_input_view=args.only_input_view,
        object_ids=args.object_ids,
    )


def main():
    parser = argparse.ArgumentParser(description="SimuScene FDP object fitter (init-as-final)")
    parser.add_argument('--batch_dir', type=Path, required=True,
                        help='Run root containing <scene>/ directories')
    parser.add_argument('--exp_name', type=str, required=True, help='Experiment name (output subdirectory)')
    parser.add_argument('--config', type=Path, default=None, help='Optional yaml merged over default_config.yaml')
    parser.add_argument('--force_rerun', action='store_true', help='Remove existing output and start fresh')
    parser.add_argument('--backend', type=str, choices=['nvdiffrast'], default='nvdiffrast')
    parser.add_argument('--stage_dir', type=str, default='stage2_input_v3', help='Stage directory name')
    parser.add_argument('--mesh_source', type=str, default='meshes',
                        help='Mesh source directory name under <stage_dir>/')
    parser.add_argument('--n_gpu', type=int, default=1, help='Number of GPU workers')
    parser.add_argument('--cur_idx', type=int, default=0, help='Current GPU worker index (0-based)')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--init-mode', type=str, choices=['fdp-noscale'], default='fdp-noscale')
    parser.add_argument('--fdp-mode', type=str, choices=['single'], default='single',
                        help='FDP refinement mode (only single-view is supported)')
    parser.add_argument('--fdp-iterations', type=int, default=None,
                        help='Number of FDP refiner iterations (overrides config fdp_refine_iterations)')
    parser.add_argument('--enable-initial-alignment', action='store_true',
                        help='Enable the pre-FDP multistart (t, s) alignment')
    parser.add_argument('--collider-cache-dir-name', type=str, default=None,
                        help='Decomposition cache dir name under <scene>/<stage_dir>/ (e.g. vhacd_cache); '
                             'when present, canonical parts are promoted to final/<id>/coacd_world/.')
    parser.add_argument('--collider-threshold', type=float, default=None)
    parser.add_argument('--collider-gemini-threshold', type=float, default=None)
    parser.add_argument('--nvs_camera_subdir', type=str, default='pi3_wo_depth_inj')
    parser.add_argument('--nvs_pose_source', type=str, default='pi3_wo_depth_inj')
    parser.add_argument('--only_input_view', action='store_true', help='Use only the input view')
    parser.add_argument('--dump_init_as_final', action='store_true',
                        help='Accepted for compatibility; this fitter always saves the init as final')
    parser.add_argument('--object_ids', type=int, nargs='+', default=None,
                        help='Process only these object IDs (1-indexed)')
    args = parser.parse_args()

    config = load_config(args.config)
    config.setdefault('data', {})['stage_dir_name'] = args.stage_dir
    config.setdefault('rendering', {})['backend'] = args.backend
    config.setdefault('initialization', {})['init_mode'] = args.init_mode
    if args.fdp_iterations is not None:
        config['initialization']['fdp_refine_iterations'] = args.fdp_iterations
    config['initialization']['fdp_render_video'] = False
    if args.enable_initial_alignment:
        config.setdefault('fdp', {}).setdefault('initial_alignment', {})['enable'] = True
    config['initialization']['fdp_mode'] = args.fdp_mode
    config['initialization']['fuse_relative'] = False
    config['initialization']['log_crops'] = False
    config['_cli_options'] = {
        'backend': args.backend,
        'only_input_view': args.only_input_view,
        'dump_init_as_final': True,
        'mesh_source': args.mesh_source,
        'nvs_camera_subdir': args.nvs_camera_subdir,
        'nvs_pose_source': args.nvs_pose_source,
        'stage_dir': args.stage_dir,
        'collider_cache_dir_name': args.collider_cache_dir_name,
        'collider_threshold': args.collider_threshold,
        'collider_gemini_threshold': args.collider_gemini_threshold,
    }

    all_scenes = get_scene_dirs(args.batch_dir, args.n_gpu, args.cur_idx)
    scene_dirs = [s / args.stage_dir for s in all_scenes if (s / args.stage_dir / args.mesh_source).is_dir()]
    print(f"Processing {len(scene_dirs)} scenes on GPU worker {args.cur_idx}/{args.n_gpu}")
    if not scene_dirs:
        print(f"ERROR: No valid scenes found with <scene>/{args.stage_dir}/{args.mesh_source}/", file=sys.stderr)
        sys.exit(1)

    n_failed = 0
    for i, scene_dir in enumerate(scene_dirs):
        print(f"\n{'=' * 60}\n[{i + 1}/{len(scene_dirs)}] Processing: {scene_dir}\n{'=' * 60}\n")
        try:
            process_single_scene(scene_dir, args, config)
        except Exception:
            n_failed += 1
            import traceback as _tb
            tb_str = _tb.format_exc()
            print(tb_str)
            exp_dir = scene_dir / 'post_mesh_fitting' / args.exp_name
            try:
                exp_dir.mkdir(parents=True, exist_ok=True)
                (exp_dir / 'error.log').write_text(f"scene_dir: {scene_dir}\nargv: {' '.join(sys.argv)}\n{tb_str}")
            except Exception:
                pass
    if n_failed:
        print(f"  ERROR: {n_failed}/{len(scene_dirs)} scene(s) failed")
        sys.exit(1)


if __name__ == "__main__":
    main()

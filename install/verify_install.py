#!/usr/bin/env python
"""Verify a SimuScene conda env: imports, tiny CUDA ops, entry-point imports, checkpoints.

    python install/verify_install.py --env {depth,seg,sam3d,sim} [--no-ckpt] [--no-cuda]

Run it with the python of the env being checked (install/verify_all.sh does this for all four).
Checkpoints are looked up under $SIMUSCENE_CKPT_ROOT (default <repo>/checkpoints).
Exit code 0 iff every check passed.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG = REPO_ROOT / "simuscene"
sys.path.insert(0, str(REPO_ROOT))

RESULTS = []


def check(name):
    def deco(fn):
        t0 = time.time()
        try:
            msg = fn() or ""
            RESULTS.append((True, name, msg))
            print(f"  [ OK ] {name} {msg} ({time.time() - t0:.1f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            RESULTS.append((False, name, repr(e)))
            print(f"  [FAIL] {name}: {e!r}", flush=True)
            traceback.print_exc(limit=3)
        return fn
    return deco


def ckpt_root() -> Path:
    env = os.environ.get("SIMUSCENE_CKPT_ROOT")
    return Path(env).expanduser().resolve() if env else (REPO_ROOT / "checkpoints").resolve()


def entry_point(args, cwd=REPO_ROOT, timeout=600):
    """Run `python <args> --help` in a subprocess: catches module-level import errors of a step."""
    env = dict(os.environ, PYTHONPATH=f"{REPO_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    env.setdefault("PYOPENGL_PLATFORM", "egl")
    p = subprocess.run([sys.executable, *args, "--help"], cwd=cwd, env=env, capture_output=True,
                       text=True, timeout=timeout)
    if p.returncode != 0:
        tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-8:])
        raise RuntimeError(f"`python {' '.join(args)} --help` rc={p.returncode}\n{tail}")


# ----------------------------------------------------------------------------- common
def check_torch(no_cuda):
    @check("torch")
    def _():
        import torch
        msg = f"{torch.__version__} cuda={torch.version.cuda}"
        if no_cuda:
            return msg
        assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
        cap = torch.cuda.get_device_capability(0)
        arch = f"sm_{cap[0]}{cap[1]}"
        assert arch in torch.cuda.get_arch_list(), f"{arch} not in {torch.cuda.get_arch_list()}"
        x = torch.randn(256, 256, device="cuda")
        assert torch.isfinite(x @ x).all()
        return f"{msg} gpu={torch.cuda.get_device_name(0)} ({arch})"


def check_nvdiffrast():
    @check("nvdiffrast rasterize (CUDA)")
    def _():
        import torch
        import nvdiffrast.torch as dr
        ctx = dr.RasterizeCudaContext()
        pos = torch.tensor([[[-0.8, -0.8, 0.0, 1.0], [0.8, -0.8, 0.0, 1.0], [0.0, 0.8, 0.0, 1.0]]],
                           device="cuda")
        tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
        rast, _ = dr.rasterize(ctx, pos, tri, resolution=[64, 64])
        cov = (rast[..., 3] > 0).float().mean().item()
        assert 0.2 < cov < 0.8, f"unexpected coverage {cov}"
        return f"coverage={cov:.2f}"


def check_pytorch3d():
    @check("pytorch3d knn_points + so3 (CUDA)")
    def _():
        import torch
        import pytorch3d
        from pytorch3d.ops import knn_points
        from pytorch3d.transforms import so3_exp_map
        p = torch.rand(1, 500, 3, device="cuda")
        d = knn_points(p, p, K=2).dists
        assert torch.allclose(d[..., 0], torch.zeros_like(d[..., 0]), atol=1e-6)
        R = so3_exp_map(torch.randn(4, 3, device="cuda"))
        assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3, device="cuda").expand(4, 3, 3), atol=1e-4)
        return pytorch3d.__version__


def check_ckpts(items):
    root = ckpt_root()
    for rel in items:
        @check(f"ckpt {rel}")
        def _(rel=rel):
            p = root / rel
            assert p.exists(), f"missing {p} (run install/download_checkpoints.sh)"
            if p.is_file():
                assert p.stat().st_size > 0, f"empty file {p}"
                return f"{p.stat().st_size / 2**20:.0f} MiB"
            return ""


# ----------------------------------------------------------------------------- per env
def env_depth(a):
    check_torch(a.no_cuda)

    @check("moge.model.v2 (MoGe-2)")
    def _():
        from moge.model.v2 import MoGeModel  # noqa: F401

    @check("dinov3 (vendored third_party/dinov3) ViT-L/16 forward")
    def _():
        import torch
        sys.path.insert(0, str(REPO_ROOT / "third_party" / "dinov3"))
        import dinov3
        from dinov3.hub.backbones import dinov3_vitl16
        assert Path(dinov3.__file__).resolve().is_relative_to(REPO_ROOT / "third_party"), dinov3.__file__
        m = dinov3_vitl16(pretrained=False).eval()
        if not a.no_cuda:
            m = m.cuda()
        with torch.no_grad():
            f = m.forward_features(torch.zeros(1, 3, 64, 64, device=next(m.parameters()).device))
        return f"patch tokens {tuple(f['x_norm_patchtokens'].shape)}"

    for mod in ("s10_moge_depth", "s13_empty_depth", "dino_validity_mask"):
        @check(f"entry simuscene.preprocess.{mod}")
        def _(mod=mod):
            entry_point(["-m", f"simuscene.preprocess.{mod}"])

    if not a.no_ckpt:
        check_ckpts(["moge-2-vitl-normal/model.pt", "dinov3-vitl16-pretrain-lvd1689m/model.safetensors"])


def env_seg(a):
    check_torch(a.no_cuda)

    @check("sam3 / ram / pycg / hydra / openai / google-genai imports")
    def _():
        import sam3
        from sam3 import build_sam3_image_model  # noqa: F401
        from sam3.train.data.collator import collate_fn_api  # noqa: F401
        from sam3.eval.postprocessors import PostProcessImage  # noqa: F401
        import pkg_resources
        bpe = pkg_resources.resource_filename("sam3", "assets/bpe_simple_vocab_16e6.txt.gz")
        assert Path(bpe).exists(), f"SAM3 BPE vocab missing: {bpe}"
        from ram.models import ram_plus  # noqa: F401
        from ram import get_transform, inference_ram  # noqa: F401
        from pycg import image  # noqa: F401
        import hydra, omegaconf, openai  # noqa: F401,E401
        from google import genai  # noqa: F401
        return f"sam3 {getattr(sam3, '__version__', '?')}"

    @check("torchvision nms (CUDA)")
    def _():
        import torch
        from torchvision.ops import nms
        b = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=torch.float, device="cuda")
        keep = nms(b, torch.tensor([0.9, 0.8, 0.7], device="cuda"), 0.5)
        assert keep.tolist() == [0, 2], keep

    for mod in ("s11_prompt_filtering", "s12_gemini_empty", "s15_vlm_mask_filtering", "s26_planes",
                "s28_wall_hang", "s14_empty_automask", "s16_automask"):
        @check(f"entry simuscene.preprocess.{mod}")
        def _(mod=mod):
            entry_point(["-m", f"simuscene.preprocess.{mod}"])

    if not a.no_ckpt:
        check_ckpts(["sam3/sam3.pt", "recognize-anything-plus-model/ram_plus_swin_large_14m.pth",
                     "hf_cache/hub/models--bert-base-uncased"])

        @check("bert-base-uncased tokenizer offline (RAM++)")
        def _():
            os.environ.setdefault("HF_HOME", str(ckpt_root() / "hf_cache"))
            os.environ["HF_HUB_OFFLINE"] = "1"
            from transformers import BertTokenizer
            BertTokenizer.from_pretrained("bert-base-uncased")


def env_sam3d(a):
    check_torch(a.no_cuda)
    if not a.no_cuda:
        check_nvdiffrast()
        check_pytorch3d()

    @check("vendored sam3d_objects + notebook/inference import")
    def _():
        os.environ.setdefault("CONDA_PREFIX", sys.prefix)
        from simuscene.sam3d.paths import SAM3D_ROOT, setup_sam3d_env
        setup_sam3d_env()
        import sam3d_objects
        assert Path(sam3d_objects.__file__).resolve().is_relative_to(SAM3D_ROOT), sam3d_objects.__file__
        from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap  # noqa: F401
        import inference  # noqa: F401  (third_party/sam-3d-objects/notebook/inference.py)
        assert Path(inference.__file__).resolve().is_relative_to(SAM3D_ROOT)
        return f"from {Path(sam3d_objects.__file__).parent.relative_to(REPO_ROOT)}"

    @check("kaolin / moge v1 imports; xformers absent")
    def _():
        import importlib.util
        import kaolin
        from moge.model.v1 import MoGeModel  # noqa: F401
        # xformers' FA3 kernels fail on sm_120 inside DINOv2; SAM3D must run without it (sdpa / plain attention).
        assert importlib.util.find_spec("xformers") is None, "xformers is installed: `pip uninstall xformers`"
        return f"kaolin {kaolin.__version__}"

    if not a.no_cuda:
        @check("spconv SubMConv3d (CUDA)")
        def _():
            import torch
            import spconv.pytorch as spconv
            idx = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 2], [0, 2, 2, 2]], dtype=torch.int32, device="cuda")
            x = spconv.SparseConvTensor(torch.randn(3, 4, device="cuda"), idx, [4, 4, 4], 1)
            y = spconv.SubMConv3d(4, 8, 3).cuda()(x)
            assert y.features.shape == (3, 8)

        @check("gsplat rasterization (CUDA)")
        def _():
            import torch
            from gsplat import rasterization
            n = 16
            means = torch.randn(n, 3, device="cuda") * 0.1 + torch.tensor([0, 0, 2.0], device="cuda")
            quats = torch.nn.functional.normalize(torch.randn(n, 4, device="cuda"), dim=-1)
            K = torch.tensor([[[50.0, 0, 32], [0, 50.0, 32], [0, 0, 1]]], device="cuda")
            img, alpha, _ = rasterization(means, quats, torch.full((n, 3), 0.05, device="cuda"),
                                          torch.ones(n, device="cuda"), torch.rand(n, 3, device="cuda"),
                                          torch.eye(4, device="cuda")[None], K, 64, 64)
            assert img.shape == (1, 64, 64, 3) and alpha.max() > 0

    @check("SAM3D mesh simplification (pymeshlab + trimesh/rtree)")
    def _():
        import numpy as np
        import trimesh
        from simuscene.sam3d.resampler import simplify_with_pymeshlab
        m = trimesh.creation.icosphere(subdivisions=5)
        rgba = np.full((len(m.vertices), 4), 200, np.uint8)
        _, F, _ = simplify_with_pymeshlab(m.vertices.astype(np.float32), m.faces, rgba, 2000)
        assert len(F) <= 2100, len(F)
        return f"{len(m.faces)} -> {len(F)} faces"

    for mod in ("simuscene.sam3d.resampler", "simuscene.preprocess.sam3d_from_masks",
                "simuscene.preprocess.s21_collect_meshes"):
        @check(f"entry {mod}")
        def _(mod=mod):
            entry_point(["-m", mod])

    @check("entry sam3d_inline_worker.py (DRO resample worker)")
    def _():
        entry_point([str(PKG / "sim" / "sequential" / "sequential" / "sam3d_inline_worker.py")])

    if not a.no_ckpt:
        check_ckpts(["sam-3d-objects/checkpoints/pipeline.yaml",
                     "sam-3d-objects/checkpoints/ss_generator.ckpt",
                     "sam-3d-objects/checkpoints/slat_generator.ckpt",
                     "sam-3d-objects/checkpoints/slat_decoder_mesh.pt",
                     "dro/simuscene_dro_lora_ckpt1500.pt",
                     "hf_cache/hub/models--Ruicheng--moge-vitl"])

        @check("torch hub dinov2 (SAM3D condition encoder)")
        def _():
            import torch
            hub = Path(torch.hub.get_dir())
            assert (hub / "facebookresearch_dinov2_main").is_dir(), \
                f"{hub}/facebookresearch_dinov2_main missing (download_checkpoints.sh --only dinov2_hub, or go online once)"
            assert (hub / "checkpoints" / "dinov2_vitl14_reg4_pretrain.pth").is_file()
            return str(hub)


def env_sim(a):
    check_torch(a.no_cuda)
    if not a.no_cuda:
        check_nvdiffrast()
        check_pytorch3d()

    @check("mujoco step (box falls onto plane)")
    def _():
        import mujoco
        xml = """<mujoco><worldbody><geom type='plane' size='1 1 .1'/>
                 <body pos='0 0 0.5'><freejoint/><geom type='box' size='.05 .05 .05' mass='1'/></body>
                 </worldbody></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        for _ in range(2000):
            mujoco.mj_step(m, d)
        z = float(d.qpos[2])
        assert abs(z - 0.05) < 5e-3, f"box z={z}"
        return f"mujoco {mujoco.__version__} rest z={z:.4f}"

    @check("VHACD (trimesh+vhacdx) and CoACD decomposition")
    def _():
        import trimesh
        import coacd
        mesh = trimesh.creation.annulus(r_min=0.3, r_max=0.5, height=0.2)
        parts = mesh.convex_decomposition(maxConvexHulls=8, resolution=20000)
        parts = parts if isinstance(parts, list) else [parts]
        assert len(parts) >= 1
        coacd.set_log_level("error")
        cparts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.2, max_convex_hull=8)
        return f"vhacd parts={len(parts)} coacd parts={len(cparts)}"

    @check("pyrender offscreen (EGL)")
    def _():
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import numpy as np
        import pyrender
        import trimesh
        scene = pyrender.Scene(bg_color=[0, 0, 0, 0])
        scene.add(pyrender.Mesh.from_trimesh(trimesh.creation.box((0.5, 0.5, 0.5))))
        pose = np.eye(4); pose[2, 3] = 2.0
        scene.add(pyrender.PerspectiveCamera(yfov=0.8), pose=pose)
        scene.add(pyrender.DirectionalLight(intensity=3.0), pose=pose)
        r = pyrender.OffscreenRenderer(64, 64)
        _, depth = r.render(scene)
        r.delete()
        assert (depth > 0).mean() > 0.05
        return f"depth coverage={(depth > 0).mean():.2f}"

    if not a.no_cuda:
        @check("FoundationPose refiner network + warp erode_depth (CUDA)")
        def _():
            import torch
            sys.path.insert(0, str(PKG / "fitter" / "fdp"))
            sys.path.insert(0, str(PKG / "fitter"))
            import fdp_runner  # noqa: F401  (installs tensorrt / bop_toolkit mocks)
            fp_root = REPO_ROOT / "third_party" / "FoundationPose"
            for p in (fp_root, fp_root / "learning" / "models"):
                sys.path.insert(0, str(p))
            from estimater import FoundationPose  # noqa: F401
            import Utils
            assert hasattr(Utils, "erode_depth"), "FoundationPose Utils.erode_depth missing (warp-lang not installed?)"
            d = Utils.erode_depth(torch.ones(32, 32, device="cuda"), radius=2, device="cuda")
            assert d.shape == (32, 32)
            from learning.models.refine_network import RefineNet
            net = RefineNet(c_in=6).cuda().eval()
            with torch.no_grad():
                out = net(torch.zeros(2, 6, 160, 160, device="cuda"), torch.zeros(2, 6, 160, 160, device="cuda"))
            return f"outputs {sorted(out)}"

    scripts = [["fitter/main.py"], ["fitter/extract_floor_wall_planes_from_mesh.py"],
               ["fitter/refine_table_plane.py"], ["sim/sequential/main.py"],
               ["eval/eval_physics_plausibility.py"], ["sim/eval_sim/materialize_postsim_final.py"]]
    for s in scripts:
        @check(f"entry simuscene/{s[0]}")
        def _(s=s):
            entry_point(s, cwd=PKG)
    for mod in ("simuscene.common.mirror_inputs", "simuscene.eval.aggregate_metrics"):
        @check(f"entry {mod}")
        def _(mod=mod):
            entry_point(["-m", mod])

    if not a.no_ckpt:
        check_ckpts(["foundationpose_refiner/model_best.pth", "foundationpose_refiner/config.yml",
                     "dro/simuscene_dro_lora_ckpt1500.pt"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, choices=["depth", "seg", "sam3d", "sim"])
    ap.add_argument("--no-ckpt", action="store_true", help="skip checkpoint existence checks")
    ap.add_argument("--no-cuda", action="store_true", help="skip GPU checks (imports only)")
    a = ap.parse_args()
    print(f"== verify env '{a.env}' python={sys.executable} ckpt_root={ckpt_root()}")
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        {"depth": env_depth, "seg": env_seg, "sam3d": env_sam3d, "sim": env_sim}[a.env](a)
    n_fail = sum(not ok for ok, _, _ in RESULTS)
    print(f"== {a.env}: {len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    for ok, name, msg in RESULTS:
        if not ok:
            print(f"   FAILED: {name}: {msg.splitlines()[0] if msg else ''}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

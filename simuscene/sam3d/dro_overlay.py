"""DRO LoRA overlay for the SAM3D sparse-structure (SS) generator (inference only).

Merges PEFT-style LoRA adapters from the released DRO checkpoint
(`$SIMUSCENE_CKPT_ROOT/dro/simuscene_dro_lora_ckpt1500.pt`) into the base
`ss_generator` weights of a loaded SAM3D `Inference` object.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch


def apply_ss_generator_overlay(inference, overlay_ckpt_path: Path | None) -> dict | None:
    """Overlay a fine-tuned SS generator checkpoint onto the loaded SAM3D model.

    The DRO checkpoints were trained with PEFT-style LoRA modules on the
    `shape` branch. For inference here we merge those LoRA adapters into the
    corresponding base linear weights and load only shape-compatible keys.
    """
    if overlay_ckpt_path is None:
        return None
    overlay_ckpt_path = Path(overlay_ckpt_path)
    if not overlay_ckpt_path.exists():
        raise FileNotFoundError(f"SS generator overlay checkpoint not found: {overlay_ckpt_path}")

    ckpt = torch.load(str(overlay_ckpt_path), map_location="cpu", weights_only=False)
    src_state = ckpt.get("model_state_dict", ckpt)
    if not isinstance(src_state, dict):
        raise TypeError(f"Unsupported overlay checkpoint format: {type(src_state)}")

    train_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    lora_r = int(train_args.get("lora_r", 64) or 64)
    lora_alpha = float(train_args.get("lora_alpha", 128) or 128)
    lora_scale = lora_alpha / float(lora_r)

    ss_generator = inference._pipeline.models["ss_generator"]
    dst_state = ss_generator.state_dict()
    overlay_state = {}
    lora_a = {}
    lora_b = {}
    base_layer = {}

    src_prefix = "reverse_fn.backbone.base_model.model."
    dst_prefix = "reverse_fn.backbone."

    def convert_key(k: str) -> str | None:
        if k.startswith(src_prefix):
            return dst_prefix + k[len(src_prefix):]
        return k if k.startswith(dst_prefix) else None

    for key, value in src_state.items():
        if not torch.is_tensor(value):
            continue
        conv = convert_key(key)
        if conv is None:
            continue
        if ".lora_A." in conv:
            lora_a[conv.split(".lora_A.", 1)[0]] = value.detach().cpu()
            continue
        if ".lora_B." in conv:
            lora_b[conv.split(".lora_B.", 1)[0]] = value.detach().cpu()
            continue
        if ".base_layer." in conv:
            merged_key = conv.replace(".base_layer.", ".")
            base_layer[merged_key] = value.detach().cpu()
            continue
        if conv in dst_state and tuple(dst_state[conv].shape) == tuple(value.shape):
            overlay_state[conv] = value.detach().cpu()

    lora_merged = 0
    for merged_key, base_value in base_layer.items():
        if merged_key not in dst_state or tuple(dst_state[merged_key].shape) != tuple(base_value.shape):
            continue
        if not merged_key.endswith(".weight"):
            overlay_state[merged_key] = base_value
            continue
        module_key = merged_key[:-len(".weight")]
        a = lora_a.get(module_key)
        b = lora_b.get(module_key)
        if a is not None and b is not None:
            delta = torch.matmul(b.float(), a.float()) * lora_scale
            overlay_state[merged_key] = (base_value.float() + delta).to(base_value.dtype)
            lora_merged += 1
        else:
            overlay_state[merged_key] = base_value

    incompatible = ss_generator.load_state_dict(overlay_state, strict=False)
    meta = {
        "checkpoint_path": str(overlay_ckpt_path),
        "checkpoint_step": int(ckpt.get("step", -1)) if isinstance(ckpt, dict) else None,
        "source_key_count": len(src_state),
        "loaded_key_count": len(overlay_state),
        "lora_merged_weight_count": lora_merged,
        "lora_scale": lora_scale,
        "missing_key_count": len(incompatible.missing_keys),
        "unexpected_key_count": len(incompatible.unexpected_keys),
        "train_args": {
            "objective": train_args.get("objective"),
            "condition_mode": train_args.get("condition_mode"),
            "use_lora": train_args.get("use_lora"),
            "lora_branch_filter": train_args.get("lora_branch_filter"),
            "lora_r": train_args.get("lora_r"),
            "lora_alpha": train_args.get("lora_alpha"),
        },
    }
    inference._sam3d_ss_generator_overlay_meta = meta
    print("[INFO] Applied SS generator overlay:")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta

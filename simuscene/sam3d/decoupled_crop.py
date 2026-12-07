"""Decoupled crop / cond mask support for SAM3D-style preprocessors.

Goal: separate the two roles a mask plays inside SAM3D's preprocessor

    (A) bbox source for crop_around_mask_with_padding (the zoom region)
    (B) DINOv2 mask conditioning input (what the model "sees" as silhouette)

In default operation both roles use the same mask. When a (cond_mask_ref,
crop_mask) pair is registered via `register_decoupled`, the patched joint
transform uses crop_mask for bbox computation while cropping cond_mask_ref
through normally — i.e. the model is conditioned on cond_mask_ref but the
zoom extent is dictated by crop_mask.

Per-view support: registrations are matched by exact tensor equality on the
incoming cond mask. In multi-view (e.g. MV-SAM3D dual-view) the patch fires
only on views whose cond mask matches a registered entry; unmatched views
fall through to the standard `crop_around_mask_with_padding`.

Usage (single-view, e.g. simuscene/sim/sequential/sequential/sam3d_inline_worker.py):

    from simuscene.sam3d.decoupled_crop import (
        install_patch, register_decoupled, clear_decoupled,
    )
    install_patch(inference)              # once after model load
    for obj_id, obj_mask in objects:
        clear_decoupled()
        register_decoupled(cond_mask=orig_mask, crop_mask=contact_aug_mask)
        inference(image, orig_mask, ...)  # patched preprocessor uses crop_mask
                                          # for bbox, orig_mask for everything else

Usage (multi-view, e.g. dual-view):

    install_global_patch_hook()           # patches Inference.__init__ so any
                                          # Inference instance created later
                                          # has the patch installed
    clear_decoupled()
    register_decoupled(cond_mask=view0_orig_mask, crop_mask=view0_contact_mask)
    # view 1 is not registered → falls through to default
    run_weighted_inference(...)           # MV-SAM3D internally creates Inference
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np
import torch


_REGISTERED: List[Tuple[torch.Tensor, torch.Tensor]] = []


def _to_bool_hw(m) -> torch.Tensor:
    """Coerce arbitrary mask input to a bool (H, W) CPU tensor for matching."""
    if isinstance(m, np.ndarray):
        m = torch.from_numpy(m)
    if not isinstance(m, torch.Tensor):
        m = torch.as_tensor(m)
    if m.dim() == 3:
        if m.shape[0] == 1:
            m = m[0]
        elif m.shape[-1] == 1:
            m = m[..., 0]
        else:
            raise ValueError(f"_to_bool_hw: cannot squeeze 3D tensor of shape {tuple(m.shape)}")
    if m.dim() != 2:
        raise ValueError(f"_to_bool_hw: expected 2D, got shape {tuple(m.shape)}")
    if m.dtype.is_floating_point:
        m = m > 0.5
    elif m.dtype == torch.uint8:
        m = m > 127
    else:
        m = m.to(torch.bool)
    return m.detach().cpu().contiguous()


def clear_decoupled() -> None:
    """Remove all registered (cond_ref, crop_mask) pairs."""
    global _REGISTERED
    _REGISTERED = []


def register_decoupled(*, cond_mask, crop_mask) -> None:
    """Register a (cond_mask_ref, crop_mask) pair.

    When the patched preprocessor sees a cond mask matching `cond_mask` (by
    exact tensor equality after coercion to bool HxW), it uses `crop_mask`
    for crop bbox computation while passing the cond mask through normally.

    Both arguments accept torch.Tensor or numpy.ndarray, of shape (H, W) or
    (1, H, W). Native input resolution is expected.
    """
    cr = _to_bool_hw(cond_mask)
    cm = _to_bool_hw(crop_mask)
    if cr.shape != cm.shape:
        raise ValueError(
            f"register_decoupled: cond_mask {tuple(cr.shape)} and crop_mask {tuple(cm.shape)} "
            f"must share shape; resize one before registering"
        )
    _REGISTERED.append((cr, cm))


def num_registered() -> int:
    return len(_REGISTERED)


def _lookup_crop_mask(incoming_mask) -> Optional[torch.Tensor]:
    """Find a crop_mask whose registered cond_ref equals the incoming mask.

    Returns None if no entries registered or no match found.
    """
    if not _REGISTERED:
        return None
    try:
        target = _to_bool_hw(incoming_mask)
    except Exception:
        return None
    for cr, cm in _REGISTERED:
        if cr.shape != target.shape:
            continue
        if torch.equal(cr, target):
            return cm
    return None


def _make_decoupled_crop_fn(box_size_factor: float = 1.0, padding_factor: float = 0.1):
    """Build a patched crop_around_mask_with_padding that consults the registry."""
    import torchvision
    from sam3d_objects.data.dataset.tdfy.img_and_mask_transforms import (
        crop_around_mask_with_padding,
        compute_mask_bbox,
        concat_rgba,
        split_rgba,
    )

    def _fn(rgb_image, mask, pointmap=None):
        crop_mask_hw = _lookup_crop_mask(mask)
        if crop_mask_hw is None:
            # Fallback: standard SAM3D crop on the cond mask itself
            if pointmap is not None:
                return crop_around_mask_with_padding(
                    rgb_image, mask,
                    box_size_factor=box_size_factor,
                    padding_factor=padding_factor,
                    pointmap=pointmap,
                )
            return crop_around_mask_with_padding(
                rgb_image, mask,
                box_size_factor=box_size_factor,
                padding_factor=padding_factor,
            )

        # Decoupled path: bbox from registered crop_mask, cond mask passed through.
        cast_mask = False
        if mask.dim() == 3:
            assert mask.shape[0] == 1
            mask = mask[0]
            cast_mask = True
        loaded_image = concat_rgba(rgb_image, mask)

        bbox = compute_mask_bbox(crop_mask_hw, box_size_factor)
        loaded_image = torchvision.transforms.functional.crop(
            loaded_image, bbox[1], bbox[0], bbox[3] - bbox[1], bbox[2] - bbox[0]
        )
        if pointmap is not None:
            pointmap = torchvision.transforms.functional.crop(
                pointmap, bbox[1], bbox[0], bbox[3] - bbox[1], bbox[2] - bbox[0]
            )

        C, H, W = loaded_image.shape
        max_dim = max(H, W)
        pad_h = (max_dim - H) // 2
        pad_w = (max_dim - W) // 2
        pad_h_extra = (max_dim - H) - pad_h
        pad_w_extra = (max_dim - W) - pad_w

        loaded_image = torch.nn.functional.pad(
            loaded_image, (pad_w, pad_w_extra, pad_h, pad_h_extra), mode="constant", value=0,
        )
        if pointmap is not None:
            pointmap = torch.nn.functional.pad(
                pointmap, (pad_w, pad_w_extra, pad_h, pad_h_extra), mode="constant", value=float("nan"),
            )

        if padding_factor > 0:
            ext = int(max_dim * padding_factor)
            loaded_image = torch.nn.functional.pad(
                loaded_image, (ext, ext, ext, ext), mode="constant", value=0,
            )
            if pointmap is not None:
                pointmap = torch.nn.functional.pad(
                    pointmap, (ext, ext, ext, ext), mode="constant", value=float("nan"),
                )

        rgb_out, mask_out = split_rgba(loaded_image)
        if cast_mask:
            mask_out = mask_out[None]
        if pointmap is not None:
            return rgb_out, mask_out, pointmap
        return rgb_out, mask_out

    return _fn


def _patch_one_preprocessor(prep) -> bool:
    """Replace any partial(crop_around_mask_with_padding,...) entry in the
    joint_transform list with our wrapper. Returns True if a swap was made.

    Idempotent: a wrapper already installed has func attribute pointing to
    `crop_around_mask_with_padding` only on the original, so re-running picks
    up only the original entries.
    """
    if prep is None:
        return False

    from sam3d_objects.data.dataset.tdfy.img_and_mask_transforms import (
        crop_around_mask_with_padding,
    )

    joint_list = getattr(prep, "img_mask_pointmap_joint_transform", None)
    use_pointmap_attr = True
    if joint_list is None or joint_list == (None,):
        joint_list = getattr(prep, "img_mask_joint_transform", None)
        use_pointmap_attr = False
    if joint_list is None or joint_list == (None,):
        return False

    new_list = []
    swapped = False
    for trans in joint_list:
        base = getattr(trans, "func", trans)
        if base is crop_around_mask_with_padding:
            kw = getattr(trans, "keywords", {}) or {}
            bsf = float(kw.get("box_size_factor", 1.0))
            pf = float(kw.get("padding_factor", 0.1))
            new_list.append(_make_decoupled_crop_fn(box_size_factor=bsf, padding_factor=pf))
            swapped = True
        else:
            new_list.append(trans)
    if swapped:
        if use_pointmap_attr:
            prep.img_mask_pointmap_joint_transform = new_list
        else:
            prep.img_mask_joint_transform = new_list
    return swapped


def install_patch(inference, *, patch_slat: bool = False) -> int:
    """Install the decoupled crop patch on inference._pipeline's preprocessors.

    Args:
        patch_slat: when False (default), patches only the ss_preprocessor
            (= Stage 1 sparse structure flow). Stage 2 (slat) keeps the
            stock crop_around_mask_with_padding so Stage 2 sees a tight crop
            on the cond mask as usual. When True, both ss and slat are
            patched (Stage 2 also sees the contact-aug
            bbox).

    Returns the number of preprocessors successfully patched.
    """
    pipe = getattr(inference, "_pipeline", None)
    if pipe is None:
        return 0
    n = 0
    if _patch_one_preprocessor(getattr(pipe, "ss_preprocessor", None)):
        n += 1
    if patch_slat:
        if _patch_one_preprocessor(getattr(pipe, "slat_preprocessor", None)):
            n += 1
    return n


# ---------------------------------------------------------------------------
# Multi-view convenience: hook Inference.__init__ so every instance is patched.
# ---------------------------------------------------------------------------
_GLOBAL_HOOK_INSTALLED = False


def install_global_patch_hook(*, patch_slat: bool = False) -> bool:
    """Wrap `inference.Inference.__init__` so every new instance gets patched.

    Idempotent. Useful when the Inference object is created inside a downstream
    module (e.g. MV-SAM3D's run_weighted_inference) where we cannot reach it
    directly to call install_patch().

    Args:
        patch_slat: forwarded to install_patch (default False = Stage 2 stays
            standard, Stage 1 only is decoupled).

    Returns True on first install, False if already installed (or import fails).
    """
    global _GLOBAL_HOOK_INSTALLED
    if _GLOBAL_HOOK_INSTALLED:
        return False
    try:
        from inference import Inference  # noqa: WPS433 — sam-3d-objects notebook/inference.py
    except Exception:
        return False
    orig_init = Inference.__init__

    def _patched_init(self, config_file, compile=False):
        orig_init(self, config_file, compile=compile)
        install_patch(self, patch_slat=patch_slat)

    Inference.__init__ = _patched_init
    _GLOBAL_HOOK_INSTALLED = True
    return True

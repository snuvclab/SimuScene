"""
DINOv3-based semantic validity mask computation.

Uses dense DINOv3 feature cosine similarity between the original and the
decluttered (empty) image.

- High similarity → same content (furniture) → NOT validity region
- Low similarity → different content (objects removed) → validity region

Usage:
    # Standalone
    python -m simuscene.preprocess.dino_validity_mask \
        --original_image /path/to/images/0/input.png \
        --empty_image /path/to/gemini_empty_img/0/filled.png \
        --output_dir /path/to/gemini_empty_img/0_depths/

    # As module
    from simuscene.preprocess.dino_validity_mask import load_dino_model, compute_dino_validity_mask
    model = load_dino_model(device)
    sim_map = compute_dino_validity_mask(orig_path, empty_path, out_dir, model=model)
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms


# ImageNet normalization (same for DINOv2/v3)
DINO_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Default paths
from simuscene.preprocess._common import THIRD_PARTY, ckpt_path  # noqa: E402

DINOV3_REPO_PATH = str(THIRD_PARTY / "dinov3")
DINOV3_DEFAULT_WEIGHTS = str(ckpt_path("dinov3-vitl16-pretrain-lvd1689m", "model.safetensors"))


def _convert_hf_to_repo_state_dict(hf_state: dict, num_heads: int = 16, embed_dim: int = 1024) -> dict:
    """Convert HuggingFace DINOv3 weights to facebookresearch/dinov3 repo format.

    Key mapping:
        HF: embeddings.cls_token              → repo: cls_token
        HF: embeddings.register_tokens        → repo: storage_tokens
        HF: embeddings.mask_token             → repo: mask_token (squeeze dim 1)
        HF: embeddings.patch_embeddings.*     → repo: patch_embed.proj.*
        HF: layer.{i}.attention.{q,k,v}_proj  → repo: blocks.{i}.attn.qkv (concat)
        HF: layer.{i}.attention.o_proj        → repo: blocks.{i}.attn.proj
        HF: layer.{i}.layer_scale{n}.lambda1  → repo: blocks.{i}.ls{n}.gamma
        HF: layer.{i}.mlp.up_proj            → repo: blocks.{i}.mlp.fc1
        HF: layer.{i}.mlp.down_proj          → repo: blocks.{i}.mlp.fc2
        HF: layer.{i}.norm{n}                → repo: blocks.{i}.norm{n}
        HF: norm                              → repo: norm
    """
    head_dim = embed_dim // num_heads
    repo_state = {}

    # Global tokens
    repo_state["cls_token"] = hf_state["embeddings.cls_token"]
    repo_state["storage_tokens"] = hf_state["embeddings.register_tokens"]
    repo_state["mask_token"] = hf_state["embeddings.mask_token"].squeeze(1)  # (1,1,D) → (1,D)

    # Patch embedding
    repo_state["patch_embed.proj.weight"] = hf_state["embeddings.patch_embeddings.weight"]
    repo_state["patch_embed.proj.bias"] = hf_state["embeddings.patch_embeddings.bias"]

    # Final norm
    repo_state["norm.weight"] = hf_state["norm.weight"]
    repo_state["norm.bias"] = hf_state["norm.bias"]

    # Find all layer indices
    layer_indices = set()
    for k in hf_state:
        m = re.match(r"layer\.(\d+)\.", k)
        if m:
            layer_indices.add(int(m.group(1)))

    for i in sorted(layer_indices):
        prefix_hf = f"layer.{i}"
        prefix_repo = f"blocks.{i}"

        # QKV weights: concat q, k, v → single qkv
        q_w = hf_state[f"{prefix_hf}.attention.q_proj.weight"]
        k_w = hf_state[f"{prefix_hf}.attention.k_proj.weight"]
        v_w = hf_state[f"{prefix_hf}.attention.v_proj.weight"]
        repo_state[f"{prefix_repo}.attn.qkv.weight"] = torch.cat([q_w, k_w, v_w], dim=0)

        # QKV bias: q and v have bias, k does not
        q_b = hf_state.get(f"{prefix_hf}.attention.q_proj.bias")
        v_b = hf_state.get(f"{prefix_hf}.attention.v_proj.bias")
        k_b_key = f"{prefix_hf}.attention.k_proj.bias"
        has_k_bias = k_b_key in hf_state

        if q_b is not None:
            k_b = hf_state[k_b_key] if has_k_bias else torch.zeros_like(q_b)
            repo_state[f"{prefix_repo}.attn.qkv.bias"] = torch.cat([q_b, k_b, v_b], dim=0)

            # bias_mask: 1 where bias is active, 0 where not
            ones = torch.ones_like(q_b)
            zeros = torch.zeros_like(q_b)
            k_mask = ones if has_k_bias else zeros
            repo_state[f"{prefix_repo}.attn.qkv.bias_mask"] = torch.cat([ones, k_mask, ones], dim=0)

        # Output projection
        repo_state[f"{prefix_repo}.attn.proj.weight"] = hf_state[f"{prefix_hf}.attention.o_proj.weight"]
        repo_state[f"{prefix_repo}.attn.proj.bias"] = hf_state[f"{prefix_hf}.attention.o_proj.bias"]

        # Layer scale
        repo_state[f"{prefix_repo}.ls1.gamma"] = hf_state[f"{prefix_hf}.layer_scale1.lambda1"]
        repo_state[f"{prefix_repo}.ls2.gamma"] = hf_state[f"{prefix_hf}.layer_scale2.lambda1"]

        # MLP: up_proj → fc1, down_proj → fc2
        repo_state[f"{prefix_repo}.mlp.fc1.weight"] = hf_state[f"{prefix_hf}.mlp.up_proj.weight"]
        repo_state[f"{prefix_repo}.mlp.fc1.bias"] = hf_state[f"{prefix_hf}.mlp.up_proj.bias"]
        repo_state[f"{prefix_repo}.mlp.fc2.weight"] = hf_state[f"{prefix_hf}.mlp.down_proj.weight"]
        repo_state[f"{prefix_repo}.mlp.fc2.bias"] = hf_state[f"{prefix_hf}.mlp.down_proj.bias"]

        # Norms
        repo_state[f"{prefix_repo}.norm1.weight"] = hf_state[f"{prefix_hf}.norm1.weight"]
        repo_state[f"{prefix_repo}.norm1.bias"] = hf_state[f"{prefix_hf}.norm1.bias"]
        repo_state[f"{prefix_repo}.norm2.weight"] = hf_state[f"{prefix_hf}.norm2.weight"]
        repo_state[f"{prefix_repo}.norm2.bias"] = hf_state[f"{prefix_hf}.norm2.bias"]

    return repo_state


def load_dino_model(
    device: torch.device = None,
    weights_path: str = DINOV3_DEFAULT_WEIGHTS,
    repo_path: str = DINOV3_REPO_PATH,
):
    """Load DINOv3 model from local repo + HuggingFace weights."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Add dinov3 repo to path
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)

    from dinov3.hub.backbones import dinov3_vitl16
    model = dinov3_vitl16(pretrained=False)

    # Load and convert HF weights
    from safetensors.torch import load_file
    hf_state = load_file(weights_path)
    repo_state = _convert_hf_to_repo_state_dict(hf_state, num_heads=16, embed_dim=1024)

    # Load converted weights (strict=False to skip rope_embed.periods which is auto-generated)
    missing, unexpected = model.load_state_dict(repo_state, strict=False)
    # Only rope_embed.periods should be missing (auto-computed by the model)
    real_missing = [k for k in missing if "rope_embed" not in k]
    if real_missing:
        print(f"[WARN] Missing keys after conversion: {real_missing}")
    if unexpected:
        print(f"[WARN] Unexpected keys after conversion: {unexpected}")

    model = model.to(device).eval()
    print(f"Loaded DINOv3 ViT-L/16 from {weights_path}")
    return model


def _prepare_image(image_bgr: np.ndarray, patch_size: int = 16) -> torch.Tensor:
    """Prepare image for DINOv3: resize to multiple of patch_size, normalize.

    Args:
        image_bgr: (H, W, 3) BGR uint8 image
        patch_size: DINOv3 patch size (16 for vitl16)

    Returns:
        tensor: (1, 3, H', W') normalized float tensor where H', W' are multiples of patch_size
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    h, w = image_rgb.shape[:2]
    new_h = (h // patch_size) * patch_size
    new_w = (w // patch_size) * patch_size
    if (new_h, new_w) != (h, w):
        image_rgb = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    tensor = DINO_TRANSFORM(image_rgb)  # (3, H', W')
    return tensor.unsqueeze(0)  # (1, 3, H', W')


def visualize_dino_features_as_rgb(
    feat_orig: np.ndarray,
    feat_empty: np.ndarray,
    target_h: int,
    target_w: int,
) -> tuple:
    """Visualize DINO feature maps as RGB images via PCA.

    Fits PCA on the concatenation of both feature maps (shared basis),
    then projects each to 3 components and normalizes to [0, 255].

    Args:
        feat_orig: (h_patches, w_patches, D) original image features
        feat_empty: (h_patches, w_patches, D) empty image features
        target_h: target output height (original image resolution)
        target_w: target output width (original image resolution)

    Returns:
        (orig_rgb, empty_rgb): each (target_h, target_w, 3) uint8 BGR images
    """
    from sklearn.decomposition import PCA

    hp, wp, D = feat_orig.shape
    # Flatten to (N, D)
    flat_orig = feat_orig.reshape(-1, D)
    flat_empty = feat_empty.reshape(-1, D)

    # Fit PCA on both together so they share the same basis
    combined = np.concatenate([flat_orig, flat_empty], axis=0)  # (2*N, D)
    pca = PCA(n_components=3)
    pca.fit(combined)

    proj_orig = pca.transform(flat_orig).reshape(hp, wp, 3)   # (hp, wp, 3)
    proj_empty = pca.transform(flat_empty).reshape(hp, wp, 3)  # (hp, wp, 3)

    # Normalize both together to [0, 1] using shared min/max
    all_proj = np.concatenate([proj_orig.reshape(-1, 3), proj_empty.reshape(-1, 3)], axis=0)
    vmin = all_proj.min(axis=0, keepdims=True)
    vmax = all_proj.max(axis=0, keepdims=True)
    rng = np.maximum(vmax - vmin, 1e-8)

    proj_orig = (proj_orig.reshape(-1, 3) - vmin) / rng
    proj_orig = proj_orig.reshape(hp, wp, 3)
    proj_empty = (proj_empty.reshape(-1, 3) - vmin) / rng
    proj_empty = proj_empty.reshape(hp, wp, 3)

    # To uint8 and upsample
    orig_rgb = (np.clip(proj_orig, 0, 1) * 255).astype(np.uint8)
    empty_rgb = (np.clip(proj_empty, 0, 1) * 255).astype(np.uint8)

    orig_rgb = cv2.resize(orig_rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    empty_rgb = cv2.resize(empty_rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    # Convert RGB → BGR for cv2.imwrite
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    empty_bgr = cv2.cvtColor(empty_rgb, cv2.COLOR_RGB2BGR)

    return orig_bgr, empty_bgr


def visualize_similarity_heatmap(
    sim_map: np.ndarray,
) -> np.ndarray:
    """Visualize similarity map as a heatmap (TURBO colormap, 0=blue, 1=red).

    Args:
        sim_map: (H, W) float32 in [0, 1]

    Returns:
        heatmap_bgr: (H, W, 3) uint8 BGR image
    """
    sim_u8 = (np.clip(sim_map, 0, 1) * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(sim_u8, cv2.COLORMAP_TURBO)
    return heatmap


@torch.no_grad()
def compute_dino_similarity_map(
    original_image: np.ndarray,
    empty_image: np.ndarray,
    model,
    device: torch.device = None,
    patch_size: int = 16,
    return_features: bool = False,
):
    """Compute per-pixel semantic similarity map using DINOv3 dense features.

    Args:
        original_image: (H, W, 3) BGR uint8
        empty_image: (H, W, 3) BGR uint8 (will be resized to match original)
        model: DINOv3 model
        device: torch device
        patch_size: DINOv3 patch size (16)
        return_features: If True, also return spatial feature maps

    Returns:
        similarity_map: (H, W) float32 in [0, 1], upsampled to original resolution
        If return_features=True, also returns (feat_orig_spatial, feat_empty_spatial)
            each of shape (h_patches, w_patches, D)
    """
    if device is None:
        device = next(model.parameters()).device

    orig_h, orig_w = original_image.shape[:2]

    # Resize empty to match original if needed
    if empty_image.shape[:2] != (orig_h, orig_w):
        empty_image = cv2.resize(empty_image, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    # Prepare tensors
    img1 = _prepare_image(original_image, patch_size).to(device)
    img2 = _prepare_image(empty_image, patch_size).to(device)

    # Extract patch features (batch both images for efficiency)
    batch = torch.cat([img1, img2], dim=0)  # (2, 3, H', W')
    features = model.forward_features(batch)
    patch_tokens = features["x_norm_patchtokens"]  # (2, N_patches, 1024)

    feat_orig = patch_tokens[0]  # (N_patches, 1024)
    feat_empty = patch_tokens[1]  # (N_patches, 1024)

    # Per-patch cosine similarity
    sim = F.cosine_similarity(feat_orig, feat_empty, dim=-1)  # (N_patches,)

    # Reshape to spatial grid
    proc_h, proc_w = img1.shape[2], img1.shape[3]
    h_patches = proc_h // patch_size
    w_patches = proc_w // patch_size
    sim_map = sim.reshape(1, 1, h_patches, w_patches)  # (1, 1, h_p, w_p)

    # Upsample to original resolution
    sim_map = F.interpolate(sim_map, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    sim_map = sim_map.squeeze().cpu().numpy()  # (H, W)

    # Clamp to [0, 1]
    sim_map = np.clip(sim_map, 0.0, 1.0)

    if return_features:
        feat_orig_spatial = feat_orig.cpu().numpy().reshape(h_patches, w_patches, -1)
        feat_empty_spatial = feat_empty.cpu().numpy().reshape(h_patches, w_patches, -1)
        return sim_map, feat_orig_spatial, feat_empty_spatial

    return sim_map


def compute_dino_validity_mask(
    original_image_path: Path,
    empty_image_path: Path,
    output_dir: Path,
    model=None,
    weights_path: str = DINOV3_DEFAULT_WEIGHTS,
    sim_thresholds: list = None,
    device: torch.device = None,
    force_rerun: bool = False,
) -> np.ndarray:
    """Compute and save DINOv3-based semantic validity mask.

    Args:
        original_image_path: Path to original (cluttered) image
        empty_image_path: Path to empty (decluttered) image
        output_dir: Directory to save outputs
        model: Pre-loaded DINOv3 model (optional, loaded if None)
        weights_path: Path to DINOv3 weights (if model is None)
        sim_thresholds: List of similarity thresholds for validity masks
        device: torch device
        force_rerun: Whether to rerun even if output exists

    Returns:
        similarity_map: (H, W) float32 in [0, 1]
    """
    if sim_thresholds is None:
        sim_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    output_dir = Path(output_dir)
    sim_map_path = output_dir / "dino_similarity_map.npy"

    # Skip if exists
    if sim_map_path.exists() and not force_rerun:
        print(f"    DINOv3 similarity map already exists: {sim_map_path}")
        return np.load(sim_map_path)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load images
    original_img = cv2.imread(str(original_image_path))
    empty_img = cv2.imread(str(empty_image_path))
    if original_img is None:
        raise FileNotFoundError(f"Cannot read original image: {original_image_path}")
    if empty_img is None:
        raise FileNotFoundError(f"Cannot read empty image: {empty_image_path}")

    # Load model if needed
    if model is None:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_dino_model(device, weights_path)

    # Compute similarity map + raw features
    orig_h, orig_w = original_img.shape[:2]
    sim_map, feat_orig, feat_empty = compute_dino_similarity_map(
        original_img, empty_img, model, device, return_features=True,
    )

    # Save raw similarity map
    np.save(sim_map_path, sim_map)
    print(f"    Saved DINOv3 similarity map to {sim_map_path}")

    # --- Visualization 1: Feature maps as PCA-RGB ---
    orig_feat_rgb, empty_feat_rgb = visualize_dino_features_as_rgb(
        feat_orig, feat_empty, orig_h, orig_w,
    )
    cv2.imwrite(str(output_dir / "dino_feat_original_rgb.jpg"), orig_feat_rgb)
    cv2.imwrite(str(output_dir / "dino_feat_empty_rgb.jpg"), empty_feat_rgb)
    print(f"    Saved DINO feature PCA-RGB: dino_feat_original_rgb.jpg, dino_feat_empty_rgb.jpg")

    # --- Visualization 2: Similarity heatmap (TURBO colormap, 0=blue, 1=red) ---
    sim_heatmap = visualize_similarity_heatmap(sim_map)
    cv2.imwrite(str(output_dir / "dino_similarity_heatmap.jpg"), sim_heatmap)
    print(f"    Saved DINO similarity heatmap: dino_similarity_heatmap.jpg")

    # Also save a JET colormap version
    sim_viz = (sim_map * 255).astype(np.uint8)
    sim_colormap = cv2.applyColorMap(sim_viz, cv2.COLORMAP_JET)
    cv2.imwrite(str(output_dir / "dino_similarity_viz.jpg"), sim_colormap)

    # Save validity masks at multiple thresholds
    for thrs in sim_thresholds:
        # Low similarity = different content = validity region (objects were here)
        validity = (sim_map < thrs).astype(np.uint8)
        validity_viz = (validity * 255).astype(np.uint8)
        # Use int threshold in filename (e.g., 0.5 → 50)
        thrs_int = int(thrs * 100)
        cv2.imwrite(str(output_dir / f"dino_validity_mask_thrs{thrs_int}.jpg"), validity_viz)

    thrs_names = [int(t * 100) for t in sim_thresholds]
    print(f"    Saved DINOv3 validity masks for thresholds: {thrs_names}")

    return sim_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DINOv3 semantic validity mask")
    parser.add_argument("--original_image", type=Path, required=True)
    parser.add_argument("--empty_image", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--weights_path", type=str, default=DINOV3_DEFAULT_WEIGHTS)
    parser.add_argument("--force_rerun", action="store_true")
    args = parser.parse_args()

    compute_dino_validity_mask(
        args.original_image,
        args.empty_image,
        args.output_dir,
        weights_path=args.weights_path,
        force_rerun=args.force_rerun,
    )

"""5-view canonical mesh renderer (PyTorch3D), used for SAM3D debug renders and the VLM mesh check."""
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from pytorch3d.renderer import (
    BlendParams,
    FoVOrthographicCameras,
    MeshRasterizer,
    MeshRenderer,
    PointLights,
    RasterizationSettings,
    SoftPhongShader,
    TexturesVertex,
    look_at_view_transform,
)
from pytorch3d.structures import Meshes
from pytorch3d.transforms import Transform3d



def get_5view_cameras(device: torch.device, distance: float = 2.5, render_3d_bbox_scale: float=1.2) -> list:
    """
    Create 5 orthographic cameras for cross layout.
    +Z is always up in the rendered view.
    
    Views (camera positions):
    - Front: (y<0) - camera at -Y, looking at +Y direction
    - Back:  (y>0) - camera at +Y, looking at -Y direction (SKIPPED)
    - Left:  (x<0) - camera at -X, looking at +X direction
    - Right: (x>0) - camera at +X, looking at -X direction
    - Top:   (z>0) - camera at +Z, looking at -Z direction
    - Bottom:(z<0) - camera at -Z, looking at +Z direction
    
    Returns list of (camera, position_name, arrow_label) tuples.
    Arrow label shows which global axis direction remains visible (horizontal/vertical arrows).
    """
    # (eye_position, up_vector, position_name, arrow_indicators)
    # Arrow format: showing global directions with ASCII arrows
    camera_configs = [
        # Front view (y<0): camera at -Y, +Z is up
        # In this view: left=+X, right=-X, up=+Z, down=-Z
        ((0, -distance, 0), (0, 0, 1), "front (y<0)", "<--X  +X->", "^+Z  v-Z"),
        
        # Left view (x<0): camera at -X, +Z is up
        # In this view: left=-Y, right=+Y, up=+Z, down=-Z
        ((-distance, 0, 0), (0, 0, 1), "left (x<0)", "<-+Y  -Y->", "^+Z  v-Z"),
        
        # Right view (x>0): camera at +X, +Z is up  
        # In this view: left=+Y, right=-Y, up=+Z, down=-Z
        ((distance, 0, 0), (0, 0, 1), "right (x>0)", "<--Y  +Y->", "^+Z  v-Z"),
        
        # Top view (z>0): camera at +Z, looking down, +Y is up in screen
        # In this view: left=-X, right=+X, up=+Y, down=-Y
        ((0, 0, distance), (0, 1, 0), "top (z>0)", "<--X  +X->", "^+Y  v-Y"),
        
        # Bottom view (z<0): camera at -Z, looking up, +Y is up in screen
        # In this view: left=+X, right=-X, up=+Y, down=-Y
        ((0, 0, -distance), (0, -1, 0), "bottom (z<0)", "<--X  +X->", "^-Y  v+Y"),
    ]
    
    views = []
    for eye, up, name, h_arrows, v_arrows in camera_configs:
        eye = torch.tensor([eye], dtype=torch.float32, device=device)
        at = torch.tensor([[0, 0, 0]], dtype=torch.float32, device=device)
        up = torch.tensor([up], dtype=torch.float32, device=device)
        
        R, T = look_at_view_transform(eye=eye, at=at, up=up)
        
        camera = FoVOrthographicCameras(
            device=device,
            R=R,
            T=T,
            min_x=-render_3d_bbox_scale,
            max_x=render_3d_bbox_scale,
            min_y=-render_3d_bbox_scale,
            max_y=render_3d_bbox_scale,
        )
        
        views.append((camera, name, h_arrows, v_arrows))
    
    return views


def add_text_label_5view(image: np.ndarray, name: str, h_arrows: str, v_arrows: str, font_scale = 1.0) -> np.ndarray:
    """Add text labels with direction arrows to image for 5-view layout."""
    image = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = int(font_scale * 2)
    color = (255, 255, 255)  # White text
    
    # Add view name at top-left
    (text_width, text_height), baseline = cv2.getTextSize(name, font, font_scale, thickness)
    cv2.rectangle(image, (5, 5), (15 + text_width, 15 + text_height + baseline), (0, 0, 0), -1)
    cv2.putText(image, name, (10, 10 + text_height), font, font_scale, color, thickness, cv2.LINE_AA)
    
    # Add horizontal arrows (left-right) at bottom
    (hw, hh), _ = cv2.getTextSize(h_arrows, font, font_scale, thickness)
    h_x = (image.shape[1] - hw) // 2
    h_y = image.shape[0] - 10
    cv2.rectangle(image, (h_x - 5, h_y - hh - 5), (h_x + hw + 5, h_y + 5), (0, 0, 0), -1)
    cv2.putText(image, h_arrows, (h_x, h_y), font, font_scale, color, thickness, cv2.LINE_AA)
    
    # Add vertical arrows (up-down) at right side, vertically
    v_parts = v_arrows.split("  ")
    v_font_scale = 0.45
    for i, part in enumerate(v_parts):
        (vw, vh), _ = cv2.getTextSize(part, font, v_font_scale, thickness)
        v_x = image.shape[1] - vw - 10
        v_y = 60 + i * 25
        cv2.rectangle(image, (v_x - 3, v_y - vh - 3), (v_x + vw + 3, v_y + 3), (0, 0, 0), -1)
        cv2.putText(image, part, (v_x, v_y), font, v_font_scale, color, thickness, cv2.LINE_AA)
    
    return image


def render_5views_cross(mesh_path: str, output_path: str, image_size: int = 512, transform_path: str = None) -> None:
    """
    Render 5 orthographic views of a mesh in a 3x3 cross layout.
    +Z is always up in rendered views.
    
    Layout (3x3 grid):
        [empty]  [top]    [empty]
        [left]   [front]  [right]
        [empty]  [bottom] [empty]
    
    Args:
        mesh_path: Path to the GLB mesh file
        output_path: Path to save the output image
        image_size: Size of each view (default 512x512)
        transform_path: Optional path to transforms.pkl file for inverse transform
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Load inverse transform if provided
    inverse_transform = None
    if transform_path is not None:
        print(f"Loading transform from: {transform_path}")
        inverse_transform = load_transform_pickle(transform_path)
    
    # Load mesh
    print(f"Loading mesh from: {mesh_path}")
    meshes = load_glb_mesh(mesh_path, device, inverse_transform=inverse_transform)
    
    # Get 5 view cameras
    views = get_5view_cameras(device)
    
    # Render each view
    # Order: front, left, right, top, bottom
    rendered_images = {}
    view_names = ['front', 'left', 'right', 'top', 'bottom']
    
    for (camera, name, h_arrows, v_arrows), view_key in zip(views, view_names):
        print(f"Rendering view: {name}")
        
        renderer = create_renderer(camera, device, image_size)
        
        with torch.no_grad():
            images = renderer(meshes)
        
        # Convert to numpy (H, W, C) with values in [0, 255]
        image = images[0, ..., :3].cpu().numpy()
        image = (image * 255).astype(np.uint8)
        
        # Convert RGB to BGR for OpenCV
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Draw +-1 bbox lines
        image = draw_bbox_lines(image, camera, device, image_size, line_width=2)
        
        # Add text label with arrows
        image = add_text_label_5view(image, name, h_arrows, v_arrows)
        
        rendered_images[view_key] = image
    
    # Create black empty cell
    empty = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    
    # Arrange in 3x3 cross layout
    # Row 0: [empty] [top]    [empty]
    # Row 1: [left]  [front]  [right]
    # Row 2: [empty] [bottom] [empty]
    row0 = np.concatenate([empty, rendered_images['top'], empty], axis=1)
    row1 = np.concatenate([rendered_images['left'], rendered_images['front'], rendered_images['right']], axis=1)
    row2 = np.concatenate([empty, rendered_images['bottom'], empty], axis=1)
    
    
    mesh_path = Path(mesh_path)
    input_img_path = mesh_path.parents[4] / 'images' / mesh_path.parents[2].name / "input.png"
    masked_img_path = mesh_path.parent / "input_masked.png"
    if input_img_path.exists() and masked_img_path.exists():
        input_img = cv2.imread(str(input_img_path))
        masked_img = cv2.imread(str(masked_img_path))
        
        # concat them vertically first
        # resize to match width
        h1, w1 = input_img.shape[:2]
        h2, w2 = masked_img.shape[:2]
        
        # resize both to have same wize with empty
        if h1>w1:
            new_h1 = image_size
            new_w1 = int(w1 * (new_h1 / h1))
        else:
            new_w1 = image_size
            new_h1 = int(h1 * (new_w1 / w1))
        input_img_resized = cv2.resize(input_img, (new_w1, new_h1))
        input_img_square = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        input_img_square[-new_h1:, -new_w1:, :] = input_img_resized
        
        if h2>w2:
            new_h2 = image_size
            new_w2 = int(w2 * (new_h2 / h2))
        else:
            new_w2 = image_size
            new_h2 = int(h2 * (new_w2 / w2))
        masked_img_resized = cv2.resize(masked_img, (new_w2, new_h2))
        masked_img_square = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        masked_img_square[-new_h2:, -new_w2:, :] = masked_img_resized
        
        # place objects in empty positions
        row0[:, :image_size, :] = input_img_square
        row2[:, :image_size, :] = masked_img_square
    final_image = np.concatenate([row0, row1, row2], axis=0)
    
    
    # Save image
    cv2.imwrite(str(output_path), final_image)
    print(f"Saved 5-view render to: {output_path}")
    print(f"Output image size: {final_image.shape[1]}x{final_image.shape[0]}")


def render_5views_cross_mesh(mesh, output_path: str, image_size: int = 512) -> None:
    """
    Render 5 orthographic views of a mesh in a 3x3 cross layout.
    +Z is always up in rendered views.
    
    Layout (3x3 grid):
        [empty]  [top]    [empty]
        [left]   [front]  [right]
        [empty]  [bottom] [empty]
    
    Args:
        mesh_path: Path to the GLB mesh file
        output_path: Path to save the output image
        image_size: Size of each view (default 512x512)
        transform_path: Optional path to transforms.pkl file for inverse transform
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    verts = mesh.vertices.to(device)
    faces = mesh.faces.to(dtype=torch.int64, device=device)
    colors = mesh.vertex_attrs.to(device) 
    colors = colors[:, :3] * 2     # vertex colors are scaled by 2 before rendering
    
    
    textures = TexturesVertex(verts_features=[colors])
    meshes = Meshes(verts=[verts], faces=[faces], textures=textures)
    
    
    
    # Get 5 view cameras
    views = get_5view_cameras(device)
    
    # Render each view
    # Order: front, left, right, top, bottom
    rendered_images = {}
    view_names = ['front', 'left', 'right', 'top', 'bottom']
    
    for (camera, name, h_arrows, v_arrows), view_key in zip(views, view_names):
        print(f"Rendering view: {name}")
        
        renderer = create_renderer(camera, device, image_size)
        
        with torch.no_grad():
            images = renderer(meshes)
        
        # Convert to numpy (H, W, C) with values in [0, 255]
        image = images[0, ..., :3].cpu().numpy()
        image = np.clip(image, 0.0, 1.0)
        image = (image * 255).astype(np.uint8)
        
        # Convert RGB to BGR for OpenCV
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Draw +-1 bbox lines
        image = draw_bbox_lines(image, camera, device, image_size, line_width=2)
        
        # Add text label with arrows
        image = add_text_label_5view(image, name, h_arrows, v_arrows)
        
        rendered_images[view_key] = image
    
    # Create black empty cell
    empty = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    
    # Arrange in 3x3 cross layout
    # Row 0: [empty] [top]    [empty]
    # Row 1: [left]  [front]  [right]
    # Row 2: [empty] [bottom] [empty]
    row0 = np.concatenate([empty, rendered_images['top'], empty], axis=1)
    row1 = np.concatenate([rendered_images['left'], rendered_images['front'], rendered_images['right']], axis=1)
    row2 = np.concatenate([empty, rendered_images['bottom'], empty], axis=1)
    
    
    input_img_path = output_path.parents[4] / 'images' / output_path.parents[2].name / "input.png"
    masked_img_path = output_path.parent / "input_masked.png"
    if input_img_path.exists() and masked_img_path.exists():
        input_img = cv2.imread(str(input_img_path))
        masked_img = cv2.imread(str(masked_img_path))
        
        # concat them vertically first
        # resize to match width
        h1, w1 = input_img.shape[:2]
        h2, w2 = masked_img.shape[:2]
        
        # resize both to have same wize with empty
        if h1>w1:
            new_h1 = image_size
            new_w1 = int(w1 * (new_h1 / h1))
        else:
            new_w1 = image_size
            new_h1 = int(h1 * (new_w1 / w1))
        input_img_resized = cv2.resize(input_img, (new_w1, new_h1))
        input_img_square = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        input_img_square[-new_h1:, -new_w1:, :] = input_img_resized
        
        if h2>w2:
            new_h2 = image_size
            new_w2 = int(w2 * (new_h2 / h2))
        else:
            new_w2 = image_size
            new_h2 = int(h2 * (new_w2 / w2))
        masked_img_resized = cv2.resize(masked_img, (new_w2, new_h2))
        masked_img_square = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        masked_img_square[-new_h2:, -new_w2:, :] = masked_img_resized
        
        # place objects in empty positions
        row0[:, :image_size, :] = input_img_square
        row2[:, :image_size, :] = masked_img_square
    final_image = np.concatenate([row0, row1, row2], axis=0)
    
    
    # Save image
    cv2.imwrite(str(output_path), final_image)
    print(f"Saved 5-view render to: {output_path}")
    print(f"Output image size: {final_image.shape[1]}x{final_image.shape[0]}")


def compose_transform(
    scale: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor
) -> Transform3d:
    """
    Args:
        scale: (..., 3) tensor of scale factors
        rotation: (..., 3, 3) tensor of rotation matrices
        translation: (..., 3) tensor of translation vectors
    """
    tfm = Transform3d(dtype=scale.dtype, device=scale.device)
    return tfm.scale(scale).rotate(rotation).translate(translation)


def load_transform_pickle(transform_path: str):
    """Load l2c_transform from pickle file and return inverse (c2l) transform."""
    import pickle
    with open(transform_path, 'rb') as f:
        data = pickle.load(f)
        
        
    if False:
        l2c_transform = data['l2c_transform'][0]  # (4, 4)
        
        # Compute inverse to go from camera space back to canonical (local) space
        c2l_transform = np.linalg.inv(l2c_transform)
    else:
        l2c_transform = compose_transform(
            scale=torch.from_numpy(data['scale']), 
            rotation=torch.from_numpy(data['rotation']), 
            translation=torch.from_numpy(data['translation'])
        )
        c2l_transform = l2c_transform.inverse()
    
    
    
    return c2l_transform


def apply_transform_to_vertices(verts: np.ndarray, transform) -> np.ndarray:
    """Apply 4x4 transformation matrix to vertices.
    
    Args:
        verts: (N, 3) vertices
        transform: (4, 4) transformation matrix
    
    Returns:
        (N, 3) transformed vertices
    """
    if isinstance(transform, Transform3d):
        verts_torch = torch.tensor(verts, dtype=torch.float32)  # (N, 3)
        verts_transformed = transform.transform_points(verts_torch)  # (N, 3)
        verts_transformed = verts_transformed.cpu().numpy() 
    else:
        # Convert to homogeneous coordinates
        ones = np.ones((verts.shape[0], 1), dtype=verts.dtype)
        verts_homo = np.concatenate([verts, ones], axis=1)  # (N, 4)
        
        # Apply transform
        verts_transformed = (transform @ verts_homo.T).T  # (N, 4)
    
    # Return xyz
    return verts_transformed[:, :3]


def load_glb_mesh(mesh_path: str, device: torch.device, inverse_transform= None, additional_forward_transform=None) -> Meshes:
    """Load a GLB mesh file and convert to PyTorch3D Meshes.
    
    Args:
        mesh_path: Path to the GLB mesh file
        device: torch device
        inverse_transform: Optional (4, 4) transformation matrix to apply to vertices
                          (e.g., c2l transform to go back to canonical space)
    """
    mesh = trimesh.load(mesh_path, force='mesh')
    
    verts = mesh.vertices.astype(np.float32)
    
    # Apply inverse transform if provided (e.g., to go from camera space to canonical)
    if inverse_transform is not None:
        verts = apply_transform_to_vertices(verts, inverse_transform)
        
    if additional_forward_transform is not None:
        verts = apply_transform_to_vertices(verts, additional_forward_transform)
    
    verts = torch.tensor(verts, dtype=torch.float32, device=device)
    faces = torch.tensor(mesh.faces, dtype=torch.int64, device=device)
    
    # Priority 1: Use vertex colors (RGB) if available
    if hasattr(mesh.visual, 'vertex_colors') and mesh.visual.vertex_colors is not None:
        vertex_colors = mesh.visual.vertex_colors
        # Convert from [0, 255] to [0, 1], take only RGB (ignore alpha)
        colors = vertex_colors[:, :3].astype(np.float32) / 255.0
        colors = torch.tensor(colors, dtype=torch.float32, device=device)
    # Priority 2: Use vertex normals mapped to colors for visualization
    elif hasattr(mesh, 'vertex_normals') and mesh.vertex_normals is not None:
        normals = mesh.vertex_normals
        colors = (normals + 1) / 2  # Map [-1, 1] to [0, 1]
        colors = torch.tensor(colors, dtype=torch.float32, device=device)
    else:
        colors = torch.ones_like(verts) * 0.7
    
    textures = TexturesVertex(verts_features=[colors])
    meshes = Meshes(verts=[verts], faces=[faces], textures=textures)
    
    return meshes


def create_renderer(camera, device: torch.device, image_size: int = 512):
    """Create a mesh renderer with the given camera."""
    
    raster_settings = RasterizationSettings(
        image_size=image_size,
        blur_radius=0.0,
        faces_per_pixel=1,
    )
    
    lights = PointLights(
        device=device,
        ambient_color=((0.5, 0.5, 0.5),),
        diffuse_color=((0.7, 0.7, 0.7),),
        specular_color=((0.2, 0.2, 0.2),),
        location=[[2.0, 2.0, 2.0]],
    )
    
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(
            cameras=camera,
            raster_settings=raster_settings,
        ),
        shader=SoftPhongShader(
            device=device,
            cameras=camera,
            lights=lights,
            blend_params=BlendParams(background_color=(0.3, 0.3, 0.3))
        ),
    )
    
    return renderer


def draw_bbox_lines(image: np.ndarray, camera, device: torch.device, image_size: int = 512, line_width: int = 2) -> np.ndarray:
    """Draw +-1 bounding box lines on the rendered image."""
    image = image.copy()
    
    # Define the 8 corners of the +-1 bbox
    bbox_corners = np.array([
        [-1, -1, -1],
        [-1, -1,  1],
        [-1,  1, -1],
        [-1,  1,  1],
        [ 1, -1, -1],
        [ 1, -1,  1],
        [ 1,  1, -1],
        [ 1,  1,  1],
    ], dtype=np.float32)
    
    # Define the 12 edges of the bbox (pairs of corner indices)
    edges = [
        (0, 1), (0, 2), (0, 4),  # from corner 0
        (1, 3), (1, 5),          # from corner 1
        (2, 3), (2, 6),          # from corner 2
        (3, 7),                  # from corner 3
        (4, 5), (4, 6),          # from corner 4
        (5, 7),                  # from corner 5
        (6, 7),                  # from corner 6
    ]
    
    # Project 3D points to 2D screen coordinates
    points_3d = torch.tensor(bbox_corners, dtype=torch.float32, device=device).unsqueeze(0)
    
    # Get screen coordinates using camera projection
    screen_points = camera.transform_points_screen(points_3d, image_size=(image_size, image_size))
    screen_points = screen_points[0, :, :2].cpu().numpy()  # Take x, y only
    
    # Draw edges
    line_color = (255, 255, 255)  # White lines (BGR)
    for i, j in edges:
        pt1 = tuple(screen_points[i].astype(int))
        pt2 = tuple(screen_points[j].astype(int))
        cv2.line(image, pt1, pt2, line_color, line_width)
    
    return image

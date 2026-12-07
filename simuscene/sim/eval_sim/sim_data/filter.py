"""
Filtering logic for mesh objects.
Handles filter_ids.txt and gpt_vl_filter_output.json.
"""

import json
from pathlib import Path
from typing import Set, Optional, List
from dataclasses import dataclass


@dataclass
class FilterResult:
    """Result of filtering operation."""
    
    valid_ids: Set[int]
    excluded_ids: Set[int]
    
    # Source tracking
    from_filter_ids_file: Set[int]
    from_post_filter: Set[int]
    
    def __repr__(self):
        return (
            f"FilterResult(valid={len(self.valid_ids)}, "
            f"excluded={len(self.excluded_ids)})"
        )


def load_filter_ids_txt(path: Path) -> Set[int]:
    """
    Load filter IDs from text file.
    Format: one ID per line.
    """
    if not path.exists():
        return set()
    
    ids = set()
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    ids.add(int(line))
                except ValueError:
                    print(f"Warning: Could not parse ID '{line}' in {path}")
    
    return ids


def load_gpt_vl_filter(json_path: Path) -> Set[int]:
    """
    Load filter IDs from gpt_vl_filter_output.json.
    Expected format:
    {
        "remove": [
            {"id": 1, ...},
            {"id": 5, ...},
        ],
        ...
    }
    """
    if not json_path.exists():
        return set()
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    remove_list = data.get("remove", [])
    ids = set()
    
    for item in remove_list:
        if isinstance(item, dict) and "id" in item:
            ids.add(int(item["id"]))
        elif isinstance(item, int):
            ids.add(item)
    
    return ids


def extract_mesh_id_from_path(mesh_dir: Path) -> Optional[int]:
    """
    Extract mesh ID from directory name.
    Expected format: 'obj_0', 'mesh_1', '0', '123', etc.
    """
    name = mesh_dir.name
    
    # Try parsing the whole name as int
    try:
        return int(name)
    except ValueError:
        pass
    
    # Try extracting number after underscore (obj_0, mesh_1, etc.)
    if '_' in name:
        parts = name.split('_')
        for part in reversed(parts):  # Check from end
            try:
                return int(part)
            except ValueError:
                continue
    
    return None


def get_filter_ids(
    mesh_dir: Path,
    filter_ids_file: Optional[str] = "filter_ids.txt",
    post_filter_json: Optional[str] = None,
    data_dir: Optional[Path] = None,
) -> FilterResult:
    """
    Get all IDs to exclude from processing.
    
    Args:
        mesh_dir: Directory containing mesh subdirectories
        filter_ids_file: Filename of filter_ids.txt (relative to mesh_dir)
        post_filter_json: Path to gpt_vl_filter_output.json (relative to data_dir)
        data_dir: Base data directory for resolving post_filter_json path
        
    Returns:
        FilterResult with valid and excluded IDs
    """
    from_filter_ids = set()
    from_post_filter = set()
    
    # Load filter_ids.txt
    if filter_ids_file:
        filter_ids_path = mesh_dir / filter_ids_file
        from_filter_ids = load_filter_ids_txt(filter_ids_path)
        if from_filter_ids:
            print(f"Loaded {len(from_filter_ids)} IDs from {filter_ids_path}")
    
    # Load post-filter JSON
    if post_filter_json and data_dir:
        json_path = data_dir / post_filter_json
        from_post_filter = load_gpt_vl_filter(json_path)
        if from_post_filter:
            print(f"Loaded {len(from_post_filter)} IDs from {json_path}")
    
    # Combine exclusions
    excluded_ids = from_filter_ids | from_post_filter


    # Also filter by names




    
    # Find all mesh IDs in directory
    all_ids = set()
    for subdir in mesh_dir.iterdir():
        if not subdir.is_dir():
            continue
        if subdir.name == "aligned_meshes":  # Skip special directories
            continue
        
        mesh_id = extract_mesh_id_from_path(subdir)
        if mesh_id is not None:
            all_ids.add(mesh_id)
    
    valid_ids = all_ids - excluded_ids
    
    return FilterResult(
        valid_ids=valid_ids,
        excluded_ids=excluded_ids,
        from_filter_ids_file=from_filter_ids,
        from_post_filter=from_post_filter,
    )


def collect_valid_mesh_paths(
    mesh_dir: Path,
    filter_result: FilterResult,
    mesh_filename: str = "sam3d.glb",
) -> List[Path]:
    """
    Collect paths to valid mesh files after filtering.
    
    Args:
        mesh_dir: Directory containing mesh subdirectories
        filter_result: Result from get_filter_ids()
        mesh_filename: Name of mesh file within each subdirectory
        
    Returns:
        List of paths to valid mesh files
    """
    paths = []
    
    for subdir in sorted(mesh_dir.iterdir()):
        if not subdir.is_dir():
            continue
        if subdir.name == "aligned_meshes":
            continue
        
        mesh_id = extract_mesh_id_from_path(subdir)
        if mesh_id is None:
            continue
        
        if mesh_id not in filter_result.valid_ids:
            continue
        
        mesh_path = subdir / mesh_filename
        if mesh_path.exists():
            paths.append(mesh_path)
        else:
            print(f"Warning: Mesh file not found: {mesh_path}")
    
    return paths

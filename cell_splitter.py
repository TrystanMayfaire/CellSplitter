import sys
import numpy as np
from scipy.spatial import cKDTree
import trimesh

REQUIRED_NAMES = ("Nucleus", "Cell_Body", "Cell_Body_Poisson")

def load_mesh(file_path: str):
    loaded = trimesh.load(
        file_path,
        split_object=True,
        split_groups=True,
        process=False
    )

    if not isinstance(loaded, trimesh.Scene):
        raise TypeError(
            f"Expected a trimesh.Scene with split groups, got {type(loaded)}"
        )

    meshes = {}
    for name, geom in loaded.geometry.items():
        clean_name = name.replace('Cell__', '')
        meshes[clean_name] = geom
    missing = [
        req for req in REQUIRED_NAMES if not any(req in key for key in meshes)
    ]
    if missing:
        print(
            f"Error: Missing expected mesh name(s) in '{file_path}': {missing}. "
            f"Found keys: {list(meshes.keys())}",
            file=sys.stderr,
        )
        sys.exit(1)

    return meshes

def get_mesh_by_token(meshes: dict, token: str, exclude: tuple[str, ...] = ()):
  token_lower = token.lower()
  exclude_l = tuple(exc.lower() for exc in exclude)

  matches = [
      key
      for key in meshes
      if token_lower in key.lower() and not any(exc in key.lower() for exc in exclude_l)
  ]
  if not matches:
      raise KeyError(f"No key matched token '{token}' with exclusions {exclude}")
  if len(matches) > 1:
      print(
          f"Warning: Multiple keys matched token '{token}': {matches}. Using 'matches[0]'."
      )
  return meshes[matches[0]]

# Extract meshes from file
file_path = "./P3/p3_c01_for_cell_splitter.obj"
meshes = load_mesh(file_path)

# Extract objects from meshes
nucleus_mesh = get_mesh_by_token(meshes, "Nucleus")
cell_body_mesh = get_mesh_by_token(meshes, "Cell_Body", exclude=("Poisson",))
poisson_mesh = get_mesh_by_token(meshes, "Cell_Body_Poisson")

print(nucleus_mesh)
print(cell_body_mesh)
print(poisson_mesh)
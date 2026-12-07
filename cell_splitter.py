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

import numpy as np
from scipy.spatial import cKDTree


def analyze_near_far_area(
    inner_mesh,
    outer_mesh,
    mode: str = "nearest",  # "nearest" or "all_pairs"
    reduction: str = "min",  # used when mode="all_pairs": "min" or "mean"
    threshold_method: str = "median",  # "median", "midpoint", or "otsu"
    fixed_threshold: float | None = None,
    return_only_scores: bool = False,
):
  inner_centers = np.asarray(inner_mesh.triangles_center)  # shape (N_inner, 3)
  outer_centers = np.asarray(outer_mesh.triangles_center)  # shape (N_outer, 3)
  outer_areas = np.asarray(outer_mesh.area_faces)  # shape (N_outer,)

  if len(outer_centers) == 0:
    return {
        "threshold": 0.0 if fixed_threshold is None else float(fixed_threshold),
        "near_area": 0.0,
        "far_area": 0.0,
        "near_count": 0,
        "far_count": 0,
        "scores": np.array([], dtype=float),
    }

  if len(inner_centers) == 0:
    scores = np.full(len(outer_centers), np.inf, dtype=float)
  elif mode == "nearest":
    # Closest inner face center for each outer face center -> shape (N_outer,)
    tree = cKDTree(inner_centers)
    scores, _ = tree.query(outer_centers, k=1)
    scores = np.asarray(scores, dtype=float)
  elif mode == "all_pairs":
    # Pairwise distance matrix shape (N_outer, N_inner) -> axis=1 reduces across inner faces
    dist_matrix = np.linalg.norm(
        outer_centers[:, None, :] - inner_centers[None, :, :], axis=-1
    )
    if reduction == "min":
      scores = dist_matrix.min(axis=1)
    elif reduction == "mean":
      scores = dist_matrix.mean(axis=1)
    else:
      raise ValueError(f"Unsupported reduction: {reduction}")
  else:
    raise ValueError(f"Unsupported mode: {mode}")

  if return_only_scores:
    return scores

  if fixed_threshold is not None:
    threshold = float(fixed_threshold)
  elif threshold_method == "median":
    threshold = float(np.median(scores))
  elif threshold_method == "midpoint":
    threshold = float(0.5 * (scores.min() + scores.max()))
  elif threshold_method == "otsu":
    finite_scores = scores[np.isfinite(scores)]
    if len(finite_scores) == 0 or np.allclose(
        finite_scores.min(), finite_scores.max()
    ):
      threshold = float(finite_scores[0]) if len(finite_scores) > 0 else 0.0
    else:
      counts, bin_edges = np.histogram(finite_scores, bins=256)
      bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
      w1 = np.cumsum(counts)
      w2 = w1[-1] - w1
      valid = (w1 > 0) & (w2 > 0)
      mu1 = np.cumsum(counts * bin_centers)[valid] / w1[valid]
      mu2 = (np.cumsum((counts * bin_centers)[::-1])[::-1][valid]) / w2[valid]
      between_var = w1[valid] * w2[valid] * (mu1 - mu2) ** 2
      threshold = float(bin_centers[valid][np.argmax(between_var)])
  else:
    raise ValueError(f"Unsupported threshold_method: {threshold_method}")

  near_mask = scores <= threshold
  far_mask = ~near_mask

  return {
      "threshold": threshold,
      "near_area": float(outer_areas[near_mask].sum()),
      "far_area": float(outer_areas[far_mask].sum()),
      "near_count": int(near_mask.sum()),
      "far_count": int(far_mask.sum()),
      "scores": scores,
  }

# Extract meshes from file
file_path = "./P3/p3_c01_for_cell_splitter.obj"
output_path_cb = "./P3/p3_c01_for_cell_splitter_min_distances_cb.csv"
output_path_poisson = "./P3/p3_c01_for_cell_splitter_min_distances_poisson.csv"
meshes = load_mesh(file_path)

# Extract objects from meshes
nucleus_mesh = get_mesh_by_token(meshes, "Nucleus")
cell_body_mesh = get_mesh_by_token(meshes, "Cell_Body", exclude=("Poisson",))
poisson_mesh = get_mesh_by_token(meshes, "Cell_Body_Poisson")

print(nucleus_mesh)
print(cell_body_mesh)
print(poisson_mesh)

results_cell_body = analyze_near_far_area(nucleus_mesh, cell_body_mesh, return_only_scores=True)
#print("Nucleus vs. Cell_Body:", {k: v for k, v in results_cell_body.items() if k != "scores"})
np.savetxt(output_path_cb, results_cell_body, delimiter=",")

results_poisson = analyze_near_far_area(nucleus_mesh, poisson_mesh, return_only_scores=True)
#print("Nucleus vs. Poisson:  ", {k: v for k, v in results_poisson.items() if k != "scores"})
np.savetxt(output_path_poisson, results_poisson, delimiter=",")

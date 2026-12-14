import argparse
import logging
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import trimesh

CUM_AREA_HEADER = (
    "distance_um,cumulative_area_um2,first_derivative,second_derivative"
)

logger = logging.getLogger("cell_splitter")


class MeshValidationError(Exception):
    """Raised when an OBJ file lacks required meshes or cannot be loaded."""


def configure_logging(log_file: Path | None = None) -> None:
    """Configures console and optional file logging."""
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)


def collect_obj_files(input_path: Path) -> list[Path]:
    """Resolves a single OBJ file path or globs all OBJ files in a directory."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: '{input_path}'")

    if input_path.is_file():
        if input_path.suffix.lower() != ".obj":
            raise ValueError(f"Expected an .obj file, got: '{input_path}'")
        return [input_path]

    if input_path.is_dir():
        obj_files = sorted(
            {
                p.resolve()
                for p in input_path.iterdir()
                if p.is_file() and p.suffix.lower() == ".obj"
            },
            key=lambda p: p.name.lower(),
        )
        return obj_files

    raise ValueError(
        f"Input path is neither a file nor a directory: '{input_path}'"
    )


def load_mesh(file_path: Path) -> dict[str, trimesh.Trimesh]:
    """Loads an OBJ scene split by object and group tags.

    Validates that Nucleus and at least one outer surface (Cell_Body or
    Cell_Body_Poisson) are present.
    """
    loaded = trimesh.load(
        str(file_path),
        split_object=True,
        split_groups=True,
        process=False,
    )

    if not isinstance(loaded, trimesh.Scene):
        raise MeshValidationError(
            f"Expected a trimesh.Scene with split groups in '{file_path.name}', "
            f"got {type(loaded)}"
        )

    meshes: dict[str, trimesh.Trimesh] = {}
    for name, geom in loaded.geometry.items():
        if not isinstance(geom, trimesh.Trimesh):
            continue
        clean_name = name.replace("Cell__", "")
        meshes[clean_name] = geom

    has_nucleus = any("nucleus" in k.lower() for k in meshes)
    has_poisson = any("cell_body_poisson" in k.lower() for k in meshes)
    has_cb = any(
        "cell_body" in k.lower() and "poisson" not in k.lower() for k in meshes
    )

    if not has_nucleus:
        raise MeshValidationError(
            f"Missing 'Nucleus' mesh in '{file_path.name}'. "
            f"Found keys: {list(meshes.keys())}"
        )

    if not (has_cb or has_poisson):
        raise MeshValidationError(
            f"Missing outer surface in '{file_path.name}': neither 'Cell_Body' nor "
            f"'Cell_Body_Poisson' was found. Found keys: {list(meshes.keys())}"
        )

    return meshes


def get_mesh_by_token(
    meshes: dict[str, trimesh.Trimesh],
    token: str,
    exclude: tuple[str, ...] = (),
    required: bool = True,
) -> trimesh.Trimesh | None:
    """Retrieves a mesh matching `token` while excluding `exclude` substrings.

    Returns None if `required=False` and no match exists.
    """
    token_lower = token.lower()
    exclude_l = tuple(exc.lower() for exc in exclude)

    matches = [
        key
        for key in meshes
        if token_lower in key.lower()
           and not any(exc in key.lower() for exc in exclude_l)
    ]
    if not matches:
        if required:
            raise MeshValidationError(
                f"No key matched token '{token}' with exclusions {exclude}. "
                f"Available keys: {list(meshes.keys())}"
            )
        return None

    if len(matches) > 1:
        logger.warning(
            "Multiple keys matched token '%s': %s. Using '%s'.",
            token,
            matches,
            matches[0],
        )
    return meshes[matches[0]]


def analyze_near_far_area(
    inner_mesh: trimesh.Trimesh,
    outer_mesh: trimesh.Trimesh,
    mode: str = "nearest",  # "nearest" or "all_pairs"
    reduction: str = "min",  # used when mode="all_pairs": "min" or "mean"
    threshold_method: str = "median",  # "median", "midpoint", or "otsu"
    fixed_threshold: float | None = None,
    return_only_scores: bool = False,
):
    inner_centers = np.asarray(inner_mesh.triangles_center)
    outer_centers = np.asarray(outer_mesh.triangles_center)
    outer_areas = np.asarray(outer_mesh.area_faces)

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
        tree = cKDTree(inner_centers)
        scores, _ = tree.query(outer_centers, k=1)
        scores = np.asarray(scores, dtype=float)
    elif mode == "all_pairs":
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


def compute_cumulative_area_curve(
    distances: np.ndarray,
    face_areas: np.ndarray,
    step: float = 0.2,
    max_dist: float | None = None,
) -> np.ndarray:
    """Computes cumulative outer surface area in fixed distance increments (e.g., 0.2 um)
      along with its first and second derivatives with respect to distance.

      Returns a 2D array with columns:
          [distance_um, cumulative_area_um2, first_derivative, second_derivative]
      """
    finite_mask = np.isfinite(distances)
    dists = np.asarray(distances[finite_mask], dtype=float)
    areas = np.asarray(face_areas[finite_mask], dtype=float)

    if len(dists) == 0:
        return np.empty((0, 4), dtype=float)

    upper = float(np.max(dists)) if max_dist is None else float(max_dist)
    n_steps = int(np.ceil(upper / step))
    grid = np.round(np.arange(n_steps + 1) * step, 10)

    order = np.argsort(dists)
    sorted_dists = dists[order]
    cum_areas_sorted = np.cumsum(areas[order])

    idx = np.searchsorted(sorted_dists, grid, side="right") - 1
    cum_area_curve = np.where(
        idx >= 0, cum_areas_sorted[np.maximum(idx, 0)], 0.0
    )

    first_deriv = np.gradient(cum_area_curve, step)
    second_deriv = np.gradient(first_deriv, step)

    return np.column_stack([grid, cum_area_curve, first_deriv, second_deriv])


def process_obj_file(
    file_path: Path, results_dir: Path, step: float = 0.2
) -> None:
    """Runs minimum-distance and cumulative-area analyses for available outer shells."""
    meshes = load_mesh(file_path)

    nucleus_mesh = get_mesh_by_token(meshes, "Nucleus", required=True)
    cell_body_mesh = get_mesh_by_token(
        meshes, "Cell_Body", exclude=("Poisson",), required=False
    )
    poisson_mesh = get_mesh_by_token(
        meshes, "Cell_Body_Poisson", required=False
    )

    # Collect whichever outer surfaces exist in this OBJ
    outer_targets: dict[str, trimesh.Trimesh] = {}
    if cell_body_mesh is not None:
        outer_targets["cb"] = cell_body_mesh
    if poisson_mesh is not None:
        outer_targets["poisson"] = poisson_mesh

    if not outer_targets:
        raise MeshValidationError(
            f"No outer surfaces available to process in '{file_path.name}'."
        )

    # Compute scores for all available outer shells first
    scores_by_tag: dict[str, np.ndarray] = {}
    max_candidates: list[float] = []

    for tag, outer_mesh in outer_targets.items():
        scores = analyze_near_far_area(
            nucleus_mesh, outer_mesh, return_only_scores=True
        )
        scores_by_tag[tag] = scores
        finite_scores = scores[np.isfinite(scores)]
        if len(finite_scores) > 0:
            max_candidates.append(float(np.max(finite_scores)))

    # Shared upper distance bound across whichever surfaces are present
    shared_max_dist = max(max_candidates) if max_candidates else 0.0
    stem = file_path.stem

    for tag, outer_mesh in outer_targets.items():
        scores = scores_by_tag[tag]
        out_min = results_dir / f"{stem}_min_distances_{tag}.csv"
        out_cum = results_dir / f"{stem}_cum_area_{tag}.csv"

        np.savetxt(out_min, scores, delimiter=",")

        curve = compute_cumulative_area_curve(
            scores,
            np.asarray(outer_mesh.area_faces),
            step=step,
            max_dist=shared_max_dist,
        )
    np.savetxt(
        out_cum,
        curve,
        delimiter=",",
        header=CUM_AREA_HEADER,
        comments="",
    )

    logger.info(
        "Completed '%s' (surfaces: %s) -> wrote outputs to '%s'",
        file_path.name,
        ", ".join(outer_targets.keys()),
        results_dir,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute nucleus-to-outer-shell minimum distances and cumulative areas."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default="./P3",
        help="Path to an .obj file or a folder containing .obj files (default: ./P3).",
    )
    parser.add_argument(
        "-o",
        "--results-dir",
        type=Path,
        default=None,
        help="Directory for output CSVs (default: <input_dir>/results).",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.2,
        help="Distance increment in um for cumulative area curve (default: 0.2).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path)

    base_dir = input_path if input_path.is_dir() else input_path.parent
    results_dir = args.results_dir if args.results_dir is not None else (base_dir / "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    configure_logging(log_file=results_dir / "skipped_and_errors.log")

    obj_files = collect_obj_files(input_path)
    if not obj_files:
        logger.warning("No .obj files found in '%s'.", input_path)
        return

    logger.info("Found %d OBJ file(s) to process.", len(obj_files))
    succeeded = 0
    skipped: list[str] = []

    for obj_file in obj_files:
        try:
            process_obj_file(obj_file, results_dir=results_dir, step=args.step)
            succeeded += 1
        except MeshValidationError as exc:
            logger.error("Skipping '%s': %s", obj_file.name, exc)
            skipped.append(obj_file.name)
        except Exception as exc:
            logger.exception("Unexpected error on '%s': %s", obj_file.name, exc)
            skipped.append(obj_file.name)

    logger.info(
        "Finished batch run: %d succeeded, %d skipped. Results folder: '%s'",
        succeeded,
        len(skipped),
        results_dir,
    )
    if skipped:
        logger.warning("Skipped files: %s", skipped)


if __name__ == "__main__":
    main()

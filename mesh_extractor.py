import argparse
import logging
from pathlib import Path
import sys
import threading
import time
import numpy as np
import pymeshlab
import rhino3dm
from scipy.spatial import cKDTree
import trimesh
import os

os.environ["IGL_NUM_THREADS"] = "32"
import igl

try:
    from tqdm import tqdm
except ImportError:  # Graceful fallback if tqdm is not installed
    tqdm = None

logger = logging.getLogger("cell_step1")


class _TqdmStreamHandler(logging.StreamHandler):
    """Writes log lines through tqdm.write when available to keep progress bars clean."""

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        if tqdm is not None:
            tqdm.write(msg, file=sys.stderr)
        else:
            sys.stderr.write(msg + self.terminator)
            self.flush()


def _emit_heartbeat(message: str) -> None:
    if tqdm is not None:
        tqdm.write(message, file=sys.stderr)
        sys.stderr.flush()
    else:
        print(message, file=sys.stderr, flush=True)


def _run_with_heartbeat(fn, label: str, interval_sec: float = 5.0):
    """Runs `fn()` in a thread while emitting periodic heartbeat lines every `interval_sec`s."""
    result: list = []
    error: list[BaseException] = []
    done = threading.Event()

    def _worker() -> None:
        try:
            result.append(fn())
        except BaseException as exc:  # noqa: BLE001
            error.append(exc)
        finally:
            done.set()

    start = time.monotonic()
    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    next_beat = interval_sec
    while not done.wait(timeout=1.0):
        elapsed = time.monotonic() - start
        if elapsed >= next_beat:
            _emit_heartbeat(f"[HEARTBEAT] {label} running ({elapsed:.1f}s elapsed)...")
            next_beat += interval_sec

    thread.join()
    if error:
        raise error[0]
    return result[0], time.monotonic() - start


def configure_logging(log_file: Path | None = None) -> None:
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    ch = _TqdmStreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)


def _rhino_mesh_to_trimesh(rmesh: rhino3dm.Mesh) -> trimesh.Trimesh:
    verts = np.array([[p.X, p.Y, p.Z] for p in rmesh.Vertices], dtype=np.float64)
    faces: list[list[int]] = []
    for i in range(len(rmesh.Faces)):
        f = rmesh.Faces[i]
        if f[2] == f[3]:
            faces.append([f[0], f[1], f[2]])
        else:
            faces.append([f[0], f[1], f[2]])
            faces.append([f[0], f[2], f[3]])

    tm = trimesh.Trimesh(
        vertices=verts,
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    if len(rmesh.Normals) == len(rmesh.Vertices) and len(rmesh.Normals) > 0:
        tm.vertex_normals = np.array(
            [[n.X, n.Y, n.Z] for n in rmesh.Normals], dtype=np.float64
        )
    return tm


def _brep_cached_to_trimesh(brep: rhino3dm.Brep) -> trimesh.Trimesh | None:
    """Extracts and combines any cached meshes stored on individual BrepFaces."""
    face_meshes: list[trimesh.Trimesh] = []
    for i in range(len(brep.Faces)):
        face = brep.Faces[i]
        rmesh = face.GetMesh(rhino3dm.MeshType.Any)
        if rmesh is None or len(rmesh.Vertices) == 0 or len(rmesh.Faces) == 0:
            continue
        tm = _rhino_mesh_to_trimesh(rmesh)
        if len(tm.faces) > 0:
            face_meshes.append(tm)

    if not face_meshes:
        return None
    return (
        face_meshes[0]
        if len(face_meshes) == 1
        else trimesh.util.concatenate(face_meshes)
    )


def _geometry_to_trimesh(geom: rhino3dm.GeometryBase) -> trimesh.Trimesh | None:
    """Converts a Rhino Mesh or cached Brep face meshes into a trimesh.Trimesh."""
    if isinstance(geom, rhino3dm.Mesh):
        if len(geom.Vertices) == 0 or len(geom.Faces) == 0:
            return None
        tm = _rhino_mesh_to_trimesh(geom)
        return tm if len(tm.faces) > 0 else None

    if isinstance(geom, rhino3dm.Brep):
        return _brep_cached_to_trimesh(geom)

    return None


def extract_by_layer(
    model: rhino3dm.File3dm,
    target_layer_substring: str,
    exclude_substring: str | None = None,
) -> trimesh.Trimesh | None:
    """Collects and merges all convertible meshes on layers matching `target_layer_substring`."""
    layers = {str(layer.Index): layer.FullPath for layer in model.Layers}
    inc = target_layer_substring.lower()
    exc = exclude_substring.lower() if exclude_substring else None

    parts: list[trimesh.Trimesh] = []
    for obj in model.Objects:
        layer_path = layers.get(str(obj.Attributes.LayerIndex), "")
        lp_lower = layer_path.lower()
        if inc in lp_lower and (exc is None or exc not in lp_lower):
            tm = _geometry_to_trimesh(obj.Geometry)
            if tm is not None:
                parts.append(tm)

    if not parts:
        return None
    return parts[0] if len(parts) == 1 else trimesh.util.concatenate(parts)


def _prepare_mesh_for_processing(
    mesh: trimesh.Trimesh,
    max_faces: int,
    label: str = "mesh",
) -> trimesh.Trimesh:
    """Welds unwelded vertices, keeps the primary component, and decimates to `max_faces`."""
    m = mesh.copy()
    # Weld coincident vertices so unwelded triangles become a connected mesh
    m.merge_vertices()
    m.remove_unreferenced_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()

    logger.info(
        "Welded '%s': %d vertices, %d faces.",
        label,
        len(m.vertices),
        len(m.faces),
    )

    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        largest = max(parts, key=lambda p: float(p.area))
        if len(largest.faces) >= max(100, int(0.1 * len(m.faces))):
            m = largest
            m.remove_unreferenced_vertices()

    orig_faces = len(m.faces)
    if orig_faces <= max_faces or not hasattr(
        pymeshlab.MeshSet, "meshing_decimation_quadric_edge_collapse"
    ):
        return m

    ms = pymeshlab.MeshSet()
    ms.add_mesh(
        pymeshlab.Mesh(
            vertex_matrix=np.asarray(m.vertices, dtype=np.float64),
            face_matrix=np.asarray(m.faces, dtype=np.int32),
        ),
        f"{label}_decimate",
    )
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=int(max_faces),
        qualitythr=0.5,
        preserveboundary=True,
        boundaryweight=1.0,
        preservenormal=True,
    )
    m_dec = ms.current_mesh()
    candidate = trimesh.Trimesh(
        vertices=np.asarray(m_dec.vertex_matrix(), dtype=np.float64),
        faces=np.asarray(m_dec.face_matrix(), dtype=np.int64),
        process=True,
    )

    min_expected_faces = min(max(500, max_faces // 2), orig_faces)
    if len(candidate.faces) >= min_expected_faces and len(candidate.vertices) >= 4:
        return candidate

    logger.warning(
        "Decimation on '%s' collapsed to %d faces; keeping welded mesh (%d"
        " faces).",
        label,
        len(candidate.faces),
        orig_faces,
    )
    return m


def _largest_single_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Returns a single mesh object by keeping the largest connected component."""
    parts = mesh.split(only_watertight=False)
    if not parts:
        return mesh
    # Pick largest by number of faces (or volume when watertight)
    return max(parts, key=lambda m: len(m.faces))


def is_nucleus_enclosed(
    nucleus_mesh: trimesh.Trimesh,
    poisson_mesh: trimesh.Trimesh,
    winding_threshold: float = 0.5,
) -> tuple[bool, float]:
    """Computes vertex enclosure using C++ Fast Winding Numbers."""
    t0 = time.monotonic()
    pts = np.ascontiguousarray(nucleus_mesh.vertices, dtype=np.float64)
    v_outer = np.ascontiguousarray(poisson_mesh.vertices, dtype=np.float64)
    f_outer = np.ascontiguousarray(poisson_mesh.faces, dtype=np.int32)

    total_pts = len(pts)
    if total_pts == 0 or len(v_outer) == 0:
        return False, 0.0

    # 1. Instant AABB pre-filter (eliminates obvious outside points in ~0.1ms)
    b_min, b_max = poisson_mesh.bounds
    in_aabb = np.all((pts >= b_min) & (pts <= b_max), axis=1)

    inside_mask = np.zeros(total_pts, dtype=bool)
    candidate_pts = pts[in_aabb]

    # 2. Vectorized C++ Winding Number (w > 0.5 means strictly inside)
    if len(candidate_pts) > 0:
        # Calibrate winding sign using nucleus centroid (handles inverted face winding)
        center = np.ascontiguousarray(
            np.asarray(nucleus_mesh.centroid, dtype=np.float64).reshape(1, 3)
        )
        w_center = float(igl.fast_winding_number(v_outer, f_outer, center)[0])
        sign = -1.0 if w_center < 0.0 else 1.0

        w = igl.fast_winding_number(v_outer, f_outer, candidate_pts) * sign
        inside_mask[in_aabb] = w > winding_threshold

    inside_count = int(np.count_nonzero(inside_mask))
    inside_frac = inside_count / total_pts
    outside_pts = pts[~inside_mask]

    if len(outside_pts) > 0:
        logger.warning(
            "Outside nucleus vertex count=%d; sample coords: %s",
            len(outside_pts),
            np.round(outside_pts[:5], 6).tolist(),
        )

    logger.info(
        "Enclosure check completed in %.3fs (%d/%d nucleus vertices inside).",
        time.monotonic() - t0,
        inside_count,
        total_pts,
    )
    return inside_count == total_pts, inside_frac


def _repair_poisson_mesh(
    ms: pymeshlab.MeshSet, max_hole_size: int = 100
) -> trimesh.Trimesh:
    """Keeps the single largest Poisson component, repairs it if needed, and checks watertightness."""
    m_out = ms.current_mesh()
    raw_mesh = trimesh.Trimesh(
        vertices=np.asarray(m_out.vertex_matrix(), dtype=np.float64),
        faces=np.asarray(m_out.face_matrix(), dtype=np.int64),
        process=False,
    )
    if len(raw_mesh.faces) == 0:
        return raw_mesh

    # 1. Isolate the single largest connected component first
    primary_mesh = _largest_single_mesh(raw_mesh)
    primary_mesh.remove_unreferenced_vertices()

    # 2. Fast path if the primary mesh is already watertight
    if primary_mesh.is_watertight:
        primary_mesh.fix_normals()
        return primary_mesh

    # 3. Repair the primary mesh in PyMeshLab only when not already watertight
    repair_ms = pymeshlab.MeshSet()
    repair_ms.add_mesh(
        pymeshlab.Mesh(
            vertex_matrix=np.asarray(primary_mesh.vertices, dtype=np.float64),
            face_matrix=np.asarray(primary_mesh.faces, dtype=np.int32),
        ),
        "poisson_primary",
    )

    for filter_name in (
            "meshing_remove_duplicate_vertices",
            "meshing_remove_duplicate_faces",
            "meshing_remove_null_faces",
            "meshing_remove_unreferenced_vertices",
            "meshing_repair_non_manifold_edges",
            "meshing_repair_non_manifold_vertices",
    ):
        fn = getattr(repair_ms, filter_name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    close_fn = getattr(repair_ms, "meshing_close_holes", None)
    if callable(close_fn):
        try:
            close_fn(maxholesize=int(max_hole_size))
        except Exception:
            pass

    m_repaired = repair_ms.current_mesh()
    repaired_mesh = trimesh.Trimesh(
        vertices=np.asarray(m_repaired.vertex_matrix(), dtype=np.float64),
        faces=np.asarray(m_repaired.face_matrix(), dtype=np.int64),
        process=True,
    )
    if len(repaired_mesh.faces) == 0:
        return repaired_mesh

    repaired_mesh = _largest_single_mesh(repaired_mesh)
    repaired_mesh.remove_unreferenced_vertices()

    if not repaired_mesh.is_watertight:
        trimesh.repair.fill_holes(repaired_mesh)

    repaired_mesh.fix_normals()
    return repaired_mesh


def _fast_mesh_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """Computes exact closed-mesh volume via signed tetrahedra in microseconds."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    return abs(float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum())) / 6.0


def _fast_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Computes area-weighted vertex normals using vectorized NumPy."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)  # Magnitude is 2x triangle area

    vert_normals = np.zeros_like(verts)
    np.add.at(vert_normals, faces[:, 0], face_normals)
    np.add.at(vert_normals, faces[:, 1], face_normals)
    np.add.at(vert_normals, faces[:, 2], face_normals)

    norms = np.linalg.norm(vert_normals, axis=1, keepdims=True)
    return np.divide(vert_normals, norms, out=vert_normals, where=norms > 1e-12)


def _expand_locally_to_enclose_nucleus(
    poisson_mesh: trimesh.Trimesh,
    nucleus_mesh: trimesh.Trimesh,
    cb_vol: float,
    max_rel_vol_diff: float,
    max_rounds: int = 12,
    radius_scale: float = 0.08,
    step_scale: float = 0.004,
) -> tuple[trimesh.Trimesh, bool, float]:
    """Locally pushes Poisson vertices near outside nucleus vertices outward until 100% enclosed."""
    # Ensure base mesh has consistent outward normals once up front
    base_mesh = poisson_mesh.copy()
    base_mesh.fix_normals()
    if base_mesh.volume < 0:
        base_mesh.invert()

    nuc_verts = np.ascontiguousarray(nucleus_mesh.vertices, dtype=np.float64)
    total_pts = len(nuc_verts)
    curr_verts = np.ascontiguousarray(base_mesh.vertices, dtype=np.float64).copy()
    faces_i32 = np.ascontiguousarray(base_mesh.faces, dtype=np.int32)
    faces_i64 = faces_i32.astype(np.int64)

    if total_pts == 0 or len(curr_verts) == 0:
        return base_mesh, False, 0.0

    # Initial fast winding number check on all nucleus vertices
    w_init = igl.fast_winding_number(curr_verts, faces_i32, nuc_verts)
    active_outside = np.ascontiguousarray(nuc_verts[w_init <= 0.5])
    if len(active_outside) == 0:
        return base_mesh, True, 1.0

    ext = float(np.linalg.norm(curr_verts.max(axis=0) - curr_verts.min(axis=0)))
    radius = max(ext * radius_scale, 1e-3)
    delta = max(ext * step_scale, 1e-4)

    curr_normals = _fast_vertex_normals(curr_verts, faces_i64)

    for round_idx in range(1, max_rounds + 1):
        if len(active_outside) == 0:
            break

        # Build KD-tree on active_outside first (much smaller than curr_verts!)
        out_tree = cKDTree(active_outside)
        d_to_out, _ = out_tree.query(curr_verts, k=1, distance_upper_bound=radius, workers=-1)
        near_indices = np.flatnonzero(np.isfinite(d_to_out))

        if len(near_indices) == 0:
            p_tree = cKDTree(curr_verts)
            _, nn_v = p_tree.query(active_outside, k=1, workers=-1)
            near_indices = np.unique(nn_v)
            d_near, _ = out_tree.query(curr_verts[near_indices], k=1, workers=-1)
        else:
            d_near = d_to_out[near_indices]

        weights = np.clip(1.0 - (d_near / radius), 0.15, 1.0)

        next_verts = curr_verts.copy()
        next_verts[near_indices] += curr_normals[near_indices] * (delta * weights[:, None])

        # Check volume limit directly with NumPy
        new_vol = _fast_mesh_volume(next_verts, faces_i64)
        rel_diff = abs(new_vol - cb_vol) / cb_vol
        if rel_diff >= max_rel_vol_diff:
            logger.info(
                "Local expansion round %d hit volume limit (diff=%.2f%% >= %.2f%%).",
                round_idx,
                rel_diff * 100.0,
                max_rel_vol_diff * 100.0,
            )
            break

        curr_verts = next_verts
        curr_normals = _fast_vertex_normals(curr_verts, faces_i64)

        # Fast C++ winding number check only on remaining outside points
        w_sub = igl.fast_winding_number(curr_verts, faces_i32, active_outside)
        active_outside = np.ascontiguousarray(active_outside[w_sub <= 0.5])

    # Final verification across all nucleus vertices
    w_final = igl.fast_winding_number(curr_verts, faces_i32, nuc_verts)
    inside_count = int(np.count_nonzero(w_final > 0.5))
    final_frac = inside_count / total_pts

    expanded_mesh = trimesh.Trimesh(
        vertices=curr_verts, faces=faces_i64, process=False
    )
    if not expanded_mesh.is_watertight:
        logger.warning(
            "Expanded mesh lost watertightness; attempting repair and re-check..."
        )
        repair_ms = pymeshlab.MeshSet()
        repair_ms.add_mesh(
            pymeshlab.Mesh(
                vertex_matrix=np.asarray(expanded_mesh.vertices, dtype=np.float64),
                face_matrix=np.asarray(expanded_mesh.faces, dtype=np.int32),
            ),
            "expanded_repair",
        )
        repaired_expanded = _repair_poisson_mesh(repair_ms)

        if len(repaired_expanded.faces) > 0 and repaired_expanded.is_watertight:
            exp_vol = abs(float(repaired_expanded.volume))
            exp_rel_diff = abs(exp_vol - cb_vol) / cb_vol
            v_rep = np.ascontiguousarray(repaired_expanded.vertices, dtype=np.float64)
            f_rep = np.ascontiguousarray(repaired_expanded.faces, dtype=np.int32)
            w_rep = igl.fast_winding_number(v_rep, f_rep, nuc_verts)
            rep_inside = int(np.count_nonzero(w_rep > 0.5))
            rep_frac = rep_inside / max(total_pts, 1)

            if rep_inside == total_pts and exp_rel_diff < max_rel_vol_diff:
                logger.info(
                    "Repaired expanded mesh is watertight and 100%% enclosed"
                    " (diff=%.2f%%).",
                    exp_rel_diff * 100.0,
                )
                return repaired_expanded, True, 1.0

            logger.warning(
                "Repaired expanded mesh did not pass enclosure/volume check"
                " (enclosed=%.2f%%, diff=%.2f%%); falling back to base mesh.",
                rep_frac * 100.0,
                exp_rel_diff * 100.0,
            )
        else:
            logger.warning(
                "Expanded mesh could not be repaired to watertight; falling back"
                " to base mesh."
            )

        w_base = igl.fast_winding_number(
            np.ascontiguousarray(base_mesh.vertices, dtype=np.float64),
            faces_i32,
            nuc_verts,
        )
        base_in = int(np.count_nonzero(w_base > 0.5))
        return base_mesh, base_in == total_pts, base_in / max(total_pts, 1)

    return expanded_mesh, inside_count == total_pts, final_frac


def reconstruct_poisson_meshlab(
    cell_body_mesh: trimesh.Trimesh,
    nucleus_mesh: trimesh.Trimesh,
    depths: tuple[int, ...] = (6, 7, 8, 9, 10),
    max_rel_vol_diff: float = 0.05,
) -> trimesh.Trimesh:
    """Selects the watertight Screened Poisson reconstruction that completely

      encloses `nucleus_mesh` and minimizes volume difference vs. `cell_body_mesh`.
      """
    clean_cb = cell_body_mesh.copy()
    clean_cb.remove_unreferenced_vertices()
    clean_cb.update_faces(clean_cb.nondegenerate_faces())
    clean_cb.remove_unreferenced_vertices()

    cb_vol = abs(float(clean_cb.volume))
    if cb_vol <= 0.0:
        raise ValueError(
            "Cell_Body volume is zero; verify normals and watertightness."
        )

    max_faces = min(40_000, len(clean_cb.faces))
    cb_for_poisson = _prepare_mesh_for_processing(
        clean_cb,
        max_faces=max_faces,
        label="cell_body",
    )
    logger.info(
        "Cell_Body for Poisson: %d vertices, %d faces (orig vol=%.6f)",
        len(cb_for_poisson.vertices),
        len(cb_for_poisson.faces),
        cb_vol,
    )

    verts_in = np.asarray(cb_for_poisson.vertices, dtype=np.float64)
    faces_in = np.asarray(cb_for_poisson.faces, dtype=np.int32)

    # Store valid candidates as (rel_vol_diff, depth, mesh)
    valid_candidates: list[tuple[float, int, trimesh.Trimesh]] = []

    # Verify that the nucleus is fully enclosed by the cell body
    (enclosed_by_cb, inside_frac_cb), _ = _run_with_heartbeat(
        lambda: is_nucleus_enclosed(nucleus_mesh, clean_cb),
        label="Checking nucleus enclosure",
        interval_sec=5.0,
    )

    logger.info(
        "Nucleus enclosed by cell body=%s (%.2f%%)",
        enclosed_by_cb,
        inside_frac_cb * 100.0,
    )
    if not enclosed_by_cb and clean_cb.is_watertight:
        n_pts = np.asarray(nucleus_mesh.vertices, dtype=np.float64)
        cb_center = np.asarray(nucleus_mesh.centroid, dtype=np.float64).reshape(
            1, 3
        )
        if not bool(np.asarray(clean_cb.contains(cb_center), dtype=bool)[0]):
            clean_cb.invert()
        outside_idx = np.flatnonzero(
            ~np.asarray(clean_cb.contains(n_pts), dtype=bool)
        )
        logger.warning(
            "Original Cell_Body has %d nucleus vertices outside; first few"
            " coords: %s",
            len(outside_idx),
            np.round(n_pts[outside_idx[:5]], 6).tolist(),
        )

    for depth in depths:
        logger.info("Running Screened Poisson at depth=%d...", depth)
        ms = pymeshlab.MeshSet()
        ms.add_mesh(
            pymeshlab.Mesh(vertex_matrix=verts_in, face_matrix=faces_in),
            "cell_body",
        )

        if hasattr(ms, "meshing_remove_unreferenced_vertices"):
            ms.meshing_remove_unreferenced_vertices()
        if hasattr(ms, "compute_normal_per_vertex"):
            ms.compute_normal_per_vertex()
        elif hasattr(ms, "compute_normal_for_point_clouds"):
            ms.compute_normal_for_point_clouds()

        v_curr = np.asarray(ms.current_mesh().vertex_matrix(), dtype=np.float64)
        f_curr = np.asarray(ms.current_mesh().face_matrix(), dtype=np.int32)
        n_curr = np.asarray(
            ms.current_mesh().vertex_normal_matrix(), dtype=np.float64
        )
        norms = np.linalg.norm(n_curr, axis=1)
        if np.any(norms <= 1e-12):
            valid_mask = norms > 1e-12
            remap = np.full(len(v_curr), -1, dtype=np.int32)
            remap[valid_mask] = np.arange(int(valid_mask.sum()), dtype=np.int32)
            keep_faces = np.all(remap[f_curr] >= 0, axis=1)
            ms = pymeshlab.MeshSet()
            ms.add_mesh(
                pymeshlab.Mesh(
                    vertex_matrix=v_curr[valid_mask],
                    face_matrix=remap[f_curr[keep_faces]],
                    v_normals_matrix=n_curr[valid_mask],
                ),
                "cell_body_clean",
            )

        _, poisson_sec = _run_with_heartbeat(
            lambda: ms.generate_surface_reconstruction_screened_poisson(
                depth=int(depth), preclean=True
            ),
            label=f"Screened Poisson depth={depth}",
            interval_sec=15.0,
        )
        logger.info(
            "Screened Poisson depth=%d finished in %.1fs; repairing mesh...",
            depth,
            poisson_sec,
        )

        p_mesh, repair_sec = _run_with_heartbeat(
            lambda: _repair_poisson_mesh(ms),
            label=f"Repairing Poisson depth={depth}",
            interval_sec=5.0,
        )
        if len(p_mesh.faces) == 0:
            continue
        logger.info("Repaired Poisson depth=%d in %.1fs.", depth, repair_sec)

        if not p_mesh.is_watertight:
            logger.warning(
                "Poisson depth=%d still not watertight after repair "
                "(is_winding_consistent=%s, euler=%d); skipping.",
                depth,
                p_mesh.is_winding_consistent,
                p_mesh.euler_number,
            )
            continue

        p_vol = abs(float(p_mesh.volume))
        rel_diff = abs(p_vol - cb_vol) / cb_vol
        (enclosed, inside_frac), enc_sec = _run_with_heartbeat(
            lambda: is_nucleus_enclosed(nucleus_mesh, p_mesh),
            label=f"Enclosure check depth={depth}",
            interval_sec=5.0,
        )
        logger.info("Enclosure check depth=%d finished in %.1fs.", depth, enc_sec)

        if not enclosed and rel_diff < max_rel_vol_diff:
            (expanded_mesh, expanded_ok, expanded_frac), exp_sec = (
                _run_with_heartbeat(
                    lambda: _expand_locally_to_enclose_nucleus(
                        p_mesh,
                        nucleus_mesh,
                        cb_vol=cb_vol,
                        max_rel_vol_diff=max_rel_vol_diff,
                    ),
                    label=f"Local expansion depth={depth}",
                    interval_sec=5.0,
                )
            )
            logger.info(
                "Local expansion depth=%d finished in %.1fs (enclosed=%s, %.2f%%).",
                depth,
                exp_sec,
                expanded_ok,
                expanded_frac * 100.0,
            )
            if expanded_ok:
                p_mesh = expanded_mesh
                p_vol = abs(float(p_mesh.volume))
                rel_diff = abs(p_vol - cb_vol) / cb_vol
                enclosed = True
                inside_frac = expanded_frac

        logger.info(
            "Poisson depth=%d: faces=%d, vol=%.6f (diff=%.2f%%),"
            " nucleus_enclosed=%s (%.2f%%)",
            depth,
            len(p_mesh.faces),
            p_vol,
            rel_diff * 100.0,
            enclosed,
            inside_frac * 100.0,
        )

        if enclosed and rel_diff < max_rel_vol_diff:
            valid_candidates.append((rel_diff, depth, p_mesh))

    if not valid_candidates:
        raise RuntimeError(
            f"No watertight Poisson depth in {depths} completely enclosed the"
            f" nucleus with <{max_rel_vol_diff * 100.0:.1f}% volume difference."
        )

    # Pick the candidate with the minimum relative volume difference
    valid_candidates.sort(key=lambda item: item[0])
    best_diff, best_depth, best_mesh = valid_candidates[0]
    logger.info(
        "Selected Poisson depth=%d with minimum volume difference %.2f%%.",
        best_depth,
        best_diff * 100.0,
    )
    return best_mesh


def export_combined_obj(
    out_obj_path: Path,
    nucleus_mesh: trimesh.Trimesh,
    poisson_mesh: trimesh.Trimesh,
) -> None:
    """Exports Nucleus and Cell_Body_Poisson into one OBJ with `g` group tags."""
    logger.info("Exporting combined OBJ to '%s'...", out_obj_path)
    out_obj_path.parent.mkdir(parents=True, exist_ok=True)

    def _block(
        group_name: str, mesh: trimesh.Trimesh, v_offset: int
    ) -> tuple[list[str], int]:
        lines = [f"g {group_name}"]
        v = np.asarray(mesh.vertices, dtype=np.float64)
        f = np.asarray(mesh.faces, dtype=np.int64) + 1 + v_offset

        for x, y, z in v:
            lines.append(f"v {x:.8f} {y:.8f} {z:.8f}")

        if mesh.vertex_normals is not None and len(mesh.vertex_normals) == len(v):
            for nx, ny, nz in np.asarray(mesh.vertex_normals, dtype=np.float64):
                lines.append(f"vn {nx:.8f} {ny:.8f} {nz:.8f}")
            for i0, i1, i2 in f:
                lines.append(f"f {i0}//{i0} {i1}//{i1} {i2}//{i2}")
        else:
            for i0, i1, i2 in f:
                lines.append(f"f {i0} {i1} {i2}")

        return lines, v_offset + len(v)

    lines = ["# Step 1 combined OBJ for CellSplitter"]
    offset = 0
    n_lines, offset = _block("Nucleus", nucleus_mesh, offset)
    p_lines, _ = _block("Cell_Body_Poisson", poisson_mesh, offset)
    lines.extend(n_lines)
    lines.extend(p_lines)
    out_obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def process_3dm_file(
    file_path: Path,
    out_dir: Path,
    depths: tuple[int, ...],
    max_rel_vol_diff: float,
) -> None:
    logger.info("Reading 3DM file '%s'...", file_path.name)
    model = rhino3dm.File3dm.Read(str(file_path))
    if model is None:
        raise RuntimeError(f"Could not read 3DM file: '{file_path}'")

    logger.info(
        "Loaded '%s' (%d objects). Extracting Nucleus...",
        file_path.name,
        len(model.Objects),
    )
    raw_nucleus = extract_by_layer(model, "Cell::Nucleus")
    if raw_nucleus is None:
        raise ValueError(
            f"Missing or unmeshed Nucleus on 'Cell::Nucleus' in '{file_path.name}'."
        )

    nucleus_mesh = _prepare_mesh_for_processing(
        raw_nucleus,
        max_faces=10_000,
        label="nucleus",
    )
    logger.info(
        "Nucleus prepared: %d vertices, %d faces (down from %d faces).",
        len(nucleus_mesh.vertices),
        len(nucleus_mesh.faces),
        len(raw_nucleus.faces),
    )

    poisson_mesh = extract_by_layer(model, "poisson")
    if poisson_mesh is None:
        logger.info(
            "No existing Poisson layer in '%s'; extracting 'Cell::Cell Body'...",
            file_path.name,
        )
        cell_body_mesh = extract_by_layer(
            model, "Cell::Cell Body", exclude_substring="poisson"
        )
        if cell_body_mesh is None:
            raise ValueError(
                "Neither Poisson mesh nor 'Cell::Cell Body' mesh found in"
                f" '{file_path.name}'."
            )
        poisson_mesh = reconstruct_poisson_meshlab(
            cell_body_mesh,
            nucleus_mesh,
            depths=depths,
            max_rel_vol_diff=max_rel_vol_diff,
        )
    else:
        logger.info("Found existing Poisson mesh in '%s'.", file_path.name)

    out_obj = out_dir / f"{file_path.stem}_for_cell_splitter.obj"
    export_combined_obj(out_obj, nucleus_mesh, poisson_mesh)
    logger.info("Completed '%s' -> '%s'", file_path.name, out_obj)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Step 1: Extract Nucleus and Poisson mesh from .3dm files into OBJ."
        )
    )
    parser.add_argument(
        "-f",
        "--filename",
        required=True,
        help="Path to a .3dm file or a folder containing .3dm files.",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=None,
        help="Output folder for OBJ files (default: <input_dir>/obj_step1).",
    )
    parser.add_argument(
        "--depths",
        type=int,
        nargs="+",
        default=[6, 7, 8, 9, 10, 11],
        help="Candidate MeshLab Screened Poisson octree depths.",
    )
    parser.add_argument(
        "--max-vol-diff",
        type=float,
        default=0.05,
        help="Max allowed relative volume difference vs Cell_Body (default: 0.05).",
    )
    args = parser.parse_args()

    input_path = Path(args.filename)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: '{input_path}'")

    base_dir = input_path if input_path.is_dir() else input_path.parent
    out_dir = (
        args.out_dir if args.out_dir is not None else (base_dir / "extracted_OBJs")
    )
    configure_logging(log_file=out_dir / "step1_errors.log")

    if input_path.is_file():
        files_3dm = [input_path]
    else:
        files_3dm = sorted(
            p
            for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() == ".3dm"
        )

    logger.info("Found %d .3dm file(s) to process.", len(files_3dm))
    file_iter = (
        tqdm(files_3dm, desc="Processing 3DM files", unit="file")
        if tqdm is not None
        else files_3dm
    )

    succeeded = 0
    skipped: list[str] = []

    for f3dm in file_iter:
        if tqdm is not None:
            file_iter.set_postfix_str(f3dm.name)
        try:
            process_3dm_file(
                f3dm,
                out_dir=out_dir,
                depths=tuple(args.depths),
                max_rel_vol_diff=args.max_vol_diff,
            )
            succeeded += 1
        except Exception as exc:
            logger.error("Skipped '%s': %s", f3dm.name, exc)
            skipped.append(f3dm.name)

    logger.info(
        "Batch complete: %d succeeded, %d skipped. Output folder: '%s'",
        succeeded,
        len(skipped),
        out_dir,
    )


if __name__ == "__main__":
    main()

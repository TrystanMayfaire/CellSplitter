import argparse
from pathlib import Path
import re
import rhino3dm
import uuid

# Canonical casing overrides for multi-word or domain terms
SPECIAL_WORDS: dict[str, str] = {
    "cellbody": "Cell_Body",
    "cell_body": "Cell_Body",
    "cell body": "Cell_Body",
    "golgi_apparatus": "Golgi_Apparatus",
    "golgi apparatus": "Golgi_Apparatus",
    "basal_body": "Basal_Body",
    "basal body": "Basal_Body",
}

CELL_ID_PATTERN = re.compile(r"\b(?:p\d+_)?(c\d+)\b", re.IGNORECASE)
TRAILING_CELL_SUFFIX = re.compile(
    r"(?:__|_|-|\s)+(?:p\d+_)?c\d+$", re.IGNORECASE
)
LEADING_CELL_PREFIX = re.compile(
    r"^(?:p\d+_)?c\d+(?:__|_|-|\s)+", re.IGNORECASE
)
GENERIC_OBJ_NAME = re.compile(r"^object_\d+$", re.IGNORECASE)


def _find_layer_index(
    model: rhino3dm.File3dm,
    target_name: str,
    parent_id,
    target_full_path: str,
) -> int | None:
    for i, lyr in enumerate(model.Layers):
        if str(lyr.FullPath) == target_full_path:
            return i
        if str(lyr.Name) == target_name and lyr.ParentLayerId == parent_id:
            return i
    return None


def extract_cell_id(text: str) -> str | None:
    """Extracts standardized cell designation like 'C01' from a layer path or label."""
    match = CELL_ID_PATTERN.search(text)
    if not match:
        return None
    raw = match.group(1).upper()  # e.g., 'C1' or 'C01'
    num_match = re.match(r"^C0*(\d+)$", raw)
    if num_match:
        return f"C{int(num_match.group(1)):02d}"
    return raw


def to_title_underscore(raw: str) -> str:
    """Converts a label to Title_Case with underscores and strips cell IDs."""
    cleaned = raw.strip()
    cleaned = TRAILING_CELL_SUFFIX.sub("", cleaned)
    cleaned = LEADING_CELL_PREFIX.sub("", cleaned)
    cleaned = cleaned.strip(" _-")

    lower_key = re.sub(r"[\s\-]+", "_", cleaned.lower())
    if lower_key in SPECIAL_WORDS:
        return SPECIAL_WORDS[lower_key]

    # Separate letters and digits cleanly (e.g., 'Dendrite01' -> 'Dendrite_01' or keep 'Input01')
    # Here we replace spaces/hyphens/double-underscores with single underscores and title-case words
    tokens = [t for t in re.split(r"[_\s\-]+", cleaned) if t]
    formatted_tokens: list[str] = []
    for tok in tokens:
        if tok.isdigit():
            formatted_tokens.append(tok)
        else:
            # Preserve trailing digits on a token like 'Input01' -> 'Input01'
            m = re.match(r"^([A-Za-z]+)(\d+)$", tok)
            if m:
                word, digits = m.group(1), m.group(2)
                formatted_tokens.append(f"{word.capitalize()}{digits}")
            else:
                formatted_tokens.append(tok.capitalize())

    return "_".join(formatted_tokens) if formatted_tokens else "Unnamed"


def get_or_create_layer_hierarchy(
    model: rhino3dm.File3dm,
    full_path: str,
    path_to_index: dict[str, int],
) -> int:
    """Ensures all ancestor layers in `full_path` exist and returns the leaf LayerIndex."""
    if full_path in path_to_index:
        return path_to_index[full_path]

    parts = full_path.split("::")
    parent_id = None
    current_path = ""

    for part in parts:
        current_path = f"{current_path}::{part}" if current_path else part
        if current_path in path_to_index:
            existing_idx = path_to_index[current_path]
            parent_id = model.Layers[existing_idx].Id
            continue

        existing_idx = _find_layer_index(model, part, parent_id, current_path)
        if existing_idx is not None:
            path_to_index[current_path] = existing_idx
            parent_id = model.Layers[existing_idx].Id
            continue

        layer = rhino3dm.Layer()
        layer.Name = part
        layer.Id = uuid.uuid4()
        if parent_id is not None:
            layer.ParentLayerId = parent_id

        model.Layers.Add(layer)

        found_idx = None
        for i, lyr in enumerate(model.Layers):
            if lyr.Id == layer.Id:
                found_idx = i
                break

        if found_idx is None:
            raise RuntimeError(
                f"Added layer '{current_path}' but could not locate it in model.Layers."
            )

        path_to_index[current_path] = found_idx
        parent_id = model.Layers[found_idx].Id

    return path_to_index[full_path]


def standardize_model(model: rhino3dm.File3dm) -> dict[str, int]:
    """Standardizes cell layers under `Cells::<CellID>` and object names in place."""
    stats = {
        "cell_objects_updated": 0,
        "layers_created": 0,
        "non_cell_objects_untouched": 0,
    }

    orig_layers: dict[int, str] = {
        int(layer.Index): str(layer.FullPath) for layer in model.Layers
    }
    path_to_index: dict[str, int] = {
        str(layer.FullPath): int(layer.Index) for layer in model.Layers
    }
    initial_layer_count = len(model.Layers)

    # Ensure root 'Cells' layer exists
    get_or_create_layer_hierarchy(model, "Cells", path_to_index)

    for obj in model.Objects:
        attrs = obj.Attributes
        orig_layer_idx = int(attrs.LayerIndex)
        orig_layer_path = orig_layers.get(orig_layer_idx, "")
        orig_obj_name = str(attrs.Name or "").strip()

        cell_id = extract_cell_id(orig_layer_path) or extract_cell_id(orig_obj_name)
        if cell_id is None:
            stats["non_cell_objects_untouched"] += 1
            continue

        # Determine sublayer path relative to the cell
        # Example: 'Cells::p4_c08::Processes::Axon' -> ['Processes', 'Axon']
        # Example: 'C02::Cell_Body_C02' -> ['Cell_Body_C02']
        layer_segments = orig_layer_path.split("::")
        cell_seg_idx = None
        for i, seg in enumerate(layer_segments):
            if extract_cell_id(seg) == cell_id:
                cell_seg_idx = i
                break

        if cell_seg_idx is not None and cell_seg_idx + 1 < len(layer_segments):
            raw_sub_segments = layer_segments[cell_seg_idx + 1:]
        else:
            raw_sub_segments = []

        norm_sub_segments = [to_title_underscore(s) for s in raw_sub_segments if s]
        target_layer_path = f"Cells::{cell_id}"
        if norm_sub_segments:
            target_layer_path += "::" + "::".join(norm_sub_segments)

        new_layer_idx = get_or_create_layer_hierarchy(
            model, target_layer_path, path_to_index
        )
        attrs.LayerIndex = new_layer_idx

        # Determine clean object name without cell ID suffix/prefix
        if not orig_obj_name or GENERIC_OBJ_NAME.match(orig_obj_name):
            if norm_sub_segments:
                # Use leaf sublayer name (e.g., 'Cell_Body', 'Nucleus', 'Axon')
                clean_obj_name = norm_sub_segments[-1]
            else:
                clean_obj_name = cell_id
        else:
            clean_obj_name = to_title_underscore(orig_obj_name)

        attrs.Name = clean_obj_name
        stats["cell_objects_updated"] += 1

    stats["layers_created"] = max(0, len(model.Layers) - initial_layer_count)
    return stats


def process_file(src_path: Path, out_dir: Path) -> None:
    model = rhino3dm.File3dm.Read(str(src_path))
    if model is None:
        raise RuntimeError(f"Failed to read .3dm file: {src_path}")

    stats = standardize_model(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / src_path.name
    model.Write(str(out_path), version=7)
    print(
        f"{src_path.name} -> {out_path} | "
        f"updated {stats['cell_objects_updated']} cell objects, "
        f"created {stats['layers_created']} layers, "
        f"left {stats['non_cell_objects_untouched']} non-cell objects as-is."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standardize cell layer hierarchy and object names in .3dm files."
    )
    parser.add_argument(
        "-f",
        "--filename",
        required=True,
        help="Path to a .3dm file or a directory of .3dm files.",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for standardized .3dm files (default: <input_dir>/standardized_3dm).",
    )
    args = parser.parse_args()

    input_path = Path(args.filename)
    if not input_path.exists():
        raise FileNotFoundError(f"Path not found: {input_path}")

    base_dir = input_path if input_path.is_dir() else input_path.parent
    out_dir = (
        args.out_dir
        if args.out_dir is not None
        else (base_dir / "standardized_3dm")
    )

    files = (
        [input_path]
        if input_path.is_file()
        else sorted(
            p
            for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() == ".3dm"
        )
    )

    for f in files:
        process_file(f, out_dir)


if __name__ == "__main__":
    main()

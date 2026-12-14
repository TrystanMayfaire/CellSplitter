import argparse
import json
from pathlib import Path
import rhino3dm


def inspect_file(file_path: Path) -> dict:
  model = rhino3dm.File3dm.Read(str(file_path))
  if model is None:
    return {
        "file": file_path.name,
        "error": "Could not read .3dm file",
        "layers": [],
        "objects": [],
    }

  layer_map: dict[int, str] = {}
  layer_entries: list[dict] = []
  for layer in model.Layers:
    idx = int(layer.Index)
    full_path = str(layer.FullPath)
    name = str(layer.Name)
    layer_map[idx] = full_path
    layer_entries.append({
        "index": idx,
        "name": name,
        "full_path": full_path,
    })

  object_entries: list[dict] = []
  for obj in model.Objects:
    attrs = obj.Attributes
    geom = obj.Geometry
    layer_idx = int(attrs.LayerIndex)
    object_entries.append({
        "name": str(attrs.Name or ""),
        "layer_index": layer_idx,
        "layer_full_path": layer_map.get(layer_idx, "<unknown>"),
        "geometry_type": type(geom).__name__ if geom is not None else "None",
    })

  return {
      "file": file_path.name,
      "error": None,
      "layers": layer_entries,
      "objects": object_entries,
  }


def write_text_report(results: list[dict], out_path: Path) -> None:
  out_path.parent.mkdir(parents=True, exist_ok=True)
  lines: list[str] = []

  all_unique_layers: set[str] = set()
  all_unique_obj_names: set[str] = set()

  for item in results:
    lines.append("=" * 80)
    lines.append(f"FILE: {item['file']}")
    if item["error"]:
      lines.append(f"ERROR: {item['error']}")
      lines.append("")
      continue

    layers = item["layers"]
    objects = item["objects"]

    unique_file_layers = sorted({entry["full_path"] for entry in layers})
    unique_obj_layer_paths = sorted(
        {entry["layer_full_path"] for entry in objects}
    )
    unique_obj_names = sorted({entry["name"] for entry in objects if entry["name"]})
    unnamed_count = sum(1 for entry in objects if not entry["name"])

    all_unique_layers.update(unique_file_layers)
    all_unique_layers.update(unique_obj_layer_paths)
    all_unique_obj_names.update(unique_obj_names)

    lines.append(
        f"Summary: {len(layers)} layer table entries | {len(objects)} objects"
        f" ({len(unique_obj_names)} distinct named, {unnamed_count} unnamed)"
    )
    lines.append("-" * 80)

    lines.append("LAYERS (FullPath):")
    for lp in unique_file_layers:
      lines.append(f"  - {lp}")

    lines.append("")
    lines.append("DISTINCT OBJECT NAMES:")
    for oname in unique_obj_names:
      lines.append(f"  - {oname}")

    lines.append("")
    lines.append("OBJECTS (Layer FullPath -> Object Name [GeometryType]):")
    for entry in objects:
      display_name = entry["name"] if entry["name"] else "<unnamed>"
      lines.append(
          f"  - {entry['layer_full_path']} -> {display_name}"
          f" [{entry['geometry_type']}]"
      )
    lines.append("")

  lines.append("=" * 80)
  lines.append("GLOBAL ACROSS ALL FILES")
  lines.append("-" * 80)
  lines.append("ALL DISTINCT LAYER FULL PATHS:")
  for lp in sorted(all_unique_layers):
    lines.append(f"  - {lp}")

  lines.append("")
  lines.append("ALL DISTINCT NAMED OBJECTS:")
  for oname in sorted(all_unique_obj_names):
    lines.append(f"  - {oname}")
  lines.append("")

  out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Extract layer paths and object names from .3dm files into a report."
  )
  parser.add_argument(
      "-f",
      "--filename",
      required=True,
      help="Path to a .3dm file or a folder containing .3dm files.",
  )
  parser.add_argument(
      "-o",
      "--out-file",
      type=Path,
      default=None,
      help="Output text file path (default: <input_dir>/3dm_labels_inventory.txt).",
  )
  parser.add_argument(
      "--json-out",
      type=Path,
      default=None,
      help="Optional path to also write raw structured JSON data.",
  )
  args = parser.parse_args()

  input_path = Path(args.filename)
  if not input_path.exists():
    raise FileNotFoundError(f"Input path does not exist: '{input_path}'")

  base_dir = input_path if input_path.is_dir() else input_path.parent
  out_file = (
      args.out_file
      if args.out_file is not None
      else (base_dir / "3dm_labels_inventory.txt")
  )

  if input_path.is_file():
    files_3dm = [input_path]
  else:
    files_3dm = sorted(
        p
        for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() == ".3dm"
    )

  results = [inspect_file(f) for f in files_3dm]
  write_text_report(results, out_file)

  if args.json_out is not None:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

  print(f"Inspected {len(files_3dm)} file(s). Report written to: {out_file}")


if __name__ == "__main__":
  main()
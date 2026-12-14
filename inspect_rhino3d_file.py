import rhino3dm
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--filename", required=True, help="Path to .3dm file")

    args = parser.parse_args()
    filename = args.filename
    try:
        model = rhino3dm.File3dm.Read(filename)
    except Exception as e:
        print(f"Error reading {filename}: {e}")
        return

    layers = {str(l.Index): l.FullPath for l in model.Layers}
    print(f"File {filename} has {len(model.Objects)} objects")
    print(f"Layers: {layers}")

    for i, obj in enumerate(model.Objects):
      print(
          i,
          type(obj.Geometry).__name__,
          "layer=",
          layers.get(str(obj.Attributes.LayerIndex)),
          "name=",
          obj.Attributes.Name,
      )

if __name__ == "__main__":
    main()
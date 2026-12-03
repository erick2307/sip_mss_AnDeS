# Mesh Converter

Convert GeoJSON polygons to JIS 4th-level mesh code-based GeoJSON. This tool takes a GeoJSON polygon and generates a new GeoJSON file containing all mesh tiles that intersect the polygon, with mesh IDs embedded in the properties.

## Installation

### Option 1: Install from source (recommended for development)

```bash
cd mesh-converter-tool
pip install -e .
```

The `-e` flag installs in editable mode, so changes to the code are immediately reflected.

### Option 2: Install normally

```bash
cd mesh-converter-tool
pip install .
```

### Option 3: Use without installation

```bash
python mesh_converter.py <input.geojson> -o <output.geojson>
```

## Usage

### Command Line

```bash
# Basic usage - convert polygon to mesh tiles
convert2mesh input.geojson -o output.geojson

# Exclude original polygon from output
convert2mesh input.geojson -o output.geojson --no-original

# Add margin to search area (in degrees)
convert2mesh input.geojson -o output.geojson --margin 0.01

# Output to default location: input_meshed.geojson
convert2mesh input.geojson
```

### Python Script

```python
from mesh_converter import convert_geojson_to_mesh

# Convert polygon to mesh
result = convert_geojson_to_mesh(
    "polygon.geojson",
    output_file="mesh_output.geojson",
    margin=0.0,
    include_original=True,
)

# Or use a dict directly
geojson_dict = {
    "type": "Feature",
    "geometry": {
        "type": "Polygon",
        "coordinates": [[...]]
    },
    "properties": {}
}

result = convert_geojson_to_mesh(geojson_dict, output_file="output.geojson")
```

## Features

- ✅ Converts GeoJSON Polygon or MultiPolygon to JIS mesh codes
- ✅ Finds all intersecting mesh tiles
- ✅ Outputs GeoJSON with mesh_id in properties
- ✅ Optionally includes original polygon in output
- ✅ Configurable search margin
- ✅ Handles multiple features in FeatureCollection
- ✅ Full error handling and validation

## Input/Output Examples

### Input (polygon.geojson)
```json
{
  "type": "Feature",
  "geometry": {
    "type": "Polygon",
    "coordinates": [[[137.5, 34.5], [137.6, 34.5], [137.6, 34.6], [137.5, 34.6], [137.5, 34.5]]]
  },
  "properties": {"name": "My Region"}
}
```

### Output (polygon_meshed.geojson)
```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "properties": {
        "name": "My Region",
        "feature_type": "original",
        "mesh_count": 42
      },
      "geometry": {
        "type": "Polygon",
        "coordinates": [...]
      }
    },
    {
      "type": "Feature",
      "properties": {
        "name": "My Region",
        "feature_type": "mesh",
        "mesh_id": 523503193
      },
      "geometry": {
        "type": "Polygon",
        "coordinates": [...]
      }
    },
    ...
  ]
}
```

## Mesh Code Format

JIS 4th-level mesh codes are 9-digit integers with the following structure:

```
LLOOLOLOQ
├─LL: Latitude level 1 (lat × 1.5)          2/3° steps
├─OO: Longitude level 1 (lon − 100)         1° steps
├─L: Latitude level 2 (0-7)                 1/12° steps
├─O: Longitude level 2 (0-7)                1/8° steps
├─L: Latitude level 3 (0-9)                 1/120° steps
├─O: Longitude level 3 (0-9)                1/80° steps
└─Q: Quadrant (1=SW, 2=SE, 3=NW, 4=NE)      1/240° × 1/160° cell
```

Each mesh tile covers approximately 15"×22.5" (latitude × longitude).

## Requirements

- Python 3.9+
- shapely 2.0+ (for geometric operations)

## License

MIT

## References

- [JIS X 0410 - Grid system for geographical information](https://www.jisc.go.jp/)
- Original functions from: https://github.com/erick2307/sip_mss_AnDeS

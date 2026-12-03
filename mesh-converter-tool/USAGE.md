# Mesh Converter - Complete Documentation

A standalone command-line tool and Python library for converting GeoJSON polygons to JIS 4th-level mesh code-based GeoJSON.

## 📋 Table of Contents

1. [Overview](#overview)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [Command Line Usage](#command-line-usage)
5. [Python API](#python-api)
6. [Output Format](#output-format)
7. [Advanced Usage](#advanced-usage)
8. [File Structure](#file-structure)

---

## Overview

This tool takes a GeoJSON polygon (or FeatureCollection) and generates a new GeoJSON file containing:
- The original polygon (optionally)
- All JIS 4th-level mesh tiles that intersect the polygon
- Mesh ID codes embedded in feature properties

**Use cases:**
- Mapping regions to standardized mesh grids
- Spatial analysis with mesh-based datasets
- Integration with mesh code databases
- Regional population/data aggregation

---

## Installation

### Option 1: Install Globally (Recommended)

```bash
cd /Users/erick/Documents/GitHub/sip_mss_AnDeS/mesh-converter-tool
pip install -e .
```

After installation, use from anywhere:
```bash
convert2mesh your_file.geojson -o output.geojson
```

### Option 2: Use Direct Script

```bash
cd /Users/erick/Documents/GitHub/sip_mss_AnDeS/mesh-converter-tool
python mesh_converter.py your_file.geojson -o output.geojson
```

Or execute the wrapper script:
```bash
cd /Users/erick/Documents/GitHub/sip_mss_AnDeS/mesh-converter-tool
./convert2mesh your_file.geojson -o output.geojson
```

### Option 3: Import as Python Module

```python
from mesh_converter import convert_geojson_to_mesh

result = convert_geojson_to_mesh("polygon.geojson", "output.geojson")
```

---

## Quick Start

**Basic command:**
```bash
convert2mesh input.geojson -o output.geojson
```

**Without original polygon:**
```bash
convert2mesh input.geojson -o output.geojson --no-original
```

**With search margin:**
```bash
convert2mesh input.geojson -o output.geojson --margin 0.01
```

---

## Command Line Usage

### Syntax
```bash
convert2mesh INPUT [OPTIONS]
```

### Arguments

| Argument | Description |
|----------|-------------|
| `INPUT` | Path to input GeoJSON file (required) |

### Options

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--output` | `-o` | PATH | `{input}_meshed.geojson` | Output file path |
| `--margin` | - | FLOAT | 0.0 | Margin in degrees to expand search area |
| `--no-original` | - | FLAG | false | Exclude original polygon from output |
| `--help` | `-h` | - | - | Show help message |

### Examples

```bash
# Basic conversion
convert2mesh tokyo.geojson -o tokyo_meshed.geojson

# Mesh tiles only
convert2mesh regions.geojson --no-original

# Auto-generate output name
convert2mesh my_polygon.geojson

# Large search area
convert2mesh boundary.geojson --margin 0.02
```

---

## Python API

### Main Function: `convert_geojson_to_mesh()`

```python
from mesh_converter import convert_geojson_to_mesh

result = convert_geojson_to_mesh(
    input_geojson,
    output_file=None,
    margin=0.0,
    include_original=True,
)
```

#### Parameters

- **input_geojson** (`str | Path | dict`)
  - File path to GeoJSON
  - JSON string
  - Python dictionary with GeoJSON structure
  
- **output_file** (`str | Path | None`)
  - Output file path (creates parent directories if needed)
  - If None, only returns the dict without saving
  
- **margin** (`float`, default: 0.0)
  - Expansion margin in degrees
  - Useful for polygons at mesh boundaries
  
- **include_original** (`bool`, default: True)
  - Include original polygon in output
  - Set to False to output only mesh tiles

#### Returns

- **dict**: GeoJSON FeatureCollection

#### Example

```python
from mesh_converter import convert_geojson_to_mesh

# From file
result = convert_geojson_to_mesh(
    "my_region.geojson",
    output_file="mesh_output.geojson",
    include_original=True,
)

# From dict
geojson = {
    "type": "Feature",
    "geometry": {
        "type": "Polygon",
        "coordinates": [[[135.0, 35.0], [135.1, 35.0], ...]]
    },
    "properties": {"name": "Test"}
}

result = convert_geojson_to_mesh(geojson, output_file="output.geojson")

print(f"Generated {len(result['features'])} features")
```

### Helper Function: `jis_mesh4_polygon()`

Convert a mesh ID to GeoJSON polygon:

```python
from mesh_converter import jis_mesh4_polygon

polygon = jis_mesh4_polygon(523546001)
# Returns:
# {
#   "type": "Polygon",
#   "coordinates": [[[lon, lat], ...]]
# }
```

### Helper Function: `polygon_to_mesh_codes()`

Find mesh codes that intersect a polygon:

```python
from mesh_converter import polygon_to_mesh_codes

polygon_geom = {
    "type": "Polygon",
    "coordinates": [[[135.75, 35.00], [135.85, 35.00], ...]]
}

mesh_codes = polygon_to_mesh_codes(polygon_geom, margin=0.0)
print(mesh_codes)  # [523546001, 523546002, ...]
```

---

## Output Format

### File Structure

The output is a GeoJSON FeatureCollection:

```json
{
  "type": "FeatureCollection",
  "features": [
    // ... features (see below)
  ]
}
```

### Original Polygon Feature

Included by default (remove with `--no-original`):

```json
{
  "type": "Feature",
  "properties": {
    "name": "My Region",
    "feature_type": "original",
    "mesh_count": 32
  },
  "geometry": {
    "type": "Polygon",
    "coordinates": [...]
  }
}
```

### Mesh Tile Features

One feature per intersecting mesh:

```json
{
  "type": "Feature",
  "properties": {
    "name": "My Region",
    "feature_type": "mesh",
    "mesh_id": 523546001
  },
  "geometry": {
    "type": "Polygon",
    "coordinates": [
      [
        [135.75, 35.00],
        [135.775, 35.00],
        [135.775, 35.00417],
        [135.75, 35.00417],
        [135.75, 35.00]
      ]
    ]
  }
}
```

### Properties Field

Each feature inherits properties from the input polygon and adds:

| Property | Description |
|----------|-------------|
| `feature_type` | "original" or "mesh" |
| `mesh_id` | (mesh only) The 9-digit JIS mesh code |
| `mesh_count` | (original only) Number of intersecting mesh tiles |

---

## Advanced Usage

### Processing Multiple Files

```python
from pathlib import Path
from mesh_converter import convert_geojson_to_mesh

# Batch process all GeoJSON files in a directory
input_dir = Path("./regions/")
output_dir = Path("./meshed_regions/")

for geojson_file in input_dir.glob("*.geojson"):
    output_file = output_dir / f"{geojson_file.stem}_meshed.geojson"
    convert_geojson_to_mesh(geojson_file, output_file=output_file)
    print(f"✓ Processed {geojson_file.name}")
```

### Filtering Output

Extract only mesh tiles using command line tools:

```bash
# Extract only mesh features using jq
jq '.features[] | select(.properties.feature_type == "mesh")' output.geojson

# Count mesh tiles
jq '[.features[] | select(.properties.feature_type == "mesh")] | length' output.geojson
```

Or in Python:

```python
import json

with open("output.geojson") as f:
    data = json.load(f)

# Get only mesh features
mesh_features = [
    f for f in data["features"] 
    if f["properties"].get("feature_type") == "mesh"
]

# Extract mesh IDs
mesh_ids = [f["properties"]["mesh_id"] for f in mesh_features]
print(f"Mesh codes: {mesh_ids}")
```

### Error Handling

```python
from mesh_converter import convert_geojson_to_mesh, MeshCodeError

try:
    result = convert_geojson_to_mesh("invalid.geojson")
except MeshCodeError as e:
    print(f"Mesh error: {e}")
except FileNotFoundError:
    print("Input file not found")
except Exception as e:
    print(f"Unexpected error: {e}")
```

### Custom Margin for Boundary Polygons

For polygons near mesh boundaries, use a margin to ensure coverage:

```bash
# Expand search by 0.01 degrees (~1 km)
convert2mesh boundary_polygon.geojson --margin 0.01 -o output.geojson
```

---

## Mesh Code Format

JIS 4th-level mesh codes are 9-digit integers:

```
LLLLOOOOQ
│  │  │  │
│  │  │  └─ Quadrant (1-4)
│  │  └───── Longitude level 2-3
│  └──────── Latitude level 2-3
└─────────── Latitude & Longitude level 1
```

**Example: 523546001**
- `52`: Latitude level 1 (34.666...°N)
- `35`: Longitude level 1 (135°E)
- `4,6`: Level 2 subdivisions
- `0,0`: Level 3 subdivisions
- `1`: Quadrant (SW)

**Coverage:** Each mesh tile covers approximately 15 arcseconds × 22.5 arcseconds (~0.5 km × 0.5 km)

---

## File Structure

```
mesh-converter-tool/
├── mesh_converter.py          # Main module (10 KB)
├── setup.py                   # Package configuration
├── requirements.txt           # Dependencies
├── install.sh                 # Installation script
├── convert2mesh              # Standalone executable
├── README.md                 # Full documentation
├── QUICKSTART.md             # Quick start guide
├── USAGE.md                  # This file
├── test_input.geojson        # Example input
├── test_output.geojson       # Example output
└── mesh_converter.egg-info/  # Package metadata
```

---

## Troubleshooting

### "Command not found"

```bash
# Check if installed
which convert2mesh

# Reinstall if needed
pip install -e /Users/erick/Documents/GitHub/sip_mss_AnDeS/mesh-converter-tool
```

### Invalid GeoJSON

Ensure your input is valid:
- Coordinates are in [longitude, latitude] order
- Polygon coordinates form a closed ring
- No self-intersecting edges

```bash
# Validate using jq
jq . your_file.geojson > /dev/null && echo "Valid JSON"
```

### Missing dependencies

```bash
pip install shapely numpy
```

### Large output file

Use `--no-original` to reduce file size:

```bash
convert2mesh large_region.geojson --no-original -o output.geojson
```

---

## Performance Notes

- **Small polygons** (<1 km²): < 1 second
- **Medium polygons** (1-100 km²): 1-10 seconds
- **Large polygons** (>100 km²): 10-60 seconds

For very large areas, consider:
1. Using `--no-original` flag
2. Processing the output with GIS software
3. Breaking the polygon into smaller regions

---

## References

- [JIS X 0410](https://www.jisc.go.jp/) - Grid system for geographical information
- [Shapely Documentation](https://shapely.readthedocs.io/)
- [GeoJSON Specification](https://tools.ietf.org/html/rfc7946)

---

## Support

For issues or questions:
1. Check [QUICKSTART.md](QUICKSTART.md) for common tasks
2. Test with `test_input.geojson`
3. See [README.md](README.md) for more details

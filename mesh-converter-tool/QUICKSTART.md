# Quick Start Guide - Mesh Converter

## Installation (One-time setup)

```bash
cd /Users/erick/Documents/GitHub/sip_mss_AnDeS/mesh-converter-tool
pip install -e .
```

After this, you can use `convert2mesh` from anywhere in your terminal.

## Basic Usage

```bash
# Convert a GeoJSON polygon to mesh-based GeoJSON
convert2mesh your_polygon.geojson -o output.geojson
```

## Examples

### Example 1: Default behavior (keeps original polygon)
```bash
convert2mesh regions.geojson -o regions_meshed.geojson
```

Output: `regions_meshed.geojson` with:
- Original polygon feature
- 32 mesh tile features (from example)
- Each mesh tile has `mesh_id` in properties

### Example 2: Mesh tiles only (exclude original)
```bash
convert2mesh regions.geojson -o mesh_only.geojson --no-original
```

Output: Only mesh tile features, no original polygon

### Example 3: Expand search area
```bash
convert2mesh regions.geojson -o output.geojson --margin 0.01
```

The `--margin` parameter expands the search area by the specified degrees (useful if polygon is at boundaries)

### Example 4: Auto-generate output filename
```bash
convert2mesh regions.geojson
```

Output: `regions_meshed.geojson` (automatically created)

## Understanding the Output

Each feature in the output has:

**Original polygon feature:**
```json
{
  "type": "Feature",
  "properties": {
    "name": "My Region",
    "feature_type": "original",
    "mesh_count": 32
  },
  "geometry": { ... }
}
```

**Mesh tile features:**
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
    "coordinates": [...]  // 15"×22.5" mesh tile coordinates
  }
}
```

## Tips

1. **Filter by mesh_id:** Use GIS software to filter features where `feature_type == "mesh"` to work only with mesh tiles

2. **Join with data:** Each mesh_id can be linked to your mesh code database for analysis

3. **Large polygons:** For very large areas, the output file can be large. Use `--no-original` to reduce file size

4. **Visualize:** Open the GeoJSON in [geojson.io](https://geojson.io) to visualize the mesh tiles

## Troubleshooting

### "convert2mesh: command not found"
Make sure you've installed the package:
```bash
pip install -e /Users/erick/Documents/GitHub/sip_mss_AnDeS/mesh-converter-tool
```

### Invalid polygon error
Your GeoJSON polygon must be valid. Check:
- Coordinates are in [longitude, latitude] order
- Polygon is closed (first and last coordinates are the same)
- No self-intersecting edges

### Try this test command:
```bash
cd /Users/erick/Documents/GitHub/sip_mss_AnDeS/mesh-converter-tool
convert2mesh test_input.geojson -o test_output.geojson
```

Should output:
```
✓ Saved: test_output.geojson
  Features: 33 total
  Mesh tiles: 32

✓ Conversion complete!
```

## More Information

For detailed documentation, see [README.md](README.md)

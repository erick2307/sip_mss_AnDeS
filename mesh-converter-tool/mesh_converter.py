"""
JIS 4th-level mesh code converter for GeoJSON polygons.
Converts between GeoJSON polygons and mesh-based GeoJSON representations.

Mesh Level Structure:
- Level 1: Each cell is 2/3° (lat) × 1° (lon), covering all of Japan (100×60)
- Level 2: Each Level-1 divided into 8×8 grid = 64 cells per Level-1
- Level 3: Each Level-2 divided into 10×10 grid = 100 cells per Level-2  
- Level 4: Each Level-3 divided into 2×2 quadrants = 4 cells per Level-3
           Quadrant numbering: 1=SW, 2=SE, 3=NW, 4=NE
           
Mesh Code Format (9 digits):
  LLLLLLLLQ where:
    LL = lat_1 (00-59, range 0-45°N approximately)
    LL = lon_1 (00-99, range 100-145°E approximately)
    L = lat_2 (0-7)
    L = lon_2 (0-7)
    L = lat_3 (0-9)
    L = lon_3 (0-9)
    Q = quadrant (1-4)
"""

import json
import math
import sys
from pathlib import Path
from typing import Union, Optional
from shapely.geometry import shape, box
from shapely.prepared import prep
from shapely.validation import make_valid


class MeshCodeError(Exception):
    """Raised for invalid mesh code operations."""
    pass


def jis_mesh4_polygon(mesh_id: Union[int, str]) -> dict:
    """
    Convert a 9-digit 4th-level JIS mesh ID to a GeoJSON polygon.
    
    Mesh levels:
    - Level 1: 2/3° × 1° cells
    - Level 2: 1/12° × 1/8° cells (8 × 8 = 64 per Level-1)
    - Level 3: 1/120° × 1/80° cells (10 × 10 = 100 per Level-2)
    - Level 4: 1/240° × 1/160° cells (2 × 2 quadrants = 4 per Level-3)
    
    Args:
        mesh_id: 9-digit JIS mesh code (e.g., 533946114)
        
    Returns:
        dict: GeoJSON Polygon geometry
        
    Raises:
        MeshCodeError: If mesh_id is invalid
    """
    code = f"{int(mesh_id):09d}"
    if len(code) != 9 or code[-1] not in "1234" or code[4] > "7" or code[5] > "7":
        raise MeshCodeError(f"Invalid fourth-level JIS mesh ID: {mesh_id}")

    # Parse mesh code into components
    lat_1 = int(code[0:2])
    lon_1 = int(code[2:4])
    lat_2 = int(code[4])
    lon_2 = int(code[5])
    lat_3 = int(code[6])
    lon_3 = int(code[7])
    quadrant = int(code[8])

    # Work in level-4 grid units (1/240° lat, 1/160° lon) to avoid float drift
    row = lat_1 * 160 + lat_2 * 20 + lat_3 * 2 + (1 if quadrant in (3, 4) else 0)
    col = lon_1 * 160 + lon_2 * 20 + lon_3 * 2 + (1 if quadrant in (2, 4) else 0)

    south = row / 240
    north = (row + 1) / 240
    west = 100 + col / 160
    east = 100 + (col + 1) / 160
    
    return {
        "type": "Polygon",
        "coordinates": [[
            [west, south], [east, south], [east, north],
            [west, north], [west, south],
        ]],
    }


def _mesh4_code(row: int, col: int) -> int:
    """Build a 4th-level mesh code from global level-4 row/column indices."""
    lat_1, r = divmod(row, 160)
    lat_2, r = divmod(r, 20)
    lat_3, q_lat = divmod(r, 2)
    lon_1, c = divmod(col, 160)
    lon_2, c = divmod(c, 20)
    lon_3, q_lon = divmod(c, 2)
    quadrant = 1 + 2 * q_lat + q_lon
    return int(f"{lat_1:02d}{lon_1:02d}{lat_2}{lon_2}{lat_3}{lon_3}{quadrant}")


def polygon_to_mesh_codes(polygon_geom: dict, margin: float = 0.0) -> list[int]:
    """
    Find all 4th-level JIS mesh codes that intersect a polygon.
    
    Args:
        polygon_geom: GeoJSON polygon geometry
        margin: Extra margin in degrees to expand search area (default: 0.0)
        
    Returns:
        list: Sorted list of intersecting mesh codes
        
    Raises:
        MeshCodeError: If polygon is invalid
    """
    try:
        poly = shape(polygon_geom)
    except Exception as e:
        raise MeshCodeError(f"Invalid polygon geometry: {e}")
    
    if not poly.is_valid:
        # Repair self-intersections etc. instead of dropping the polygon
        poly = make_valid(poly)
        if poly.is_empty:
            raise MeshCodeError("Polygon is not valid and could not be repaired")
    
    return _mesh_codes_via_algorithmic_generation(poly, margin)


def _mesh_codes_via_algorithmic_generation(poly, margin: float = 0.0) -> list[int]:
    """
    Find mesh codes by scanning the level-4 grid cells within the polygon bounds.
    
    Cells are indexed by global row (1/240° lat) and column (1/160° lon from 100°E),
    which map directly onto the JIS hierarchy (8×8 level-2, 10×10 level-3, 2×2 level-4).
    """
    # Get bounds with margin
    minx, miny, maxx, maxy = poly.bounds
    minx -= margin
    miny -= margin
    maxx += margin
    maxy += margin
    
    # JIS mesh covers Japan roughly 100-145°E, 20-46°N
    minx = max(minx, 100)
    maxx = min(maxx, 145)
    miny = max(miny, 20)
    maxy = min(maxy, 46)
    
    if minx >= maxx or miny >= maxy:
        return []
    
    search = poly.buffer(margin) if margin > 0 else poly
    prepared = prep(search)
    
    row_min = int(math.floor(miny * 240)) - 1
    row_max = int(math.floor(maxy * 240)) + 1
    col_min = int(math.floor((minx - 100) * 160)) - 1
    col_max = int(math.floor((maxx - 100) * 160)) + 1
    
    mesh_codes = []
    for row in range(row_min, row_max + 1):
        south = row / 240
        north = (row + 1) / 240
        # Skip whole rows that miss the polygon
        if not prepared.intersects(box(minx, south, maxx, north)):
            continue
        for col in range(col_min, col_max + 1):
            west = 100 + col / 160
            east = 100 + (col + 1) / 160
            if prepared.intersects(box(west, south, east, north)):
                mesh_codes.append(_mesh4_code(row, col))
    
    return sorted(set(mesh_codes))


def convert_geojson_to_mesh(
    input_geojson: Union[str, Path, dict],
    output_file: Optional[Union[str, Path]] = None,
    margin: float = 0.0,
    include_original: bool = True,
) -> dict:
    """
    Convert GeoJSON polygon(s) to mesh-based GeoJSON.
    
    Args:
        input_geojson: Path to GeoJSON file, JSON string, or dict
        output_file: Path to save output GeoJSON (optional)
        margin: Extra margin in degrees to expand search area
        include_original: Include original polygon in output
        
    Returns:
        dict: GeoJSON FeatureCollection with mesh features
    """
    # Load input
    if isinstance(input_geojson, Path):
        with open(input_geojson, 'r', encoding='utf-8') as f:
            payload = json.load(f)
    elif isinstance(input_geojson, str):
        if Path(input_geojson).exists():
            with open(input_geojson, 'r', encoding='utf-8') as f:
                payload = json.load(f)
        else:
            payload = json.loads(input_geojson)
    else:
        payload = input_geojson
    
    # Extract features
    if payload.get("type") == "FeatureCollection":
        features = payload.get("features", [])
    elif payload.get("type") == "Feature":
        features = [payload]
    elif payload.get("type") == "Polygon":
        features = [{"type": "Feature", "geometry": payload, "properties": {}}]
    else:
        raise MeshCodeError("Input must be a GeoJSON Feature, FeatureCollection, or Polygon")
    
    if not features:
        raise MeshCodeError("No features found in input GeoJSON")
    
    output_features = []
    
    for feature_idx, feature in enumerate(features):
        if not isinstance(feature, dict):
            continue
            
        geometry = feature.get("geometry")
        properties = feature.get("properties", {})
        
        if not geometry:
            continue
        
        geom_type = geometry.get("type")
        
        # Handle Polygon or MultiPolygon
        if geom_type == "Polygon":
            polygons = [geometry]
        elif geom_type == "MultiPolygon":
            polygons = [{"type": "Polygon", "coordinates": coords} 
                       for coords in geometry.get("coordinates", [])]
        else:
            continue
        
        # Find mesh codes for all polygons in this feature
        all_mesh_codes = []
        for poly in polygons:
            try:
                mesh_codes = polygon_to_mesh_codes(poly, margin=margin)
                all_mesh_codes.extend(mesh_codes)
            except MeshCodeError as e:
                print(f"Warning: Skipping feature {feature_idx}: {e}", file=sys.stderr)
                continue
        
        # Remove duplicates
        all_mesh_codes = sorted(list(set(all_mesh_codes)))
        
        # Add original feature if requested
        if include_original:
            original_feature = {
                "type": "Feature",
                "properties": {
                    **properties,
                    "feature_type": "original",
                    "mesh_count": len(all_mesh_codes),
                },
                "geometry": geometry,
            }
            output_features.append(original_feature)
        
        # Add mesh features
        for mesh_id in all_mesh_codes:
            try:
                mesh_poly = jis_mesh4_polygon(mesh_id)
                mesh_feature = {
                    "type": "Feature",
                    "properties": {
                        **properties,
                        "mesh_id": int(mesh_id),
                        "feature_type": "mesh",
                    },
                    "geometry": mesh_poly,
                }
                output_features.append(mesh_feature)
            except MeshCodeError as e:
                print(f"Warning: Failed to create mesh feature for {mesh_id}: {e}", 
                      file=sys.stderr)
                continue
    
    # Create output FeatureCollection
    output_geojson = {
        "type": "FeatureCollection",
        "features": output_features,
    }
    
    # Save to file if requested
    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_geojson, f, ensure_ascii=False, indent=2)
        print(f"✓ Saved: {output_path}")
        print(f"  Features: {len(output_features)} total")
        mesh_count = sum(1 for f in output_features if f["properties"].get("feature_type") == "mesh")
        print(f"  Mesh tiles: {mesh_count}")
    
    return output_geojson


def main():
    """Main entry point for the CLI."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Convert GeoJSON polygon to mesh-based GeoJSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  convert2mesh input.geojson -o output.geojson
  convert2mesh input.geojson -o output.geojson --no-original
  convert2mesh input.geojson --margin 0.01
        """,
    )
    
    parser.add_argument(
        "input",
        help="Input GeoJSON file (polygon or feature collection)",
    )
    
    parser.add_argument(
        "-o", "--output",
        help="Output GeoJSON file (default: <input>_meshed.geojson)",
    )
    
    parser.add_argument(
        "--margin",
        type=float,
        default=0.0,
        help="Margin in degrees to expand search area (default: 0.0)",
    )
    
    parser.add_argument(
        "--no-original",
        action="store_true",
        help="Exclude original polygon from output",
    )
    
    args = parser.parse_args()

    # Determine output file
    output_file = args.output
    if not output_file:
        input_path = Path(args.input)
        output_file = input_path.parent / f"{input_path.stem}_meshed.geojson"
    
    try:
        convert_geojson_to_mesh(
            args.input,
            output_file=output_file,
            margin=args.margin,
            include_original=not args.no_original,
        )
        print(f"\n✓ Conversion complete!")
    except MeshCodeError as e:
        print(f"✗ Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"✗ Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

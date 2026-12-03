"""
Rebuild the two map-data caches from the US Census shapefiles.

Run this LOCALLY (it needs the 850 MB ZCTA shapefile and ~2 GB free RAM,
about 5 minutes), then deploy the files it writes to shape_files/:

    tl_2020_us_zcta510.geoctx.npz       ZIP adjacency + ZIP -> state   (~1 MB)
    tl_2020_us_zcta510.mapgeom.parquet  simplified ZIP polygons for maps (~28 MB)

Usage:
    python build_geo_cache.py --zcta path/to/tl_2020_us_zcta510.shp --state path/to/tl_2020_us_state.shp
"""
import argparse
import importlib.util
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zcta", required=True, help="ZCTA shapefile (.shp)")
    ap.add_argument("--state", required=True, help="State shapefile (.shp)")
    ap.add_argument("--app", default=os.path.join(HERE, "streamlit_app.py"))
    ap.add_argument("--out", default=os.path.join(HERE, "shape_files"))
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("territory_app", a.app)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)

    print("1/2 ZIP adjacency + state lookup ...")
    app.load_zip_geo_context(a.zcta, a.state, verbose=True)
    print("2/2 map geometry ...")
    app.load_zip_map_geometry(a.zcta, verbose=True)

    os.makedirs(a.out, exist_ok=True)
    stem_src = os.path.splitext(a.zcta)[0]
    stem_dst = os.path.join(a.out, "tl_2020_us_zcta510")     # the name the app looks for
    for ext in (".geoctx.npz", ".mapgeom.parquet", ".mapgeom.sig"):
        src = stem_src + ext
        if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(stem_dst + ext):
            shutil.copy2(src, stem_dst + ext)
        print(("ok   " if os.path.exists(stem_dst + ext) else "MISSING ") + stem_dst + ext)


if __name__ == "__main__":
    main()

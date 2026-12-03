# Territory Alignment Accelerator

A Streamlit app for US pharma territory alignment. You upload a ZIP-level file
and it builds balanced, contiguous territories. It also includes the Health
Check and the Workload Index calculator.

This repo has everything needed to run the app on any PC:
- the app (V0.16)
- the map data
- the built-in CARTO basemap key

## Run it on a new PC

You need **Python 3.12** and git.

**Windows (PowerShell)**
```
git clone https://github.com/amantripathi64/territory-alignment-accelerator.git
cd territory-alignment-accelerator
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

**macOS / Linux**
```
git clone https://github.com/amantripathi64/territory-alignment-accelerator.git
cd territory-alignment-accelerator
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app opens at http://localhost:8501. To try it without client data, upload
`sample_data/sample_alignment_synthetic.csv`.

To start it again later, open the folder, activate `.venv` and run
`streamlit run streamlit_app.py`.

## What's in the repo
```
streamlit_app.py            the app (territory_app8_V0.16AT_ST.py)
requirements.txt            pinned, tested versions (Python 3.12)
shape_files/
  tl_2020_us_zcta510.geoctx.npz       ZIP adjacency + ZIP -> state (~1 MB)
  tl_2020_us_zcta510.mapgeom.parquet  simplified ZIP polygons for the map (~28 MB)
  tl_2020_us_state.*                  Census 2020 state shapefile (~15 MB)
logo.png
sample_data/sample_alignment_synthetic.csv   synthetic test data (no client data)
.streamlit/config.toml       light theme, upload limit 200 MB
.streamlit/secrets.toml.example
Dockerfile                   for container hosts
build_geo_cache.py           rebuilds the two caches from the full shapefiles
```

### About the ZIP shapefile
The full Census ZIP (ZCTA) shapefile is 850 MB, which is over GitHub's 100 MB
file limit, so it is not in the repo. The app doesn't need it: it runs from the
two caches in `shape_files/`, which hold the ZIP adjacency, ZIP → state and the
map polygons.

You only need the full shapefile to rebuild the caches:
1. Download https://www2.census.gov/geo/tiger/TIGER2020/ZCTA5/tl_2020_us_zcta510.zip (537 MB).
2. Unzip it into `shape_files/`.
3. The app rebuilds the caches on first use (one-off, about 5 minutes). To
   rebuild them yourself, run:
   ```
   python build_geo_cache.py --zcta shape_files/tl_2020_us_zcta510.shp --state shape_files/tl_2020_us_state.shp
   ```

## Map key
The CARTO basemap key is built into `streamlit_app.py`, so maps work out of the
box. To use a different key, set a `CARTO_KEY` environment variable or put
`CARTO_KEY = "..."` in `.streamlit/secrets.toml` (see the `.example` file).
Either one overrides the built-in key.

## Deploy to the cloud (optional)
**Streamlit Community Cloud.** Create a New app from this repo with main file
`streamlit_app.py` and Python 3.12.

**Any container host** (Azure App Service / Container Apps, AWS App Runner / ECS,
GCP Cloud Run):
1. Run `docker build -t territory-app .`
2. Run the image with port 8501 exposed.
3. Give it at least 2 GB of RAM.

## Settings (environment variables, all optional)

| Variable | Default | Purpose |
|---|---|---|
| `CARTO_KEY` | built-in key | CARTO basemap key (or `.streamlit/secrets.toml`) |
| `TERRITORY_OUTPUT_DIR` | `./outputs` | where each run's CSV / map / GeoJSON folder is written |
| `TERRITORY_OUTPUT_TTL_HOURS` | `0` (keep) | delete run folders older than this (the Docker image sets 24) |
| `TERRITORY_GEO_DIR` | `./shape_files` | where the caches and shapefiles live |

If the app folder is read-only, outputs and any rebuilt caches go to the system
temp folder automatically.

## Data handling
- Uploads are read in memory for the session. Nothing is stored except the
  per-run output folder (CSV / map / GeoJSON) that users download.
- Users can upload CSV/TXT (any delimiter) or Excel with **any column names**.
  They pick the ZIP, territory, optional latitude/longitude and metric columns
  in the sidebar. Coordinates default to each ZIP's polygon centre.
- Don't commit client files. `.gitignore` blocks `.xlsx`, `.xls`, `data/` and
  `outputs/`.

## Notes
- Drive distance uses a straight-line × 1.3 estimate (no road-network download).
- PuLP's bundled CBC solver covers Windows, macOS and Linux x86_64. On ARM
  Linux hosts, install `coinor-cbc` with the system package manager.

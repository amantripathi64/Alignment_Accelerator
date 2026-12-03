# =========================================================
# TERRITORY ALIGNMENT ACCELERATOR — V0.12AT_ST
# PharmSight Research & Analytics
# =========================================================
# V0.12 (from V0.11AT_ST_4_For_Video_NEW_CARTO_API):
#  - New chained engine (ChainedOptimizationEngine): plan counts
#    per state/land mass -> seed (DBSCAN default; other algorithms
#    only change seeding) -> capacitated assignment + contiguous
#    graph fill -> iterative MILP boundary trading -> repair.
#    State toggle and every enabled constraint are honoured at
#    every stage; run_optimizer_pipeline() verifies them
#    (validate_alignment) and the UI shows Pipeline Checks.
#  - ZIP adjacency + ZIP->state cached once (<shapefile>.geoctx.npz)
#    instead of re-reading the 850 MB shapefile 5-6 times per run.
#  - Fixes: DBSCAN epsilon space, osmnx 2.x drive distance,
#    GeoJSON export, state count in preview.
#  - Legacy pipeline kept as _run_optimizer_pipeline_legacy
#    (algorithm="auto_fallback").
# =========================================================

import os
from datetime import datetime
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors, KDTree
from sklearn.preprocessing import StandardScaler
import geopandas as gpd
import multiprocessing as mp
from multiprocessing import Pool, cpu_count
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial, lru_cache
from collections import defaultdict
from math import radians, sin, cos, asin, sqrt
import matplotlib.cm as cm_mpl
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import warnings
import base64
warnings.filterwarnings("ignore")

# ---- Optional imports ----
try:
    import streamlit as st
    import streamlit.components.v1 as components
except ImportError:
    st = None

import folium

# ── V0.13 deployment settings (cloud-ready) ───────────────────────────────
# Paths resolve from this file's folder, so the app runs the same on Windows
# and on a Linux cloud host. Everything can be overridden with env vars.
APP_DIR = os.path.dirname(os.path.abspath(__file__))
GEO_DIR = os.environ.get("TERRITORY_GEO_DIR", os.path.join(APP_DIR, "shape_files"))
DEFAULT_ZCTA_SHP = os.path.join(GEO_DIR, "tl_2020_us_zcta510.shp")
DEFAULT_STATE_SHP = os.path.join(GEO_DIR, "tl_2020_us_state.shp")
OUTPUT_ROOT = os.environ.get("TERRITORY_OUTPUT_DIR", os.path.join(APP_DIR, "outputs"))


def _display_path(p):
    """Show bundled paths relative to the app folder (as the original UI did)."""
    try:
        r = os.path.relpath(p, APP_DIR)
        return p if r.startswith("..") else os.path.join(".", r)
    except ValueError:
        return p


def _resolve_path(p):
    """UI path -> real path: relative paths are taken from the app folder and
    either slash works, so '.\\shape_files\\x.shp' runs on Linux hosts too."""
    p = (p or "").strip().strip('"').replace("\\", os.sep).replace("/", os.sep)
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(APP_DIR, p))


REL_ZCTA_SHP = _display_path(DEFAULT_ZCTA_SHP)
REL_STATE_SHP = _display_path(DEFAULT_STATE_SHP)
OUTPUT_TTL_HOURS = float(os.environ.get("TERRITORY_OUTPUT_TTL_HOURS", "0") or 0)   # 0 = keep outputs


def _secret(name):
    try:
        import streamlit as _st
        return _st.secrets.get(name)
    except Exception:
        return None


# Set CARTO_KEY as an env var or in .streamlit/secrets.toml on the host.
CARTO_KEY = os.environ.get("CARTO_KEY") or _secret("CARTO_KEY") or "cb1_4mc1_1_2200e50f821002797c460eef"

CARTO_TILES = (
    "https://basemaps.cartocdn.com/rastertiles/light_all/{z}/{x}/{y}.png?key=" + CARTO_KEY
)


def _writable_dir(preferred, fallback_name):
    """`preferred` if we can write there, else a folder in the system temp dir
    (read-only cloud file systems)."""
    import tempfile
    for d in (preferred, os.path.join(tempfile.gettempdir(), fallback_name)):
        try:
            os.makedirs(d, exist_ok=True)
            probe = os.path.join(d, ".write_test")
            with open(probe, "w") as f:
                f.write("ok")
            os.remove(probe)
            return d
        except OSError:
            continue
    return tempfile.gettempdir()


def new_output_dir(prefix):
    """Unique per-run output folder (timestamp + short id, safe for many users).
    Old run folders are removed when TERRITORY_OUTPUT_TTL_HOURS is set."""
    import uuid, shutil, time as _t
    root = _writable_dir(OUTPUT_ROOT, "territory_outputs")
    if OUTPUT_TTL_HOURS > 0:
        cutoff = _t.time() - OUTPUT_TTL_HOURS * 3600
        for name in os.listdir(root):
            p = os.path.join(root, name)
            try:
                if os.path.isdir(p) and os.path.getmtime(p) < cutoff:
                    shutil.rmtree(p, ignore_errors=True)
            except OSError:
                pass
    d = os.path.join(root, f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}")
    os.makedirs(d, exist_ok=True)
    return d


try:
    import networkx as nx
except ImportError:
    nx = None

try:
    import pulp
    PULP_AVAILABLE = True
except ImportError:
    PULP_AVAILABLE = False

try:
    from scipy.spatial import Voronoi
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


# =========================================================
# 1. DATA PREPARATION  (UNCHANGED)
# =========================================================

def prepare_data(csv_file):
    """
    Loads, cleans, groups data, and filters out zero-call ZIPs
    with missing coordinates. The 'Terr' column is whitelisted
    in the aggregation so it is never stripped.
    """
    df_raw = pd.read_csv(csv_file, dtype={"ZCTA5CE10": str})

    rename_map = {
        "ZCTA5CE10":     "zip",
        "lat":           "latitude",
        "lng":           "longitude",
        "Calls_KL":      "Calls_KL",
        "Workload_Index":"Workload_Index",
        "Targets":       "Targets",
        "Top targets":   "Top_Targets",
        "Top_targets":   "Top_Targets",
        "PI_Calls":      "PI_Calls",
    }
    df_raw.rename(columns=rename_map, inplace=True)

    df_raw["zip"] = df_raw["zip"].astype(str).str.zfill(5)

    numeric_columns = ["latitude", "longitude", "Calls_KL",
                       "Workload_Index", "Targets", "Top_Targets", "PI_Calls"]
    for col in numeric_columns:
        if col in df_raw.columns:
            if df_raw[col].dtype == "object":
                df_raw[col] = pd.to_numeric(
                    df_raw[col].astype(str).str.replace(",", ""),
                    errors="coerce",
                )
            else:
                df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

    for col in ["Calls_KL", "Workload_Index", "Targets", "Top_Targets", "PI_Calls"]:
        if col in df_raw.columns:
            df_raw[col] = df_raw[col].fillna(0)

    if "Terr" not in df_raw.columns:
        df_raw["Terr"] = np.nan

    agg_dict: Dict[str, Any] = {
        "latitude":  ("latitude",  "mean"),
        "longitude": ("longitude", "mean"),
        "Terr":      ("Terr",      "first"),
    }
    for col in ["Calls_KL", "Workload_Index", "Targets", "Top_Targets", "PI_Calls"]:
        if col in df_raw.columns:
            agg_dict[col] = (col, "sum")

    df_grouped = df_raw.groupby("zip").agg(**agg_dict).reset_index()

    is_coord_missing = df_grouped[["latitude", "longitude"]].isna().any(axis=1)
    primary_col = "Calls_KL" if "Calls_KL" in df_grouped.columns else None
    if primary_col:
        is_zero_calls = df_grouped[primary_col] == 0
        if (is_coord_missing & is_zero_calls).any():
            df_grouped = df_grouped[~(is_coord_missing & is_zero_calls)].copy()

    return df_grouped


# =========================================================
# 1B. V0.13 FLEXIBLE INPUT — any file layout, user maps the columns
# =========================================================
# Users upload CSV/TXT (any delimiter/encoding) or Excel with their own column
# names. guess_column_mapping() proposes which column is the ZIP, territory,
# latitude, longitude and which are numeric metrics; the UI lets the user
# change every choice; apply_column_mapping() turns the raw table into the
# standard frame the engine uses: zip | latitude | longitude | [Terr] | metrics.

RESERVED_COLUMNS = {"zip", "latitude", "longitude", "Terr", "final_territory", "state",
                    "state_fips", "cluster", "Terr_label", "Max_Drive_KM"}


def read_uploaded_table(file, sheet_name=0) -> pd.DataFrame:
    """Read an uploaded file (Streamlit UploadedFile, path or file-like).
    CSV/TXT: delimiter sniffed, UTF-8 (with/without BOM) or Latin-1.
    Excel (.xlsx/.xls): first sheet by default. Everything is read as text so
    ZIP codes keep their leading zeros."""
    import io as _io
    name = str(getattr(file, "name", file)).lower()
    if hasattr(file, "seek"):
        file.seek(0)
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    if hasattr(file, "seek"):
        file.seek(0)
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        df = pd.read_excel(_io.BytesIO(raw), sheet_name=sheet_name, dtype=str)
    else:
        df = None
        for enc in ("utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(_io.BytesIO(raw), sep=None, engine="python", dtype=str, encoding=enc)
                break
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
        if df is None:
            raise ValueError("Could not read the file as CSV or Excel.")
    df.columns = [str(c).strip().lstrip("﻿") for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.lower().startswith("unnamed:")]]
    return df.dropna(how="all")


def _to_number(s: pd.Series) -> pd.Series:
    """'1,234', '$56', '7.5%', ' 12 ' -> numbers; anything else -> NaN."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    t = s.astype(str).str.strip().str.replace(r"[,\s$€£%]", "", regex=True)
    t = t.str.replace(r"^\((.*)\)$", r"-\1", regex=True)          # (123) -> -123
    return pd.to_numeric(t.replace({"": np.nan, "nan": np.nan, "None": np.nan, "-": np.nan}), errors="coerce")


def normalize_zip(s: pd.Series) -> pd.Series:
    """'601', 601.0, '00601', '00601-1234', 'ZIP 00601' -> '00601'; invalid -> NaN."""
    t = s.astype(str).str.strip()
    t = t.str.replace(r"\.0+$", "", regex=True).str.split("-").str[0]
    t = t.str.replace(r"\D", "", regex=True)
    t = t.where(t.str.len().between(1, 5))
    return t.str.zfill(5)


def _norm_name(c):
    return "".join(ch for ch in str(c).lower() if ch.isalnum())


_ZIP_HINTS = ["zcta5ce10", "zcta5ce20", "zcta5", "zcta", "zip5", "zipcode", "zip", "postalcode", "postcode", "postal", "zip_code"]
_LAT_HINTS = ["latitude", "lat", "intptlat10", "intptlat20", "intptlat", "ycoord", "y"]
_LON_HINTS = ["longitude", "lng", "lon", "long", "intptlon10", "intptlon20", "intptlon", "xcoord", "x"]
_TERR_HINTS = ["terr", "territory", "territoryname", "territoryid", "terrname", "terrid", "territorycode",
               "terrcode", "alignment", "salesterritory", "region", "district", "area"]
_NOT_METRIC_HINTS = ["aland", "awater", "intpt", "lat", "lon", "lng", "zip", "zcta", "fips", "geoid", "code", "id"]


def guess_column_mapping(df_raw: pd.DataFrame) -> Dict[str, Any]:
    """Best guess of which column is which (the user can change every one)."""
    cols = list(df_raw.columns)
    norm = {c: _norm_name(c) for c in cols}

    def by_hint(hints, exclude=()):
        for h in hints:                                   # exact match first, in hint priority
            for c in cols:
                if c not in exclude and norm[c] == _norm_name(h):
                    return c
        for h in hints:                                   # then "contains" for longer hints
            if len(_norm_name(h)) >= 4:
                for c in cols:
                    if c not in exclude and _norm_name(h) in norm[c]:
                        return c
        return None

    sample = df_raw.head(500)
    zip_col = by_hint(_ZIP_HINTS)
    if zip_col is None:                                   # values that look like ZIPs
        for c in cols:
            z = normalize_zip(sample[c])
            if z.notna().mean() > 0.9 and _to_number(sample[c]).notna().mean() > 0.9:
                zip_col = c
                break
    lat_col = by_hint(_LAT_HINTS, exclude=(zip_col,))
    lon_col = by_hint(_LON_HINTS, exclude=(zip_col, lat_col))
    for c_, lo_, hi_ in ((lat_col, -90, 90), (lon_col, -180, 180)):   # sanity: coordinates in range
        if c_ is not None:
            v = _to_number(sample[c_])
            if v.notna().mean() < 0.5 or not v.dropna().between(lo_, hi_).all():
                if c_ == lat_col:
                    lat_col = None
                else:
                    lon_col = None
    terr_col = by_hint(_TERR_HINTS, exclude=(zip_col, lat_col, lon_col))
    numeric = [c for c in cols if c not in (zip_col, lat_col, lon_col, terr_col)
               and _to_number(sample[c]).notna().mean() >= 0.9]
    metrics = [c for c in numeric if not any(h in norm[c] for h in _NOT_METRIC_HINTS)]
    return {"zip": zip_col, "lat": lat_col, "lon": lon_col, "terr": terr_col,
            "numeric": numeric, "metrics": metrics}


def apply_column_mapping(df_raw: pd.DataFrame, zip_col: str, lat_col: Optional[str] = None,
                         lon_col: Optional[str] = None, terr_col: Optional[str] = None,
                         metric_cols=(), geo_ctx: Optional[dict] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Raw upload -> standard frame (zip, latitude, longitude, [Terr], metrics).
    Rows with an unreadable ZIP are dropped; duplicate ZIPs are merged
    (metrics summed, coordinates averaged, first territory kept); missing
    coordinates come from the ZIP polygon centre in the geo cache. Returns the
    frame and a report for the UI."""
    if not zip_col or zip_col not in df_raw.columns:
        raise ValueError("Choose the column that holds the ZIP code.")
    rep: Dict[str, Any] = {"rows": int(len(df_raw))}
    d = pd.DataFrame({"zip": normalize_zip(df_raw[zip_col])})
    d["latitude"] = _to_number(df_raw[lat_col]) if lat_col else np.nan
    d["longitude"] = _to_number(df_raw[lon_col]) if lon_col else np.nan
    if terr_col:
        d["Terr"] = df_raw[terr_col].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
    renamed = {}
    for c in metric_cols or ():
        name = str(c).strip()
        if name in RESERVED_COLUMNS or name in d.columns:
            name = f"{name} (data)"
        renamed[c] = name
        d[name] = _to_number(df_raw[c]).fillna(0.0)
    rep["metric_names"] = renamed
    rep["bad_zip_rows"] = int(d["zip"].isna().sum())
    d = d[d["zip"].notna()]
    agg = {"latitude": ("latitude", "mean"), "longitude": ("longitude", "mean")}
    if terr_col:
        agg["Terr"] = ("Terr", "first")
    for name in renamed.values():
        agg[name] = (name, "sum")
    n_before = len(d)
    d = d.groupby("zip").agg(**agg).reset_index()
    rep["duplicate_rows_merged"] = int(n_before - len(d))
    rep["coords_filled"] = 0
    rep["in_zcta"] = None
    if geo_ctx is not None:
        idx = d["zip"].map(geo_ctx["index"])
        rep["in_zcta"] = int(idx.notna().sum())
        miss = (d["latitude"].isna() | d["longitude"].isna()) & idx.notna()
        if miss.any():
            ii = idx[miss].astype(int).to_numpy()
            d.loc[miss, "latitude"] = geo_ctx["cy"][ii]
            d.loc[miss, "longitude"] = geo_ctx["cx"][ii]
            rep["coords_filled"] = int(miss.sum())
    no_xy = d["latitude"].isna() | d["longitude"].isna()
    rep["dropped_no_location"] = int(no_xy.sum())
    rep["dropped_workload"] = {n: float(d.loc[no_xy, n].sum()) for n in renamed.values()}
    d = d[~no_xy].reset_index(drop=True)
    rep["zips"] = int(len(d))
    if terr_col:
        rep["territories"] = int(d["Terr"].dropna().nunique())
    rep["metric_totals"] = {n: float(d[n].sum()) for n in renamed.values()}
    return d, rep


# =========================================================
# 2. CONSTRAINT CONFIG HELPERS + FEASIBILITY  (UNCHANGED)
# =========================================================

ConstraintConfig = Dict[str, Dict[str, Any]]
ConstraintRange  = Dict[str, Tuple[float, float]]


def normalize_constraints(constraints_cfg):
    metrics, min_bounds, max_bounds, hard_flags = [], {}, {}, {}
    for m, cfg in constraints_cfg.items():
        if cfg is None:
            continue
        mn   = cfg.get("min", None)
        mx   = cfg.get("max", None)
        hard = bool(cfg.get("hard", False))
        if mn is None or mx is None:
            raise ValueError(f"Both 'min' and 'max' must be provided for metric '{m}'.")
        if mn >= mx:
            raise ValueError(f"For metric '{m}', min must be < max.")
        metrics.append(m)
        min_bounds[m] = float(mn)
        max_bounds[m] = float(mx)
        hard_flags[m] = hard
    if not metrics:
        raise ValueError("No metrics provided in constraints_cfg.")
    return metrics, min_bounds, max_bounds, hard_flags


def cfg_to_ranges(cfg: ConstraintConfig) -> ConstraintRange:
    return {m: (float(v["min"]), float(v["max"])) for m, v in cfg.items()}


def feasibility_check(df, ranges):
    per_metric = {}
    totals = {m: df[m].sum() for m in ranges if m in df.columns}
    for m, (lo, hi) in ranges.items():
        t    = totals.get(m, 0.0)
        minT = int(np.ceil(t / hi))  if hi > 0 else 1
        maxT = int(np.floor(t / lo)) if lo > 0 else np.inf
        per_metric[m] = (minT, maxT)
    gmin = max(v[0] for v in per_metric.values())
    gmax = min(v[1] for v in per_metric.values())
    return gmin <= gmax, per_metric, (gmin, gmax), totals


# =========================================================
# 3A. DBSCAN HELPERS  (UNCHANGED)
# =========================================================

def estimate_dbscan_epsilon(coords, k=4, percentile=90.0):
    if len(coords) < k + 1:
        return 0.5
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree")
    nbrs.fit(coords)
    distances, _ = nbrs.kneighbors(coords)
    knn_distances = distances[:, k]
    return float(max(np.percentile(knn_distances, percentile), 0.05))


def _deduplicate_centers(centers, min_dist=0.001):
    kept = [centers[0]]
    for c in centers[1:]:
        if np.linalg.norm(np.array(kept) - c, axis=1).min() > min_dist:
            kept.append(c)
    return np.array(kept)


def _build_weighted_coords(df, primary_metric, geo_weight=1.0, metric_weight=0.0):
    scaler = StandardScaler()
    geo    = scaler.fit_transform(df[["latitude", "longitude"]].values)
    if metric_weight == 0.0 or primary_metric not in df.columns:
        return geo * geo_weight
    metric_scaled = StandardScaler().fit_transform(
        df[primary_metric].values.reshape(-1, 1)
    )
    return np.hstack([geo * geo_weight, metric_scaled * metric_weight])


# =========================================================
# 3B. INITIAL CLUSTERING  (UNCHANGED)
# =========================================================

def initial_clustering(
    df, n_clusters, primary_metric="Calls_KL", method="kmeans",
    linkage="ward", dbscan_eps=None, dbscan_min_samples=None,
    dbscan_geo_weight=1.0, dbscan_metric_weight=0.0,
    dbscan_eps_percentile=90.0, verbose=True,
):
    df     = df.copy()
    method = method.lower()

    if primary_metric not in df.columns:
        raise ValueError(f"primary_metric '{primary_metric}' not in df columns.")

    df_nonzero = df[df[primary_metric] > 0].copy()
    df_zero    = df[df[primary_metric] == 0].copy()

    if df_nonzero.empty:
        raise ValueError(f"No non-zero rows for primary_metric='{primary_metric}'.")

    coords = df_nonzero[["latitude", "longitude"]].values
    k_eff  = min(max(2, int(n_clusters)), len(df_nonzero))

    if method == "kmeans":
        km = KMeans(n_clusters=k_eff, random_state=42, n_init=10)
        df_nonzero["cluster"] = km.fit_predict(coords)
        df["cluster"] = -1
        df.loc[df_nonzero.index, "cluster"] = df_nonzero["cluster"].values
        if not df_zero.empty:
            nn = NearestNeighbors(n_neighbors=1)
            nn.fit(km.cluster_centers_)
            _, nearest = nn.kneighbors(df_zero[["latitude", "longitude"]].values)
            df.loc[df_zero.index, "cluster"] = nearest.flatten()

    elif method == "hierarchical":
        ag = AgglomerativeClustering(n_clusters=k_eff, linkage=linkage)
        df_nonzero["cluster"] = ag.fit_predict(coords)
        df["cluster"] = -1
        df.loc[df_nonzero.index, "cluster"] = df_nonzero["cluster"].values
        if not df_zero.empty:
            centers = df_nonzero.groupby("cluster")[["latitude", "longitude"]].mean()
            nn = NearestNeighbors(n_neighbors=1)
            nn.fit(centers.values)
            _, idx = nn.kneighbors(df_zero[["latitude", "longitude"]].values)
            df.loc[df_zero.index, "cluster"] = centers.index.to_numpy()[idx.flatten()]

    elif method == "dbscan":
        eps = dbscan_eps
        ms  = dbscan_min_samples
        if ms is None:
            ms = max(3, int(np.log(len(df_nonzero))))

        X  = _build_weighted_coords(df_nonzero, primary_metric, dbscan_geo_weight, dbscan_metric_weight)
        if eps is None:
            # V0.12 fix: estimate epsilon in the SAME (standardised) space DBSCAN
            # clusters in. Earlier versions estimated it on raw lat/lon degrees.
            eps = estimate_dbscan_epsilon(X, percentile=dbscan_eps_percentile)
        db = DBSCAN(eps=eps, min_samples=ms, algorithm="ball_tree")
        db_labels = db.fit_predict(X)

        n_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
        if n_db == 0:
            km = KMeans(n_clusters=k_eff, random_state=42, n_init=10)
            df_nonzero["cluster"] = km.fit_predict(coords)
        else:
            db_centroids = []
            for cid in sorted(set(db_labels)):
                if cid == -1:
                    continue
                mask  = db_labels == cid
                sub   = df_nonzero[mask]
                w     = sub[primary_metric].values
                w_sum = w.sum()
                if w_sum > 0:
                    db_centroids.append([
                        float(np.average(sub["latitude"].values,  weights=w)),
                        float(np.average(sub["longitude"].values, weights=w)),
                    ])
                else:
                    db_centroids.append([float(sub["latitude"].mean()), float(sub["longitude"].mean())])
            db_centroids = np.array(db_centroids)

            if len(db_centroids) >= k_eff:
                meta = KMeans(n_clusters=k_eff, random_state=42, n_init=10)
                meta.fit(db_centroids)
                init_centers = meta.cluster_centers_
            else:
                n_extra      = k_eff - len(db_centroids)
                noise_mask   = db_labels == -1
                noise_coords = coords[noise_mask] if noise_mask.sum() > 0 else coords
                extra = KMeans(n_clusters=min(n_extra, len(noise_coords)), random_state=42, n_init=5)
                extra.fit(noise_coords)
                init_centers = np.vstack([db_centroids, extra.cluster_centers_])
                init_centers = _deduplicate_centers(init_centers)
                k_eff = min(k_eff, len(init_centers))

            km = KMeans(n_clusters=k_eff, init=init_centers[:k_eff], n_init=1, max_iter=500, random_state=42)
            df_nonzero["cluster"] = km.fit_predict(coords)

        df["cluster"] = -1
        df.loc[df_nonzero.index, "cluster"] = df_nonzero["cluster"].values
        if not df_zero.empty:
            centers = df_nonzero.groupby("cluster")[["latitude", "longitude"]].mean()
            nn = NearestNeighbors(n_neighbors=1, algorithm="ball_tree")
            nn.fit(centers.values)
            _, idx = nn.kneighbors(df_zero[["latitude", "longitude"]].values)
            df.loc[df_zero.index, "cluster"] = centers.index.to_numpy()[idx.flatten()]
    else:
        raise ValueError("method must be 'kmeans', 'hierarchical', or 'dbscan'.")

    df["cluster"] = df["cluster"].astype(int)
    return df


# =========================================================
# 4. REFINE CLUSTERS (MULTI-CONSTRAINT)  (UNCHANGED)
# =========================================================

def _build_zip_adjacency(df, shapefile_path=None):
    if nx is None:
        return None

    df = df.copy()
    df["zip"] = df["zip"].astype(str).str.zfill(5)
    zips = set(df["zip"].unique())

    G = nx.Graph()
    for z in zips:
        G.add_node(z)

    if shapefile_path is not None:
        try:
            gdf = gpd.read_file(shapefile_path)[["ZCTA5CE10", "geometry"]]
            gdf["zip"] = gdf["ZCTA5CE10"].astype(str).str.zfill(5)
            gdf = gdf[gdf["zip"].isin(zips)].copy()
            if gdf.crs is None:
                gdf.set_crs("EPSG:4326", inplace=True)
            sindex = gdf.sindex
            for idx, geom in gdf["geometry"].items():
                zi = gdf.at[idx, "zip"]
                for jdx in sindex.intersection(geom.bounds):
                    if jdx <= idx:
                        continue
                    zj = gdf.at[jdx, "zip"]
                    if geom.touches(gdf.at[jdx, "geometry"]) or geom.intersects(gdf.at[jdx, "geometry"]):
                        if not G.has_edge(zi, zj):
                            G.add_edge(zi, zj)
            return G
        except Exception:
            pass

    coords = df[["latitude", "longitude"]].values
    kdtree = KDTree(coords)
    dists, idxs = kdtree.query(coords, k=min(6, len(coords)))
    for i, (nbrs, ds) in enumerate(zip(idxs, dists)):
        zi = df.iloc[i]["zip"]
        for j, d in zip(nbrs[1:], ds[1:]):
            if d < 2.0:
                zj = df.iloc[j]["zip"]
                if not G.has_edge(zi, zj):
                    G.add_edge(zi, zj)
    return G


def refine_clusters_multi(
    df, constraints_cfg, primary_metric="Calls_KL",
    max_outer_iter=100, shapefile_path=None, verbose=True,
):
    df = df.copy()

    primary_cfg = constraints_cfg[primary_metric]
    min_band    = primary_cfg.get("min")
    max_band    = primary_cfg.get("max")
    if min_band is None or max_band is None:
        raise ValueError(f"constraints_cfg['{primary_metric}'] needs 'min' and 'max'.")

    nt_cfg = constraints_cfg.get("Num_Territories")
    nt_min = nt_cfg.get("min") if nt_cfg else None
    nt_max = nt_cfg.get("max") if nt_cfg else None

    if "final_territory" in df.columns:
        df["final_territory"] = df["final_territory"].astype(int)
    elif "cluster" in df.columns:
        df["final_territory"] = df["cluster"].astype(int)
    else:
        df_nz  = df[df[primary_metric] > 0].copy()
        total  = df_nz[primary_metric].sum()
        target = 0.5 * (min_band + max_band)
        if target <= 0:
            target = max_band
        est_k = max(5, min(int(round(total / max(target, 1e-6))), 200))
        km    = KMeans(n_clusters=min(est_k, len(df_nz)), random_state=42, n_init=10)
        df_nz["final_territory"] = km.fit_predict(df_nz[["latitude", "longitude"]].values)
        df["final_territory"] = -1
        df.loc[df_nz.index, "final_territory"] = df_nz["final_territory"].values
        df_z = df[df[primary_metric] == 0]
        if not df_z.empty:
            nn = NearestNeighbors(n_neighbors=1)
            nn.fit(km.cluster_centers_)
            _, nc = nn.kneighbors(df_z[["latitude", "longitude"]].values)
            df.loc[df_z.index, "final_territory"] = nc.flatten()
        df["final_territory"] = df["final_territory"].astype(int)

    next_tid = int(df["final_territory"].max()) + 1

    for iteration in range(1, max_outer_iter + 1):
        gb      = df.groupby("final_territory")
        summary = gb.agg(
            total_primary=(primary_metric, "sum"),
            lat=("latitude",  "mean"),
            lon=("longitude", "mean"),
        ).reset_index()

        to_split   = summary[summary["total_primary"] > max_band]["final_territory"].tolist()
        any_split  = False
        for tid in to_split:
            block = df[df["final_territory"] == tid]
            if len(block) < 2:
                continue
            km   = KMeans(n_clusters=2, random_state=42, n_init=10)
            lbls = km.fit_predict(block[["latitude", "longitude"]])
            df.loc[block.index[lbls == 0], "final_territory"] = tid
            df.loc[block.index[lbls == 1], "final_territory"] = next_tid
            next_tid  += 1
            any_split  = True

        if any_split:
            continue

        gb      = df.groupby("final_territory")
        summary = gb.agg(
            total_primary=(primary_metric, "sum"),
            lat=("latitude",  "mean"),
            lon=("longitude", "mean"),
        ).reset_index()

        viol = summary[summary["total_primary"] < min_band]
        if viol.empty:
            break

        centers = summary[["lat", "lon"]].values
        nn = NearestNeighbors(n_neighbors=min(50, len(centers)), algorithm="ball_tree")
        nn.fit(centers)

        merged_this_round = False
        for _, row in viol.iterrows():
            tid    = int(row["final_territory"])
            t_prim = row["total_primary"]
            row_idx = summary.index[summary["final_territory"] == tid][0]
            _, nbrs = nn.kneighbors([centers[row_idx]])
            candidate = None
            for idx in nbrs[0][1:]:
                nid    = int(summary.iloc[idx]["final_territory"])
                n_prim = float(summary.iloc[idx]["total_primary"])
                if (t_prim + n_prim) <= max_band:
                    candidate = nid
                    break
            if candidate is None and len(nbrs[0]) > 1:
                candidate = int(summary.iloc[nbrs[0][1]]["final_territory"])
            if candidate is None:
                continue
            df.loc[df["final_territory"] == tid, "final_territory"] = candidate
            merged_this_round = True

        if not merged_this_round:
            break

    if nt_cfg is not None and (nt_min is not None or nt_max is not None):
        for _nt_iter in range(20):
            T = int(df["final_territory"].nunique())
            in_range = (
                (nt_min is None or T >= int(nt_min)) and
                (nt_max is None or T <= int(nt_max))
            )
            if in_range:
                break
            if nt_min is not None and T < int(nt_min):
                gb_nt = (
                    df.groupby("final_territory")[primary_metric]
                    .sum().reset_index(name="total_primary")
                    .sort_values("total_primary", ascending=False)
                )
                for _, r in gb_nt.iterrows():
                    tid   = r["final_territory"]
                    block = df[df["final_territory"] == tid]
                    if len(block) < 2:
                        continue
                    km   = KMeans(n_clusters=2, random_state=42, n_init=10)
                    lbls = km.fit_predict(block[["latitude", "longitude"]])
                    df.loc[block.index[lbls == 0], "final_territory"] = tid
                    df.loc[block.index[lbls == 1], "final_territory"] = next_tid
                    next_tid += 1
                    break
            elif nt_max is not None and T > int(nt_max):
                gb_nt = df.groupby("final_territory").agg(
                    total_primary=(primary_metric, "sum"),
                    lat=("latitude", "mean"), lon=("longitude", "mean"),
                ).reset_index().sort_values("total_primary", ascending=True)
                centers_nt = gb_nt[["lat", "lon"]].values
                nn_nt = NearestNeighbors(n_neighbors=min(len(centers_nt), 10), algorithm="ball_tree")
                nn_nt.fit(centers_nt)
                for _, r in gb_nt.iterrows():
                    tid     = int(r["final_territory"])
                    row_pos = int(np.where(gb_nt["final_territory"].values == tid)[0][0])
                    _, nbrs = nn_nt.kneighbors([centers_nt[row_pos]])
                    target  = None
                    for nb_pos in nbrs[0]:
                        cand = int(gb_nt.iloc[nb_pos]["final_territory"])
                        if cand != tid:
                            target = cand
                            break
                    if target is None:
                        continue
                    df.loc[df["final_territory"] == tid, "final_territory"] = target
                    break

    df["final_territory"] = df["final_territory"].fillna(-1).astype(int)
    gb = df.groupby("final_territory")

    territory_summary = gb.agg(
        center_lat=("latitude",  "mean"),
        center_lon=("longitude", "mean"),
        zip_count =("zip",       "count"),
    ).reset_index()

    for m in constraints_cfg:
        if m in df.columns:
            territory_summary[m] = gb[m].sum().values
    if "Calls_KL" in df.columns:
        territory_summary["total_Calls_KL"] = gb["Calls_KL"].sum().values

    metric_stats = {}
    for m, cfg in constraints_cfg.items():
        if m == "Num_Territories":
            continue
        if m == "Top_Target_Pct":
            if not {"Targets", "Top_Targets"}.issubset(df.columns):
                continue
            s = (
                gb["Top_Targets"].sum()
                / gb["Targets"].sum().replace(0, np.nan) * 100.0
            ).fillna(0.0)
        elif m in df.columns:
            s = gb[m].sum()
        else:
            continue
        stats = {
            "min":             float(s.min()),
            "max":             float(s.max()),
            "mean":            float(s.mean()),
            "std":             float(s.std(ddof=0) if len(s) > 1 else 0.0),
            "cv_percent":      float((s.std(ddof=0) / s.mean() * 100) if s.mean() > 0 else 0.0),
            "num_territories": int(len(s)),
            "num_violating_min": int((s < cfg["min"]).sum()) if cfg.get("min") is not None else 0,
            "num_violating_max": int((s > cfg["max"]).sum()) if cfg.get("max") is not None else 0,
        }
        metric_stats[m] = stats

    if nt_cfg is not None:
        n_terr = int(df["final_territory"].nunique())
        metric_stats["Num_Territories"] = {
            "min": float(n_terr), "max": float(n_terr),
            "mean": float(n_terr), "std": 0.0, "cv_percent": 0.0,
            "num_territories": 1,
            "num_violating_min": int(nt_min is not None and n_terr < nt_min),
            "num_violating_max": int(nt_max is not None and n_terr > nt_max),
        }

    hard_ok, hard_messages = True, []
    for m, cfg in constraints_cfg.items():
        if not cfg.get("hard", False) or m not in metric_stats:
            continue
        t     = metric_stats[m]
        lo, hi = cfg.get("min"), cfg.get("max")
        parts  = []
        if lo is not None and t["min"] < lo:
            parts.append(f"min violated: {t['min']:.1f} < {lo:.1f}")
        if hi is not None and t["max"] > hi:
            parts.append(f"max violated: {t['max']:.1f} > {hi:.1f}")
        if parts:
            hard_ok = False
            hard_messages.append(f"- {m}: {'; '.join(parts)}")

    metrics_out = {
        "per_metric":                 metric_stats,
        "primary_metric":             primary_metric,
        "hard_constraints_satisfied": hard_ok,
        "hard_violation_messages":    hard_messages,
        "suggested_hard_ranges": {
            m: {"min_achieved": s["min"], "max_achieved": s["max"]}
            for m, s in metric_stats.items()
        },
    }

    return df, territory_summary, metrics_out


# =========================================================
# 5. RECOMPUTE METRICS  (UNCHANGED)
# =========================================================

def recompute_metrics_and_summary(df, constraints_cfg, primary_metric="Calls_KL"):
    df = df.copy()
    df["final_territory"] = df["final_territory"].fillna(-1).astype(int)
    gb = df.groupby("final_territory")

    territory_summary = gb.agg(
        center_lat=("latitude",  "mean"),
        center_lon=("longitude", "mean"),
        zip_count =("zip",       "count"),
    ).reset_index()

    for m in constraints_cfg:
        if m in df.columns:
            territory_summary[m] = gb[m].sum().values
    if "Calls_KL" in df.columns:
        territory_summary["total_Calls_KL"] = gb["Calls_KL"].sum().values

    metric_stats = {}
    nt_cfg = constraints_cfg.get("Num_Territories")

    for m, cfg in constraints_cfg.items():
        if m == "Top_Target_Pct":
            if not {"Targets", "Top_Targets"}.issubset(df.columns):
                continue
            s = (
                gb["Top_Targets"].sum()
                / gb["Targets"].sum().replace(0, np.nan) * 100.0
            ).fillna(0.0)
        elif m in df.columns:
            s = gb[m].sum()
        else:
            continue
        stats = {
            "min":             float(s.min()),
            "max":             float(s.max()),
            "mean":            float(s.mean()),
            "std":             float(s.std(ddof=0) if len(s) > 1 else 0.0),
            "cv_percent":      float((s.std(ddof=0) / s.mean() * 100) if s.mean() > 0 else 0.0),
            "num_territories": int(len(s)),
            "num_violating_min": int((s < cfg["min"]).sum()) if cfg.get("min") is not None else 0,
            "num_violating_max": int((s > cfg["max"]).sum()) if cfg.get("max") is not None else 0,
        }
        metric_stats[m] = stats

    if nt_cfg is not None:
        n_terr = int(df["final_territory"].nunique())
        metric_stats["Num_Territories"] = {
            "min": float(n_terr), "max": float(n_terr),
            "mean": float(n_terr), "std": 0.0, "cv_percent": 0.0,
            "num_territories": 1,
            "num_violating_min": int(nt_cfg.get("min") is not None and n_terr < nt_cfg["min"]),
            "num_violating_max": int(nt_cfg.get("max") is not None and n_terr > nt_cfg["max"]),
        }

    hard_ok, hard_messages = True, []
    for m, cfg in constraints_cfg.items():
        if not cfg.get("hard", False) or m not in metric_stats:
            continue
        t     = metric_stats[m]
        lo, hi = cfg.get("min"), cfg.get("max")
        parts  = []
        if lo is not None and t["min"] < lo:
            parts.append(f"min violated: {t['min']:.1f} < {lo:.1f}")
        if hi is not None and t["max"] > hi:
            parts.append(f"max violated: {t['max']:.1f} > {hi:.1f}")
        if parts:
            hard_ok = False
            hard_messages.append(f"- {m}: {'; '.join(parts)}")

    return territory_summary, {
        "per_metric":                 metric_stats,
        "primary_metric":             primary_metric,
        "hard_constraints_satisfied": hard_ok,
        "hard_violation_messages":    hard_messages,
        "suggested_hard_ranges": {
            m: {"min_achieved": s["min"], "max_achieved": s["max"]}
            for m, s in metric_stats.items()
        },
    }


# =========================================================
# 6. STATE & CONTIGUITY HELPERS  (UNCHANGED)
# =========================================================

def attach_state_to_df(df, zcta_shapefile_path, state_shapefile_path):
    gdf_zcta  = gpd.read_file(zcta_shapefile_path)[["ZCTA5CE10", "geometry"]]
    gdf_zcta["zip"] = gdf_zcta["ZCTA5CE10"].astype(str).str.zfill(5)
    gdf_state = gpd.read_file(state_shapefile_path)[["STATEFP", "STUSPS", "geometry"]]
    if gdf_zcta.crs != gdf_state.crs:
        gdf_state = gdf_state.to_crs(gdf_zcta.crs)
    gdf_zcta["centroid"]  = gdf_zcta.geometry.centroid
    gdf_centroids = gdf_zcta.set_geometry("centroid")
    joined    = gpd.sjoin(gdf_centroids, gdf_state, how="left", predicate="within")
    state_map = joined[["zip", "STATEFP", "STUSPS"]].drop_duplicates()
    df = df.copy()
    df["zip"] = df["zip"].astype(str).str.zfill(5)
    df = df.merge(state_map, on="zip", how="left")
    df.rename(columns={"STATEFP": "state_fips", "STUSPS": "state"}, inplace=True)
    return df


def enforce_state_boundaries(df, verbose=True):
    df       = df.copy()
    next_tid = int(df["final_territory"].max()) + 1
    for tid in sorted(df["final_territory"].unique()):
        sub    = df[df["final_territory"] == tid]
        states = sub["state"].dropna().unique()
        if len(states) <= 1:
            continue
        dominant = sub["state"].value_counts().idxmax()
        for st_val in states:
            if st_val == dominant:
                continue
            mask = (df["final_territory"] == tid) & (df["state"] == st_val)
            df.loc[mask, "final_territory"] = next_tid
            next_tid += 1
    return df


def enforce_contiguity(df, shapefile_path, verbose=True):
    if nx is None:
        return df
    df = df.copy()
    df["zip"] = df["zip"].astype(str).str.zfill(5)
    gdf_zips = gpd.read_file(shapefile_path)[["ZCTA5CE10", "geometry"]]
    gdf_zips["zip"] = gdf_zips["ZCTA5CE10"].astype(str).str.zfill(5)
    used_zips = df["zip"].unique()
    gdf = gdf_zips[gdf_zips["zip"].isin(used_zips)].copy()
    if gdf.empty:
        return df
    terr_map = df[["zip", "final_territory"]].drop_duplicates()
    gdf = gdf.merge(terr_map, on="zip", how="left")
    if gdf.crs is None:
        gdf.set_crs("EPSG:4326", inplace=True)
    sindex = gdf.sindex
    G = nx.Graph()
    for idx in gdf.index:
        G.add_node(idx)
    for idx, geom in gdf["geometry"].items():
        for j in sindex.intersection(geom.bounds):
            if j <= idx:
                continue
            if geom.touches(gdf.at[j, "geometry"]) or geom.intersects(gdf.at[j, "geometry"]):
                G.add_edge(idx, j)
    zip_by_index  = gdf["zip"].to_dict()
    index_by_zip  = {z: i for i, z in zip_by_index.items()}
    terr_by_zip   = df.set_index("zip")["final_territory"].to_dict()
    terr_centers  = df.groupby("final_territory")[["latitude", "longitude"]].mean().to_dict("index")
    for tid in sorted(df["final_territory"].unique()):
        zips_tid = df[df["final_territory"] == tid]["zip"].unique()
        node_ids = [index_by_zip[z] for z in zips_tid if z in index_by_zip]
        if len(node_ids) <= 1:
            continue
        comps = list(nx.connected_components(G.subgraph(node_ids)))
        if len(comps) <= 1:
            continue
        comps_sorted = sorted(comps, key=len, reverse=True)
        for comp in comps_sorted[1:]:
            comp_zips  = [zip_by_index[i] for i in comp]
            nbr_counts = {}
            for node in comp:
                for nbr in G.neighbors(node):
                    if nbr in comp:
                        continue
                    nbr_tid = terr_by_zip.get(zip_by_index.get(nbr))
                    if nbr_tid and nbr_tid != tid:
                        nbr_counts[nbr_tid] = nbr_counts.get(nbr_tid, 0) + 1
            if nbr_counts:
                new_tid = max(nbr_counts, key=nbr_counts.get)
            else:
                sub_df  = df[df["zip"].isin(comp_zips)]
                c_lat   = sub_df["latitude"].mean()
                c_lon   = sub_df["longitude"].mean()
                new_tid = min(
                    (t for t in terr_centers if t != tid),
                    key=lambda t: (
                        (terr_centers[t]["latitude"] - c_lat) ** 2
                        + (terr_centers[t]["longitude"] - c_lon) ** 2
                    ),
                    default=tid,
                )
            if new_tid != tid:
                df.loc[df["zip"].isin(comp_zips), "final_territory"] = new_tid
                for z in comp_zips:
                    terr_by_zip[z] = new_tid
    return df


# =========================================================
# 7. WORKLOAD INDEX CALCULATOR  (UNCHANGED)
# =========================================================

def calculate_workload_index(
    df: pd.DataFrame,
    target_num_territories: int,
    metric_weights: Dict[str, float],
) -> pd.DataFrame:
    df = df.copy()
    total_pool = target_num_territories * 1000.0
    missing = [m for m in metric_weights if m not in df.columns]
    if missing:   # V0.13: never silently build the index from a subset of the chosen metrics
        raise ValueError(f"Metric column(s) not in the data: {', '.join(map(str, missing))}")
    valid_metrics = {m: w for m, w in metric_weights.items() if m in df.columns and w > 0}
    if not valid_metrics:
        raise ValueError("None of the selected metrics are present in the dataset.")
    total_w = sum(valid_metrics.values())
    norm_weights = {m: w / total_w for m, w in valid_metrics.items()}
    weighted_raw = pd.Series(0.0, index=df.index)
    for m, w in norm_weights.items():
        weighted_raw += df[m].fillna(0) * w
    total_weighted_raw = weighted_raw.sum()
    if total_weighted_raw == 0:
        df["Calculated_Workload_Index"] = 0.0
    else:
        df["Calculated_Workload_Index"] = (weighted_raw / total_weighted_raw) * total_pool
    return df


# =========================================================
# 8. HEALTH CHECK AUDIT FUNCTIONS  (UNCHANGED)
# =========================================================

def _norm_terr_label(v):
    """'7.0' -> '7', strip spaces, blanks/NaN -> None (V0.12)."""
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return None
    if len(s) > 2 and s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        s = s[:-2]
    return s


def build_baseline_df(df_prepared: pd.DataFrame,
                      unassigned_labels=("0",)) -> Tuple[pd.DataFrame, Dict[int, str]]:
    """Existing alignment -> final_territory codes. V0.12: labels are
    normalised ('7.0' == '7') and ZIPs whose Terr is blank or listed in
    `unassigned_labels` (default '0') are left out instead of forming a
    territory of their own."""
    df = df_prepared.copy()
    df["Terr"] = df["Terr"].map(_norm_terr_label)
    skip = {str(u) for u in (unassigned_labels or ())}
    df = df[df["Terr"].notna() & ~df["Terr"].isin(skip)].copy()
    codes, uniques = pd.factorize(df["Terr"])
    df["final_territory"] = codes.astype(int)
    terr_label_map: Dict[int, str] = {int(i): str(lbl) for i, lbl in enumerate(uniques)}
    return df, terr_label_map


def count_unassigned(df_prepared: pd.DataFrame, unassigned_labels=("0",), wi_col="Workload_Index"):
    """(ZIPs, workload) that build_baseline_df leaves out."""
    lab = df_prepared["Terr"].map(_norm_terr_label)
    skip = {str(u) for u in (unassigned_labels or ())}
    m = lab.isna() | lab.isin(skip)
    wi = float(df_prepared.loc[m, wi_col].sum()) if wi_col in df_prepared.columns else 0.0
    return int(m.sum()), wi


def audit_workload_index(
    df_baseline: pd.DataFrame,
    terr_label_map: Dict[int, str],
    wi_min: float = 800.0,
    wi_max: float = 1200.0,
    wi_col: str = "Workload_Index",
) -> Dict[str, Any]:
    if wi_col not in df_baseline.columns:
        return {"error": f"Column '{wi_col}' not found in data."}
    gb  = df_baseline.groupby("final_territory")[wi_col].sum()
    n   = len(gb)
    in_range = ((gb >= wi_min) & (gb <= wi_max)).sum()
    below    = (gb < wi_min).sum()
    above    = (gb > wi_max).sum()
    pct_viol = round(100 * (below + above) / max(n, 1), 1)
    detail = []
    for tid, val in gb.items():
        status = "In Range" if wi_min <= val <= wi_max else ("Below Min" if val < wi_min else "Above Max")
        detail.append({
            "Territory":        terr_label_map.get(tid, f"T{tid}"),
            "final_territory":  tid,
            wi_col:             round(float(val), 1),
            "Status":           status,
            "Deviation":        round(float(val) - (wi_min + wi_max) / 2, 1),
        })
    return {
        "total_territories": n,
        "in_range":          int(in_range),
        "below_min":         int(below),
        "above_max":         int(above),
        "pct_violating":     pct_viol,
        "wi_min":            wi_min,
        "wi_max":            wi_max,
        "detail":            pd.DataFrame(detail),
    }


def _default_state_shapefile(shapefile_path):
    return os.path.join(os.path.dirname(shapefile_path) or ".", "tl_2020_us_state.shp")


def audit_state_boundaries(
    df_baseline: pd.DataFrame,
    shapefile_path: str,
    state_shapefile_path: str,
    terr_label_map: Dict[int, str],
) -> Dict[str, Any]:
    """V0.12: state per ZIP from the cached geo context (same centroid-in-state
    rule as attach_state_to_df, verified identical), falling back to a full
    shapefile read only if the cache cannot be built."""
    try:
        ctx = load_zip_geo_context(shapefile_path, state_shapefile_path, verbose=False)
        st_map = pd.Series(ctx["state"], index=ctx["zips"]).replace("", np.nan)
        df_with_state = df_baseline.copy()
        df_with_state["state"] = df_with_state["zip"].astype(str).str.zfill(5).map(st_map).values
    except Exception:
        try:
            df_with_state = attach_state_to_df(df_baseline, shapefile_path, state_shapefile_path)
        except Exception as e:
            return {"error": str(e), "cross_state_count": 0, "detail": pd.DataFrame()}
    gb = df_with_state.groupby("final_territory")["state"].apply(
        lambda x: x.dropna().nunique()
    )
    cross = gb[gb > 1]
    detail_rows = []
    for tid, n_states in cross.items():
        sub    = df_with_state[df_with_state["final_territory"] == tid]
        states = sub["state"].dropna().value_counts()
        detail_rows.append({
            "Territory":       terr_label_map.get(tid, f"T{tid}"),
            "final_territory": tid,
            "States Spanned":  n_states,
            "State Breakdown": ", ".join(f"{s}({c})" for s, c in states.items()),
        })
    return {
        "total_territories":  len(gb),
        "cross_state_count":  int(len(cross)),
        "compliant_count":    int(len(gb) - len(cross)),
        "detail":             pd.DataFrame(detail_rows),
    }


def audit_contiguity(
    df_baseline: pd.DataFrame,
    shapefile_path: str,
    terr_label_map: Dict[int, str],
    state_shapefile_path: Optional[str] = None,
    wi_col: str = "Workload_Index",
) -> Dict[str, Any]:
    """V0.12: uses the cached ZIP adjacency and separates real fragments
    (pieces cut off from the territory's main body on the same land mass)
    from islands/exclaves with no land link at all (Alaska, Hawaii, Keys...),
    which no alignment can make contiguous."""
    if nx is None:
        return {"error": "networkx not installed.", "fragmented_count": 0, "detail": pd.DataFrame()}
    try:
        ctx = load_zip_geo_context(shapefile_path, state_shapefile_path or _default_state_shapefile(shapefile_path),
                                   verbose=False)
    except Exception as e:
        return {"error": str(e), "fragmented_count": 0, "detail": pd.DataFrame()}
    df = df_baseline.reset_index(drop=True)
    zg = _ZipGraph(df, ctx)
    labels = pd.factorize(df["final_territory"])[0]
    tids = pd.factorize(df["final_territory"])[1]
    comp, _ = _label_components(zg.nbrs, zg.n, np.zeros(zg.n, dtype=int))     # physical land masses
    w = np.maximum(df[wi_col].to_numpy(float), 0) if wi_col in df.columns else np.zeros(zg.n)
    pieces, P, p_size, first, p_terr, main, whole = _territory_pieces(labels, zg, comp, w)
    p_w = np.bincount(pieces, weights=w, minlength=P)
    stats = defaultdict(lambda: {"frag": 0, "frag_zips": 0, "frag_wi": 0.0, "islands": 0, "main": 0})
    for p in range(P):
        t = int(p_terr[p])
        s = stats[t]
        if main[t] == p:
            s["main"] = int(p_size[p])
        elif whole[p]:
            s["islands"] += 1
        else:
            s["frag"] += 1
            s["frag_zips"] += int(p_size[p])
            s["frag_wi"] += float(p_w[p])
    rows = []
    for t, s in stats.items():
        if s["frag"] or s["islands"]:
            tid = int(tids[t])
            rows.append({
                "Territory":          terr_label_map.get(tid, f"T{tid}"),
                "final_territory":    tid,
                "Fragments":          s["frag"],
                "Fragment ZIPs":      s["frag_zips"],
                "Fragment WI":        round(s["frag_wi"], 1),
                "Island Pieces":      s["islands"],
                "Main Body ZIPs":     s["main"],
            })
    detail = pd.DataFrame(rows)
    if not detail.empty:
        detail = detail.sort_values(["Fragments", "Fragment ZIPs"], ascending=False).reset_index(drop=True)
    n_terr = int(labels.max()) + 1 if len(labels) else 0
    fragmented = int((detail["Fragments"] > 0).sum()) if not detail.empty else 0
    return {
        "total_territories": n_terr,
        "fragmented_count":  fragmented,
        "contiguous_count":  n_terr - fragmented,
        "island_only_count": int(((detail["Fragments"] == 0) & (detail["Island Pieces"] > 0)).sum()) if not detail.empty else 0,
        "detail":            detail,
    }


def compute_disruption(
    df_primary: pd.DataFrame,
    df_secondary: pd.DataFrame,
    unassigned_labels=("0",),
    wi_col: str = "Workload_Index",
) -> Dict[str, Any]:
    """Share of ZIPs that change territory between two scenarios.

    V0.12: labels are normalised ('7.0' == '7'). If the two files use the
    same territory names, ZIPs are compared by label. If they use different
    naming (e.g. names vs numeric codes), each secondary territory is first
    matched to the primary territory it overlaps most (one-to-one, Hungarian
    assignment on shared ZIPs), so a renamed territory is not counted as
    100% disruption."""
    from scipy.optimize import linear_sum_assignment
    skip = {str(u) for u in (unassigned_labels or ())}

    def _lab(s):
        out = s.map(_norm_terr_label)
        return out.where(out.notna() & ~out.isin(skip), "Unassigned")

    cols_p = ["zip", "Terr"] + ([wi_col] if wi_col in df_primary.columns else [])
    p = df_primary[cols_p].copy()
    s = df_secondary[["zip", "Terr"]].copy()
    p["zip"] = p["zip"].astype(str).str.zfill(5)
    s["zip"] = s["zip"].astype(str).str.zfill(5)
    p["Terr_Primary"] = _lab(p["Terr"])
    s["Terr_Secondary"] = _lab(s["Terr"])
    merged = p.drop(columns="Terr").merge(s.drop(columns="Terr"), on="zip", how="inner")
    if merged.empty:
        return {"error": "No overlapping ZIPs between scenarios.", "pct_disruption": None}

    p_labels = set(merged["Terr_Primary"]) - {"Unassigned"}
    s_labels = set(merged["Terr_Secondary"]) - {"Unassigned"}
    shared = len(p_labels & s_labels) / max(len(s_labels), 1)
    if shared >= 0.5:
        mode = "labels"
        merged["Secondary_As_Primary"] = merged["Terr_Secondary"]
        mapping = pd.DataFrame()
    else:
        mode = "matched"
        ct = pd.crosstab(merged["Terr_Secondary"], merged["Terr_Primary"])
        ct = ct.drop(index="Unassigned", errors="ignore").drop(columns="Unassigned", errors="ignore")
        r, c = linear_sum_assignment(-ct.to_numpy())
        # a pairing with no shared ZIPs is not a match: that territory is new
        m = {ct.index[i]: ct.columns[j] for i, j in zip(r, c) if ct.iat[i, j] > 0}
        merged["Secondary_As_Primary"] = merged["Terr_Secondary"].map(
            lambda x: "Unassigned" if x == "Unassigned" else m.get(x, f"(new) {x}"))
        sizes = merged.groupby("Terr_Secondary").size()
        mapping = pd.DataFrame([{
            "Secondary Territory": k, "Matched Primary Territory": v,
            "Shared ZIPs": int(ct.loc[k, v]),
            "Share of Secondary ZIPs %": round(100 * ct.loc[k, v] / max(sizes.get(k, 1), 1), 1),
        } for k, v in m.items()]).sort_values("Share of Secondary ZIPs %")

    merged["changed"] = merged["Secondary_As_Primary"] != merged["Terr_Primary"]
    n_changed = int(merged["changed"].sum())
    n_total = len(merged)
    out = {
        "total_zips":     n_total,
        "changed_zips":   n_changed,
        "stable_zips":    n_total - n_changed,
        "pct_disruption": round(100 * n_changed / max(n_total, 1), 1),
        "mode":           mode,
        "mapping":        mapping,
        "detail":         merged.loc[merged["changed"], ["zip", "Terr_Primary", "Terr_Secondary", "Secondary_As_Primary"]]
                          .rename(columns={"Secondary_As_Primary": "Matched To (Primary)"}),
    }
    if wi_col in merged.columns and merged[wi_col].sum() > 0:
        out["pct_disruption_wi"] = round(100 * merged.loc[merged["changed"], wi_col].sum()
                                         / merged[wi_col].sum(), 1)
    return out


# =========================================================
# 9. MAP CREATION  (UNCHANGED)
# =========================================================

# ── V0.12 map geometry cache ─────────────────────────────────────────────
# Dissolving 33k full-detail ZCTA polygons took ~6 minutes per map. The cache
# holds every ZIP polygon simplified ONCE with coverage simplification (shared
# borders stay identical, so territories still meet exactly), built in spatial
# tiles with a neighbour halo to keep memory low. Maps then dissolve light
# polygons in seconds. File: <shapefile>.mapgeom.parquet (+ .sig sidecar).

_MAP_GEOM_TOLERANCE = 0.004   # degrees (~400 m); the old map simplified to 0.005


def _map_geom_paths(shapefile_path):
    base = os.path.splitext(shapefile_path)[0]
    return base + ".mapgeom.parquet", base + ".mapgeom.sig"


def _map_geom_candidates(shapefile_path):
    return list(zip(_cache_paths(shapefile_path, ".mapgeom.parquet"), _cache_paths(shapefile_path, ".mapgeom.sig")))


def _build_zip_map_geometry(shapefile_path, tolerance=_MAP_GEOM_TOLERANCE, tile_deg=2.0, verbose=True):
    import pyogrio
    import shapely
    from collections import defaultdict
    fids, bounds = pyogrio.read_bounds(shapefile_path)
    xmin, ymin, xmax, ymax = bounds
    n = len(fids)
    tiles = defaultdict(list)
    for k in range(n):
        if xmax[k] - xmin[k] > 30.0:                     # antimeridian-crossing: own tile
            tiles[("wide", k)].append(k)
        else:
            tiles[(int(np.floor((xmin[k] + xmax[k]) / 2 / tile_deg)),
                   int(np.floor((ymin[k] + ymax[k]) / 2 / tile_deg)))].append(k)
    bbox_tree = shapely.STRtree(shapely.box(xmin, ymin, xmax, ymax))
    out_geom = np.empty(n, dtype=object)
    out_zip = np.array([""] * n, dtype="<U5")
    for t_i, owned in enumerate(tiles.values()):
        owned = np.array(sorted(owned), dtype=np.int64)
        region = shapely.box(xmin[owned].min(), ymin[owned].min(), xmax[owned].max(), ymax[owned].max())
        sel = np.union1d(owned, bbox_tree.query(region))   # owned + every neighbour (halo)
        fl = [int(fids[i]) for i in sel]
        gdf = pyogrio.read_dataframe(shapefile_path, fids=fl, columns=["ZCTA5CE10"], fid_as_index=True).loc[fl]
        geoms = np.asarray(gdf.geometry.values, dtype=object)
        try:
            simp = shapely.coverage_simplify(geoms, tolerance)
        except Exception:
            simp = shapely.simplify(geoms, tolerance, preserve_topology=True)
        pos = np.searchsorted(sel, owned)
        out_geom[owned] = simp[pos]
        out_zip[owned] = gdf["ZCTA5CE10"].astype(str).str.zfill(5).to_numpy()[pos]
        if verbose and t_i % 100 == 0:
            print(f"  map geometry cache: tile {t_i + 1}/{len(tiles)}")
    crs = pyogrio.read_info(shapefile_path).get("crs")
    return gpd.GeoDataFrame({"zip": out_zip}, geometry=list(out_geom), crs=crs)


def load_zip_map_geometry(shapefile_path, verbose=True):
    """Simplified ZIP polygons for maps (cached on disk). None if unavailable.
    Like the adjacency cache, it is used as-is when the shapefile is not
    deployed, and rebuilt (one-off, ~4 min) when the shapefile has changed."""
    have_src = os.path.exists(shapefile_path)
    sig = f"{_file_signature(shapefile_path)}|tol={_MAP_GEOM_TOLERANCE}" if have_src else None
    for pq, sig_path in _map_geom_candidates(shapefile_path):
        try:
            if os.path.exists(pq):
                if sig is None or (os.path.exists(sig_path) and open(sig_path).read().strip() == sig):
                    return gpd.read_parquet(pq)
        except Exception:
            continue
    if not have_src:
        return None
    try:
        if verbose:
            print("Building map geometry cache (one-off, a few minutes)...")
        g = _build_zip_map_geometry(shapefile_path, verbose=verbose)

        def _write(pq_path):
            g.to_parquet(pq_path)
            with open(os.path.splitext(pq_path)[0] + ".sig", "w") as f:
                f.write(sig)
        _save_cache(_cache_paths(shapefile_path, ".mapgeom.parquet"), _write)
        return g
    except Exception as e:
        if verbose:
            print(f"Map geometry cache unavailable ({e}); using full-detail polygons.")
        return None


def _constraints_to_text(constraints_cfg):
    parts = []
    for m, cfg in constraints_cfg.items():
        kind = "HARD" if cfg.get("hard", False) else "SOFT"
        parts.append(f"{m} [{cfg.get('min')}, {cfg.get('max')}] {kind}")
    return " | ".join(parts)


def create_territory_map(
    df, shapefile_path, constraint_text="", output_html=None,
    show_zip_points=True, constraints_cfg=None, primary_metric="Calls_KL",
    map_style="espatial",
):
    if "final_territory" not in df.columns:
        raise ValueError("df must contain 'final_territory'.")
    if constraints_cfg is None:
        constraints_cfg = {}

    gb = df.groupby("final_territory")
    territory_summary = gb.agg(
        center_lat=("latitude",  "mean"),
        center_lon=("longitude", "mean"),
        zip_count =("zip",       "count"),
    ).reset_index()

    for m in constraints_cfg:
        if m in df.columns:
            territory_summary[m] = gb[m].sum().values
    for bm in ["Calls_KL", "Targets", "Top_Targets", "Workload_Index", "Calculated_Workload_Index"]:
        if bm in df.columns and bm not in territory_summary.columns:
            territory_summary[bm] = gb[bm].sum().values
    if "Calls_KL" in df.columns:
        territory_summary["total_Calls_KL"] = gb["Calls_KL"].sum().values
    if "Terr_label" in df.columns:          # V0.12: real territory names on the map
        territory_summary["Terr_label"] = gb["Terr_label"].first().values

    territory_summary["violates_any_hard"] = False
    for m, cfg in constraints_cfg.items():
        if not cfg.get("hard", False) or m not in territory_summary.columns:
            continue
        lo, hi = cfg.get("min"), cfg.get("max")
        v = np.zeros(len(territory_summary), dtype=bool)
        if lo is not None: v |= territory_summary[m] < lo
        if hi is not None: v |= territory_summary[m] > hi
        territory_summary["violates_any_hard"] |= v

    total_territories = len(territory_summary)
    if total_territories == 0:
        raise ValueError("No territories in df.")
    map_center = [df["latitude"].mean(), df["longitude"].mean()]

    used_zips  = df["zip"].astype(str).str.zfill(5).unique()
    gdf_zips   = load_zip_map_geometry(shapefile_path, verbose=False)     # V0.12: cached, pre-simplified
    pre_simplified = gdf_zips is not None
    if not pre_simplified:
        gdf_zips = gpd.read_file(shapefile_path)[["ZCTA5CE10", "geometry"]]
        gdf_zips["zip"] = gdf_zips["ZCTA5CE10"].astype(str).str.zfill(5)
        gdf_zips = gdf_zips[["zip", "geometry"]]
    gdf_zips   = gdf_zips[gdf_zips["zip"].isin(used_zips)]
    gdf_merged = gdf_zips.merge(df[["zip", "final_territory"]].drop_duplicates(), on="zip", how="inner")
    try:
        # ZCTAs form a clean coverage: coverage union just drops shared edges
        gdf_terr = gdf_merged.dissolve(by="final_territory", method="coverage").reset_index()
        bad = ~gdf_terr.geometry.is_valid
        if bad.any():
            gdf_terr.loc[bad, "geometry"] = gdf_terr.loc[bad, "geometry"].buffer(0)
    except Exception:
        gdf_terr = gdf_merged.dissolve(by="final_territory").reset_index()

    cols_to_merge = list(dict.fromkeys(
        ["final_territory", "zip_count"]
        + [m for m in constraints_cfg if m in territory_summary.columns]
        + [b for b in ["Calls_KL", "Workload_Index", "Calculated_Workload_Index",
                        "Targets", "total_Calls_KL", "violates_any_hard", "Terr_label"]
           if b in territory_summary.columns]
    ))
    gdf_terr = gdf_terr.merge(territory_summary[cols_to_merge], on="final_territory", how="left")

    if len(gdf_terr) > 20 and not pre_simplified:
        gdf_terr["geometry"] = gdf_terr["geometry"].simplify(0.005, preserve_topology=True)
    elif pre_simplified and len(gdf_terr) > 1:
        # territories form a coverage too: simplify shared borders once, so
        # neighbours stay matched (per-territory simplify leaves gaps/overlaps)
        try:
            import shapely as _shp
            simp = _shp.coverage_simplify(gdf_terr.geometry.values, 0.006)
            if _shp.is_valid(simp).all():
                gdf_terr["geometry"] = simp
        except Exception:
            pass
    if gdf_terr.crs and gdf_terr.crs.to_string() != "EPSG:4326":
        gdf_terr = gdf_terr.to_crs("EPSG:4326")

    # ── MAP TILE: Use CartoDB Positron per design spec ──
    territory_map = folium.Map(
        location=map_center, zoom_start=6,
        tiles=None, control_scale=True, prefer_canvas=True,
    )
    folium.TileLayer(
        tiles=CARTO_TILES,
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="CARTO Positron",
        control=False,
    ).add_to(territory_map)

    # ── TERRITORY COLOR PALETTE — design-system aligned ──
    _PALETTE = [
        "#58B7B0", "#F47B20", "#6C7CE0", "#E06C9F",
        "#48A9A6", "#D4A853", "#7B8CDE", "#C75C8A",
        "#3D9B94", "#B8922E", "#5A6BCB", "#AD4D78",
        "#2E8A83", "#9F7E1A", "#4A5ABB", "#984068",
        "#3366cc", "#dc3912", "#ff9900", "#109618",
    ]
    tids = sorted(territory_summary["final_territory"].unique())
    if total_territories > len(_PALETTE):
        cmap = cm_mpl.get_cmap("tab20c", total_territories)
        for i in range(len(_PALETTE), total_territories):
            _PALETTE.append(colors.rgb2hex(cmap(i % cmap.N)[:3]))
    tcolors = {tid: _PALETTE[i % len(_PALETTE)] for i, tid in enumerate(tids)}

    # ── INFO BOX (top-left, white card) ──
    territory_map.get_root().html.add_child(folium.Element(f"""
        <div style="position:fixed;top:10px;left:10px;z-index:9999;font-size:12px;
                    background:#FFFFFF;border:1px solid #D6E2E6;border-radius:10px;padding:14px 18px;
                    box-shadow:0 2px 8px rgba(32,52,58,.08);max-width:280px;
                    font-family:'Segoe UI','Helvetica Neue',sans-serif;">
          <div style="font-weight:700;color:#20343A;margin-bottom:6px;font-size:13px;
                      letter-spacing:-0.2px;">
            {constraint_text or "Territory Alignment Accelerator"}
          </div>
          <div style="font-size:11px;color:#667085;border-top:1px solid #D6E2E6;padding-top:8px;">
            <div style="margin-bottom:3px;">Territories: <b style="color:#20343A;">{total_territories}</b></div>
            <div style="margin-bottom:3px;">ZIPs: <b style="color:#20343A;">{len(df)}</b></div>
            <div>Primary: <b style="color:#20343A;">{primary_metric}</b></div>
          </div>
        </div>
    """))

    tooltip_fields = ["final_territory", "zip_count"]
    if "Terr_label" in gdf_terr.columns:
        tooltip_fields.insert(1, "Terr_label")
    if primary_metric in gdf_terr.columns:
        tooltip_fields.append(primary_metric)

    _alias_overrides = {"final_territory": "ID:", "zip_count": "ZIPs:", "Terr_label": "Territory:"}
    tooltip_aliases = [_alias_overrides.get(f, f + ":") for f in tooltip_fields]

    # V0.12: 5 decimals (~1 m) is plenty for display and shrinks the map HTML a lot
    #       (display copy only - the returned / exported geometry stays valid)
    import shapely as _shp
    _disp = gdf_terr.copy()
    _disp["geometry"] = _shp.transform(_disp.geometry.values, lambda c: np.round(c, 5))

    # ── TERRITORY POLYGONS — low opacity per design spec ──
    for _, row in _disp.iterrows():
        tid = int(row["final_territory"])
        col = tcolors.get(tid, "#999999")
        vh  = bool(row.get("violates_any_hard", False))
        style = {
            "fillColor": col, "fillOpacity": 0.28,
            "color": "#F47B20" if vh else col,
            "weight": 2.5 if vh else 1.5,
            **({"dashArray": "5, 5"} if vh else {}),
        }
        folium.GeoJson(
            gpd.GeoDataFrame([row], geometry="geometry", crs=gdf_terr.crs).to_json(),
            name=f"Territory {tid}", control=False,   # V0.12: keep 'macro_element_...' rows out of the layer panel
            style_function=lambda x, s=style: s,
            tooltip=folium.GeoJsonTooltip(
                fields=tooltip_fields, aliases=tooltip_aliases, localize=True,
                style=("background-color:#FFFFFF;color:#20343A;"
                       "font-family:'Segoe UI','Helvetica Neue',sans-serif;"
                       "font-size:12px;padding:8px 12px;"
                       "border:1px solid #D6E2E6;border-radius:8px;"
                       "box-shadow:0 2px 6px rgba(0,0,0,.06);"),
            ),
        ).add_to(territory_map)

    # ── CENTER MARKERS ──
    cg = folium.FeatureGroup(name="Territory Centers", show=True).add_to(territory_map)
    for _, row in territory_summary.iterrows():
        tid    = int(row["final_territory"])
        col    = tcolors.get(tid, "#999999")
        vh     = bool(row.get("violates_any_hard", False))
        pm_val = float(row[primary_metric]) if primary_metric in row else None
        terr_dn = str(row["Terr_label"]) if "Terr_label" in row and pd.notna(row.get("Terr_label")) else f"Territory {tid}"

        # ── POPUP: White card with border per design spec ──
        popup_html = f"""
        <div style="font-family:'Segoe UI','Helvetica Neue',sans-serif;min-width:210px;
                    background:#FFFFFF;border-radius:10px;overflow:hidden;
                    border:1px solid #D6E2E6;box-shadow:0 2px 8px rgba(0,0,0,.06);">
          <div style="background:{col};color:white;padding:10px 14px;
                      font-weight:700;font-size:13px;">
            {terr_dn}
          </div>
          <div style="padding:10px 14px;">
            <table style="width:100%;border-collapse:collapse;font-size:12px;">
              <tr><td style="padding:6px 0;border-bottom:1px solid #D6E2E6;color:#667085;">ZIPs</td>
                  <td style="padding:6px 0;border-bottom:1px solid #D6E2E6;text-align:right;
                      font-weight:600;color:#20343A;">{int(row['zip_count'])}</td></tr>
        """
        if pm_val is not None:
            popup_html += f"""
              <tr><td style="padding:6px 0;border-bottom:1px solid #D6E2E6;color:#667085;">{primary_metric}</td>
                  <td style="padding:6px 0;border-bottom:1px solid #D6E2E6;text-align:right;
                      font-weight:600;color:#20343A;">{pm_val:,.0f}</td></tr>
            """
        popup_html += "</table>"
        if vh:
            popup_html += f"""<div style="margin-top:10px;padding:8px 10px;background:#FFF7ED;
                        border-left:3px solid #F47B20;border-radius:4px;font-size:11px;
                        color:#20343A;">
              <strong style="color:#F47B20;">&#9888; Constraint Violation</strong></div>"""
        popup_html += "</div></div>"

        folium.CircleMarker(
            location=[row["center_lat"], row["center_lon"]],
            radius=max(8, min(20, row["zip_count"] / 3)),
            color="white", weight=2, fill=True,
            fill_color=col, fill_opacity=0.9,
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=terr_dn,
        ).add_to(cg)

    if show_zip_points:
        zg  = folium.FeatureGroup(name="ZIP Code Points", show=False).add_to(territory_map)
        # V0.13: points for ZIPs with workload in the primary metric (any column name)
        src = df[df[primary_metric] > 0] if primary_metric in df.columns else df
        if len(src) > 8000:
            src = src.nlargest(8000, primary_metric) if primary_metric in src.columns else src.head(8000)
        for _, r in src.iterrows():
            tid = int(r["final_territory"])
            folium.CircleMarker(
                location=[r["latitude"], r["longitude"]], radius=2.5,
                color="white", weight=1, fill=True,
                fill_color=tcolors.get(tid, "#000"), fill_opacity=0.8,
                tooltip=(f"<div style='background:#fff;color:#20343A;padding:4px 8px;"
                         f"border:1px solid #D6E2E6;border-radius:6px;font-size:11px;'>"
                         f"<b>ZIP:</b> {r['zip']} | T: {tid}</div>"),
            ).add_to(zg)

    # ── LEGEND (bottom-right, white card) ──
    legend_html = (
        '<div style="position:fixed;bottom:20px;right:20px;z-index:9999;'
        'font-size:11px;background:#FFFFFF;border:1px solid #D6E2E6;border-radius:10px;'
        'padding:14px 16px;box-shadow:0 2px 8px rgba(32,52,58,.08);max-width:200px;'
        'max-height:260px;overflow-y:auto;font-family:\'Segoe UI\',\'Helvetica Neue\',sans-serif;">'
        '<div style="font-weight:700;color:#667085;margin-bottom:8px;font-size:10px;'
        'text-transform:uppercase;letter-spacing:0.6px;">Territory Legend</div>'
    )
    for i, tid in enumerate(list(tids)[:8]):
        col     = tcolors.get(tid, "#999")
        lbl_row = territory_summary[territory_summary["final_territory"] == tid]
        if not lbl_row.empty and "Terr_label" in lbl_row.columns and pd.notna(lbl_row["Terr_label"].iloc[0]):
            display_name = str(lbl_row["Terr_label"].iloc[0])
        else:
            display_name = f"Territory {tid}"
        legend_html += (
            f'<div style="display:flex;align-items:center;margin-bottom:4px;font-size:10px;">'
            f'<span style="display:inline-block;width:12px;height:12px;background:{col};'
            f'margin-right:8px;border-radius:3px;flex-shrink:0;"></span>'
            f'<span style="color:#20343A;">{display_name}</span></div>'
        )
    if total_territories > 8:
        legend_html += f'<div style="margin-top:6px;font-size:9px;color:#667085;font-style:italic;">+ {total_territories - 8} more</div>'
    legend_html += (
        '<div style="margin-top:10px;padding-top:8px;border-top:1px solid #D6E2E6;'
        'font-size:9px;color:#667085;">'
        '<div>&#9632; Orange border = constraint violation</div>'
        '<div>&#9679; Circle = territory centre</div></div></div>'
    )
    territory_map.get_root().html.add_child(folium.Element(legend_html))
    folium.LayerControl(collapsed=False, position="topleft").add_to(territory_map)

    try:
        from folium.plugins import Fullscreen, MeasureControl
        Fullscreen(position="topleft").add_to(territory_map)
        territory_map.add_child(MeasureControl(position="topleft", primary_length_unit="miles"))
    except Exception:
        pass

    if output_html:
        territory_map.save(output_html)

    return territory_map, gdf_terr, territory_summary


# =========================================================
# 10. OPTIMIZER CLASSES  (UNCHANGED)
# =========================================================

class MILPOptimizer:
    def __init__(self, df, constraints_cfg, primary_metric):
        self.df = df.copy()
        self.constraints = constraints_cfg
        self.primary_metric = primary_metric

    def calculate_constraint_violations(self, df):
        violations = 0
        gb = df.groupby("final_territory")
        for metric, cfg in self.constraints.items():
            if metric not in df.columns or metric == "Num_Territories":
                continue
            sums = gb[metric].sum()
            if cfg.get("min") is not None: violations += (sums < cfg["min"]).sum()
            if cfg.get("max") is not None: violations += (sums > cfg["max"]).sum()
        return violations

    def optimize(self, max_territories=50, time_limit=60):
        if not PULP_AVAILABLE:
            raise ImportError("PuLP not installed.")
        pm_cfg = self.constraints.get(self.primary_metric, {})
        total  = self.df[self.primary_metric].sum() if self.primary_metric in self.df.columns else len(self.df)
        avg    = (pm_cfg.get("min", 0) + pm_cfg.get("max", float("inf"))) / 2
        nt_cfg = self.constraints.get("Num_Territories")
        if nt_cfg is not None:
            lo, hi = nt_cfg.get("min"), nt_cfg.get("max")
            if lo and hi:
                k = max(2, int(round(0.5 * (float(lo) + float(hi)))))
            elif lo:
                k = max(2, int(lo))
            elif hi:
                k = max(2, int(hi))
            else:
                k = max(2, min(int(total / avg) if avg > 0 else 20, max_territories))
        else:
            k = max(2, min(int(total / avg) if avg > 0 else 20, max_territories))

        n      = len(self.df)
        coords = self.df[["latitude", "longitude"]].values
        rng    = np.random.default_rng(42)
        c_idx  = rng.choice(n, size=min(k, n), replace=False)
        centers = coords[c_idx]

        def _haver_km(lat1, lon1, lat2, lon2):
            R = 6371.0
            dlat = np.radians(lat2 - lat1)
            dlon = np.radians(lon2 - lon1)
            a    = (np.sin(dlat/2)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(dlon/2)**2)
            return 2 * R * np.arcsin(np.sqrt(a))

        dist_km = np.array([
            [_haver_km(coords[i, 0], coords[i, 1], centers[t, 0], centers[t, 1]) for t in range(k)]
            for i in range(n)
        ])

        prob = pulp.LpProblem("Territory_MILP", pulp.LpMinimize)
        x = pulp.LpVariable.dicts(
            "x", [(i, t) for i in range(n) for t in range(k)],
            lowBound=0, upBound=1, cat="Binary"
        )
        for i in range(n):
            prob += pulp.lpSum(x[(i, t)] for t in range(k)) == 1
        min_zips = max(2, n // (k * 3))
        for t in range(k):
            prob += pulp.lpSum(x[(i, t)] for i in range(n)) >= min_zips
        if self.primary_metric in self.constraints and self.primary_metric in self.df.columns:
            lo = pm_cfg.get("min")
            hi = pm_cfg.get("max")
            for t in range(k):
                total_t = pulp.lpSum(float(self.df.iloc[i][self.primary_metric]) * x[(i, t)] for i in range(n))
                if lo is not None: prob += total_t >= float(lo)
                if hi is not None: prob += total_t <= float(hi)
        # Max driving distance hard constraint
        drive_cfg  = self.constraints.get("Max_Drive_KM")
        drive_hard = (drive_cfg is not None and bool(drive_cfg.get("hard", False)))
        drive_max  = float(drive_cfg["max"]) if drive_hard and drive_cfg.get("max") else None
        if drive_hard and drive_max is not None:
            for i in range(n):
                for t in range(k):
                    if dist_km[i, t] > drive_max:
                        prob += x[(i, t)] == 0
        prob += pulp.lpSum(dist_km[i, t] * x[(i, t)] for i in range(n) for t in range(k))
        solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)
        prob.solve(solver)

        result = self.df.copy()
        assignments = {}
        for i in range(n):
            for t in range(k):
                val = pulp.value(x[(i, t)])
                if val is not None and val > 0.5:
                    assignments[self.df.iloc[i]["zip"]] = t
                    break
        result["final_territory"] = result["zip"].map(assignments).fillna(-1).astype(int)
        return result, self.calculate_constraint_violations(result)


class GraphPartitionOptimizer:
    def __init__(self, df, constraints_cfg, primary_metric, shapefile_path=None):
        self.df             = df.copy()
        self.constraints    = constraints_cfg
        self.primary_metric = primary_metric
        self.shapefile_path = shapefile_path

    def calculate_constraint_violations(self, df):
        violations = 0
        gb = df.groupby("final_territory")
        for metric, cfg in self.constraints.items():
            if metric not in df.columns or metric == "Num_Territories":
                continue
            sums = gb[metric].sum()
            if cfg.get("min") is not None: violations += (sums < cfg["min"]).sum()
            if cfg.get("max") is not None: violations += (sums > cfg["max"]).sum()
        return violations

    def build_adjacency_graph(self, df=None):
        if nx is None:
            raise ImportError("networkx not installed.")
        working_df = (df if df is not None else self.df).copy()
        working_df["zip"] = working_df["zip"].astype(str).str.zfill(5)
        zips   = set(working_df["zip"].unique())
        coords = working_df[["latitude", "longitude"]].values
        G = nx.Graph()
        for _, row in working_df.iterrows():
            G.add_node(row["zip"], lat=float(row["latitude"]), lon=float(row["longitude"]))
        if self.shapefile_path is not None:
            try:
                gdf = gpd.read_file(self.shapefile_path)[["ZCTA5CE10", "geometry"]]
                gdf["zip"] = gdf["ZCTA5CE10"].astype(str).str.zfill(5)
                gdf = gdf[gdf["zip"].isin(zips)].copy()
                if gdf.crs is None:
                    gdf.set_crs("EPSG:4326", inplace=True)
                sindex = gdf.sindex
                for idx, geom in gdf["geometry"].items():
                    zi = gdf.at[idx, "zip"]
                    for jdx in sindex.intersection(geom.bounds):
                        if jdx <= idx:
                            continue
                        zj    = gdf.at[jdx, "zip"]
                        other = gdf.at[jdx, "geometry"]
                        if geom.touches(other) or geom.intersects(other):
                            if zi in G and zj in G and not G.has_edge(zi, zj):
                                try:
                                    shared = float(geom.intersection(other).length)
                                except Exception:
                                    shared = 0.001
                                G.add_edge(zi, zj, weight=max(shared, 0.001))
                return G
            except Exception:
                pass
        kdtree = KDTree(coords)
        dists, idxs = kdtree.query(coords, k=min(6, len(coords)))
        for i, (nbrs, ds) in enumerate(zip(idxs, dists)):
            zi = working_df.iloc[i]["zip"]
            for j, d in zip(nbrs[1:], ds[1:]):
                if d < 2.0:
                    zj = working_df.iloc[j]["zip"]
                    if not G.has_edge(zi, zj):
                        G.add_edge(zi, zj, weight=1.0 / (d + 0.001))
        return G

    def optimize(self):
        if nx is None:
            raise ImportError("networkx not installed.")
        try:
            from networkx.algorithms.community import kernighan_lin_bisection
        except ImportError:
            raise ImportError("networkx >= 2.6 required.")
        G      = self.build_adjacency_graph()
        pm_cfg = self.constraints.get(self.primary_metric, {})
        total  = self.df[self.primary_metric].sum() if self.primary_metric in self.df.columns else len(self.df)
        avg    = (pm_cfg.get("min", 0) + pm_cfg.get("max", float("inf"))) / 2
        k      = max(2, min(int(total / avg) if avg > 0 else 20, 100))
        nt_cfg = self.constraints.get("Num_Territories")
        if nt_cfg:
            lo, hi = nt_cfg.get("min"), nt_cfg.get("max")
            if lo and hi:
                k = max(2, int(round(0.5 * (float(lo) + float(hi)))))
            elif lo:
                k = max(2, int(lo))

        def bisect(graph, depth):
            if depth <= 1 or len(graph.nodes) < 2:
                return [list(graph.nodes)]
            try:
                pa, pb = kernighan_lin_bisection(graph, weight="weight")
            except Exception:
                nodes = list(graph.nodes)
                mid   = len(nodes) // 2
                pa, pb = set(nodes[:mid]), set(nodes[mid:])
            ka = max(1, int(depth * len(pa) / len(graph.nodes)))
            kb = depth - ka
            return bisect(graph.subgraph(pa).copy(), ka) + bisect(graph.subgraph(pb).copy(), kb)

        partitions = bisect(G, k)
        result = self.df.copy()
        tmap   = {z: tid for tid, zips in enumerate(partitions) for z in zips}
        result["final_territory"] = result["zip"].map(tmap).fillna(-1).astype(int)
        return result, self.calculate_constraint_violations(result)


class TerritoryOptimizationOrchestrator:
    def __init__(self, df, constraints_cfg, primary_metric, shapefile_path=None):
        self.df             = df.copy()
        self.constraints    = constraints_cfg
        self.primary_metric = primary_metric
        self.shapefile_path = shapefile_path

    def _count_violations(self, solution):
        violations = 0
        gb = solution.groupby("final_territory")
        for m, cfg in self.constraints.items():
            if m not in solution.columns or m == "Num_Territories":
                continue
            sums = gb[m].sum()
            if cfg.get("min") is not None: violations += (sums < cfg["min"]).sum()
            if cfg.get("max") is not None: violations += (sums > cfg["max"]).sum()
        return violations

    def solve_with_fallback(self, algorithm_sequence=None, verbose=True, dbscan_kwargs=None):
        if algorithm_sequence is None:
            algorithm_sequence = ["hierarchical", "graph", "milp"]
        dbscan_kwargs = dbscan_kwargs or {}
        best_solution, best_violations, best_algo = None, float("inf"), None
        for algo in algorithm_sequence:
            try:
                if verbose:
                    print(f"▶ Trying {algo.upper()}...")
                if algo == "milp":
                    opt = MILPOptimizer(self.df, self.constraints, self.primary_metric)
                    solution, violations = opt.optimize()
                elif algo == "graph":
                    opt = GraphPartitionOptimizer(
                        self.df, self.constraints, self.primary_metric,
                        shapefile_path=self.shapefile_path,
                    )
                    solution, violations = opt.optimize()
                elif algo == "voronoi":
                    opt = VoronoiOptimizer(self.df, self.constraints, self.primary_metric)
                    solution, violations = opt.optimize()
                elif algo in ("dbscan", "kmeans", "hierarchical"):
                    pm_cfg = self.constraints[self.primary_metric]
                    total  = self.df[self.primary_metric].sum() if self.primary_metric in self.df.columns else len(self.df)
                    target = 0.5 * (pm_cfg["min"] + pm_cfg["max"])
                    k      = max(2, min(int(round(total / max(target, 1e-6))), 200))
                    df_init = initial_clustering(
                        self.df, n_clusters=k, primary_metric=self.primary_metric,
                        method=algo, verbose=verbose, **{
                            k_: v for k_, v in dbscan_kwargs.items()
                            if algo == "dbscan"
                        },
                    )
                    solution, _, _ = refine_clusters_multi(
                        df_init, constraints_cfg=self.constraints,
                        primary_metric=self.primary_metric, verbose=verbose,
                    )
                    violations = self._count_violations(solution)
                else:
                    continue
                if verbose:
                    print(f"   → {algo} violations: {violations}")
                if violations == 0:
                    if verbose:
                        print(f"✅ Perfect solution from {algo}!")
                    return solution
                if violations < best_violations:
                    best_violations = violations
                    best_solution   = solution
                    best_algo       = algo
            except Exception as e:
                if verbose:
                    print(f"   ⚠ {algo} failed: {e}")
                continue
        if verbose and best_solution is not None:
            print(f"🎯 Best: {best_algo} with {best_violations} violations")
        return best_solution if best_solution is not None else self.df


class ChainedOptimizationEngine:
    """
    V0.12 chained engine - ONE engine, swappable seeding.

      A. Plan     territory count per group (each state when the state toggle
                  is on, the whole map when it is off) and per land mass.
      B. Seed     DBSCAN density seeds by default. KMeans / Hierarchical /
                  Voronoi / Graph (KL) / MILP (p-median) only change THIS step.
      C. Grow     capacity-aware multi-source growth on the ZIP adjacency
                  graph: territories are contiguous by construction and never
                  cross a state line when the toggle is on.
      D. Balance  iterative MILP boundary trading (default) - or greedy swap,
                  or the legacy greedy split/merge loop, for comparison.
      E. Repair   contiguity repair; islands with no land link are reported.

    Every ZIP move in D/E stays inside its group (state), so the state rule
    holds at every stage, and the territory count fixed in A never changes.
    """

    BALANCERS = ("milp", "greedy", "greedy_split_merge", "none")

    def __init__(self, df, constraints_cfg, primary_metric, shapefile_path=None,
                 state_shapefile_path=DEFAULT_STATE_SHP,
                 enforce_state=True, balancer="milp", geo_ctx=None, random_state=42,
                 growth_gamma=1.0, milp_rounds=25, milp_depth=2, milp_time_limit=20,
                 time_budget_s=900, growth="capacitated", soft_state=True, allow_white=False):
        if balancer not in self.BALANCERS:
            raise ValueError(f"balancer must be one of {self.BALANCERS}")
        # V0.14: state toggle OFF = follow state lines softly (band first)
        self.soft_state           = bool(soft_state)
        # V0.15: state toggle ON - white space only when allowed; otherwise
        # territory lines follow state lines (big states split, small states whole)
        self.allow_white          = bool(allow_white)
        if growth not in ("capacitated", "fill"):
            raise ValueError("growth must be 'capacitated' or 'fill'")
        self.growth               = growth
        self.df                   = df.copy()
        self.constraints          = constraints_cfg
        self.primary_metric       = primary_metric
        self.shapefile_path       = shapefile_path
        self.state_shapefile_path = state_shapefile_path
        self.enforce_state        = bool(enforce_state)
        self.balancer             = balancer
        self.geo_ctx              = geo_ctx
        self.random_state         = random_state
        self.growth_gamma         = growth_gamma
        self.milp_rounds          = milp_rounds
        self.milp_depth           = milp_depth
        self.milp_time_limit      = milp_time_limit
        self.time_budget_s        = time_budget_s
        self.plan                 = None
        self.report               = {}
        self.geo_ctx_used         = None

    def _count_violations(self, df):
        violations = 0
        gb = df.groupby("final_territory")
        for m, cfg in self.constraints.items():
            if m not in df.columns or m == "Num_Territories":
                continue
            sums = gb[m].sum()
            if cfg.get("min") is not None: violations += int((sums < cfg["min"]).sum())
            if cfg.get("max") is not None: violations += int((sums > cfg["max"]).sum())
        return violations

    def _snapshot(self, name, labels, zg, V, specs, gcode, comp, w, t0):
        import time as _time
        lab = pd.factorize(labels)[0]
        T = int(lab.max()) + 1
        lo, hi, k = _spec_arrays(specs)
        S = _terr_sums(lab, V, T)
        j = [s["m"] for s in specs].index(self.primary_metric)
        avoid, excl, _, _ = _fragment_stats(lab, zg, comp, w)
        return {
            "stage": name, "territories": T,
            "in_band": int(((S[:, j] >= lo[j]) & (S[:, j] <= hi[j])).sum()),
            "below": int((S[:, j] < lo[j]).sum()), "above": int((S[:, j] > hi[j]).sum()),
            "violation_score": round(float(_terr_scores(S, lo, hi, k).sum()), 4),
            "multi_state": int(pd.Series(zg.state).groupby(lab).nunique().gt(1).sum()),
            "home_state_zip_pct": round(100 * float(np.mean(
                (lambda sc: sc == _home_states(lab, sc, w, T)[lab])(pd.factorize(zg.state)[0]))), 1),
            "avoidable_fragments": int(avoid), "islands": int(excl),
            "seconds": round(_time.time() - t0, 1),
        }

    def _split_merge(self, df, labels, gcode, gnames, specs, plan):
        """Legacy greedy split/merge loop (refine_clusters_multi), run per group."""
        out = labels.copy()
        offset = 0
        cfg_base = {s["m"]: {"min": s["lo"], "max": s["hi"], "hard": s["hard"]} for s in specs}
        cols = ["zip", "latitude", "longitude"] + [s["m"] for s in specs]
        for g in range(int(gcode.max()) + 1):
            idx = np.where(gcode == g)[0]
            ng = int(plan["per_group"].get(str(gnames[g]), 1))
            sub = df.iloc[idx][cols].copy()
            sub["final_territory"] = pd.factorize(labels[idx])[0]
            if ng > 1 and len(sub) > 1:
                cfg_g = dict(cfg_base)
                cfg_g["Num_Territories"] = {"min": ng, "max": ng, "hard": True}
                sub, _, _ = refine_clusters_multi(sub, constraints_cfg=cfg_g,
                                                  primary_metric=self.primary_metric, verbose=False)
            lab = pd.factorize(sub["final_territory"].to_numpy())[0]
            out[idx] = lab + offset
            offset += int(lab.max()) + 1
        return out

    def run(self, phase1_method="dbscan", verbose=True, dbscan_kwargs=None, progress=None):
        import time as _time
        t0 = _time.time()
        say = progress or (lambda frac, msg: None)
        method = "dbscan" if phase1_method in (None, "auto") else str(phase1_method).lower()
        if method not in ("dbscan", "kmeans", "hierarchical", "voronoi", "graph", "milp"):
            raise ValueError(f"Unknown seeding method: {phase1_method}")
        pm = self.primary_metric
        df = self.df.reset_index(drop=True).copy()

        say(0.02, "Loading ZIP adjacency...")
        ctx = self.geo_ctx or load_zip_geo_context(self.shapefile_path, self.state_shapefile_path, verbose=verbose)
        self.geo_ctx_used = ctx
        zg = _ZipGraph(df, ctx)
        self.graph = zg
        n = zg.n
        lat, lon = zg.lat, zg.lon
        df["latitude"], df["longitude"] = lat, lon
        df["state"] = zg.state
        w = np.maximum(df[pm].to_numpy(float), 0.0)
        specs = _metric_specs(self.constraints, df, pm)
        if pm not in [s["m"] for s in specs]:
            raise ValueError(f"Primary metric '{pm}' needs a min/max band in the constraints.")
        pm_spec = next(s for s in specs if s["m"] == pm)

        # V0.15: state toggle on + no white space -> decide which states form
        # territories together, then merge each small state into one node so it
        # can only move as a whole (the engine below is unchanged)
        grouping, full, rep_, keep_, n_contracted = None, None, None, None, 0
        if self.enforce_state:      # V0.16: with or without white space
            say(0.04, "Grouping states (territory lines follow state lines)...")
            nt_ = self.constraints.get("Num_Territories") or {}
            grouping = _state_group_plan(zg, w, pm_spec["lo"], pm_spec["hi"], nt_.get("min"), nt_.get("max"),
                                         allow_white=self.allow_white)
            if grouping is not None:
                full = (df, zg)
                rep_, df, zg = _contract_state_nodes(df, zg, grouping["merge_states"], w)
                n = zg.n
                lat, lon = zg.lat, zg.lon
                w = np.maximum(df[pm].to_numpy(float), 0.0)
                n_contracted = n
                if self.allow_white:
                    # V0.16: white space planned by the grouping is cut out here; the
                    # engine then covers everything that is left (as with it off)
                    wn = _planned_white_nodes(zg, w, grouping, pm_spec["hi"])
                    if len(wn):
                        keep_ = np.setdiff1d(np.arange(n), wn)
                        df = df.iloc[keep_].reset_index(drop=True)
                        zg = _induced_graph(zg, keep_)
                        n = zg.n
                        lat, lon = zg.lat, zg.lon
                        w = np.maximum(df[pm].to_numpy(float), 0.0)
        if grouping is not None:
            gkey = np.array([grouping["group_of_state"][s] for s in zg.state], dtype=object)
        else:
            gkey = zg.state if self.enforce_state else np.full(n, "ALL")
        gcode, gnames = pd.factorize(gkey)
        gnames = np.asarray(gnames)
        comp, C = _label_components(zg.nbrs, n, gcode)
        V = np.column_stack([df[s["m"]].to_numpy(float) for s in specs])
        drive_cfg = self.constraints.get("Max_Drive_KM")
        stages = []

        # A. Plan
        say(0.06, "Planning territory counts...")
        k_of = {g_["name"]: g_["k"] for g_ in grouping["groups"]} if grouping is not None else None
        plan = _plan_territory_counts(w, gcode, gnames, comp, pm_spec["lo"], pm_spec["hi"],
                                      self.constraints.get("Num_Territories"), self.enforce_state, pm,
                                      allow_white=self.allow_white,
                                      fixed_counts=[k_of[str(g_)] for g_ in gnames] if k_of else None)
        if grouping is not None:
            plan["notes"] = grouping["notes"] + plan["notes"]
            plan["state_groups"] = grouping["groups"]
            if self.allow_white:
                # V0.16: white space where the plan leaves it (whole states with no
                # territory, remote ZIPs beyond a group's band max)
                plan["white_mode"] = True
                plan["white_groups"] = list(grouping["white_states"])
        self.plan = plan
        if verbose:
            print(f"Plan: {plan['T']} territories across {len(plan['per_group'])} group(s)")
            for note in plan["notes"]:
                print("  note:", note)

        # B + C. Seed, then grow contiguously (or nearest-seed clusters for split/merge)
        say(0.12, f"Seeding territories ({method})...")
        labels = np.full(n, -1, dtype=np.int64)
        order = np.argsort(comp, kind="stable")
        cb = np.searchsorted(comp[order], np.arange(C + 1))
        next_t = 0
        n_seeds = 0

        def comp_nodes(c_):
            return order[cb[c_]:cb[c_ + 1]]

        # land masses without their own territory: anchor each to the nearest
        # seeded land mass in its group; the capacitated LP balances them in
        island_comps = [c for c in range(C) if int(plan["alloc"].get(c, 0)) == 0]
        host_of = defaultdict(list)
        if self.growth == "capacitated" and self.balancer != "greedy_split_merge" and island_comps:
            seeded_mask = np.isin(comp, [c for c in range(C) if int(plan["alloc"].get(c, 0)) > 0])
            isl_by_g = defaultdict(list)
            for c in island_comps:
                isl_by_g[int(gcode[comp_nodes(c)[0]])].append(c)
            for g, cs_ in isl_by_g.items():
                cand = np.where(seeded_mask & (gcode == g))[0]
                if len(cand) == 0:
                    continue
                tree = KDTree(np.c_[lat[cand], lon[cand]])
                for c in cs_:
                    mem = comp_nodes(c)
                    dd, ii = tree.query(np.c_[lat[mem], lon[mem]], k=1)
                    anchor = int(cand[ii[int(np.argmin(dd[:, 0])), 0]])
                    host_of[int(comp[anchor])].append((c, anchor))

        # V0.16: with state groups the white space is already cut out - cover the rest
        white_mode = bool(plan.get("white_mode")) and grouping is None
        soft_state = (not self.enforce_state) and self.soft_state
        WHITE = -2
        for c in range(C):
            k = int(plan["alloc"].get(c, 0))
            nodes = comp_nodes(c)
            if k == 0:
                continue
            seeds = _seed_nodes(df, nodes, k, w, lat, lon, method, pm, zg, dbscan_kwargs, self.random_state)
            n_seeds += len(seeds)
            if self.balancer == "greedy_split_merge":
                tree = KDTree(np.c_[lat[seeds], lon[seeds]])
                _, idx = tree.query(np.c_[lat[nodes], lon[nodes]], k=1)
                labels[nodes] = next_t + idx.ravel()
            else:
                grown = None
                if self.growth == "capacitated":
                    virt = host_of.get(c, [])
                    res = _capacitated_contiguous(
                        zg, nodes, seeds, V, specs, pm, lat, lon,
                        virtual=[(V[comp_nodes(ic)].sum(axis=0), anc) for ic, anc in virt],
                        allow_white=white_mode, soft_state=soft_state)
                    if res is not None:
                        grown, vlab = res
                        for (ic, _), t in zip(virt, vlab):
                            labels[comp_nodes(ic)] = WHITE if int(t) >= len(seeds) else next_t + int(t)
                if grown is None:
                    grown = _grow_contiguous(zg, nodes, seeds, w, lat, lon, gamma=self.growth_gamma)
                for v, t in grown.items():
                    labels[v] = WHITE if t >= len(seeds) else next_t + t
            next_t += len(seeds)
        leftover = [c for c in island_comps if (labels[comp_nodes(c)] == -1).any()]
        if white_mode:
            for c in leftover:                       # incl. states with no territory at all
                mem = comp_nodes(c)
                labels[mem[labels[mem] == -1]] = WHITE
        else:
            labels = _attach_islands(labels, leftover, comp, gcode, lat, lon)
        if (labels == -1).any():                     # safety net: nearest assigned ZIP
            miss = np.where(labels == -1)[0]
            have = np.where(labels >= 0)[0]
            _, idx = KDTree(np.c_[lat[have], lon[have]]).query(np.c_[lat[miss], lon[miss]], k=1)
            labels[miss] = labels[have[idx.ravel()]]

        # white space takes no part in balancing: work on the covered ZIPs only
        if white_mode and (labels == WHITE).any():
            widx = np.where(labels >= 0)[0]
            df_w = df.iloc[widx].reset_index(drop=True)
            zg_w = _induced_graph(zg, widx)
            V_w, w_w, gcode_w = V[widx], w[widx], gcode[widx]
            comp_w, _ = _label_components(zg_w.nbrs, zg_w.n, gcode_w)
            lab_w = pd.factorize(labels[widx])[0].astype(np.int64)
        else:
            widx = np.arange(n)
            df_w, zg_w, V_w, w_w, gcode_w, comp_w, lab_w = df, zg, V, w, gcode, comp, labels
        if self.balancer != "greedy_split_merge":
            lab_w, _ = _repair_contiguity(lab_w, zg_w, gcode_w, comp_w, w_w)
        stages.append(self._snapshot(
            ("C capacitated assignment + graph fill" if self.growth == "capacitated" else "C fill-first growth")
            if self.balancer != "greedy_split_merge" else "B seed clusters",
            lab_w, zg_w, V_w, specs, gcode_w, comp_w, w_w, t0))

        # D. Balance
        say(0.35, {"milp": "Balancing: iterative MILP boundary trading...",
                   "greedy": "Balancing: greedy boundary swaps...",
                   "greedy_split_merge": "Balancing: greedy split/merge loop...",
                   "none": "Skipping balancing..."}[self.balancer])
        deadline = t0 + self.time_budget_s
        mlog = []
        if self.balancer == "milp":
            lab_w = _milp_balance(lab_w, zg_w, V_w, specs, gcode_w, comp_w, w_w, drive_cfg,
                                  rounds=self.milp_rounds, depth=self.milp_depth,
                                  time_limit=self.milp_time_limit, log=mlog, deadline=deadline)
        elif self.balancer == "greedy":
            lab_w = _greedy_swap_balance(lab_w, zg_w, V_w, specs, gcode_w, w_w, drive_cfg, deadline=deadline)
        elif self.balancer == "greedy_split_merge":
            lab_w = self._split_merge(df_w, lab_w, gcode_w, gnames, specs, plan)
            stages.append(self._snapshot("D1 split/merge loop", lab_w, zg_w, V_w, specs, gcode_w, comp_w, w_w, t0))
            lab_w, _ = _repair_contiguity(lab_w, zg_w, gcode_w, comp_w, w_w)
            stages.append(self._snapshot("D2 contiguity repair", lab_w, zg_w, V_w, specs, gcode_w, comp_w, w_w, t0))
            lab_w = _greedy_swap_balance(lab_w, zg_w, V_w, specs, gcode_w, w_w, drive_cfg, deadline=deadline)
        if self.balancer != "none":
            stages.append(self._snapshot(f"D balance ({self.balancer})", lab_w, zg_w, V_w, specs, gcode_w, comp_w, w_w, t0))

        # D3. State toggle off: follow state lines wherever no band gets worse
        if soft_state and self.balancer != "none":
            say(0.7, "Following state lines where balance allows...")
            lab_w, n_tidy = _state_tidy(lab_w, zg_w, V_w, specs, gcode_w, comp_w, w_w, deadline=deadline + 300)
            stages.append(self._snapshot("D3 follow state lines (soft)", lab_w, zg_w, V_w, specs, gcode_w, comp_w, w_w, t0))

        # E. Final repair (safety net) + compact ids
        say(0.8, "Final contiguity check...")
        lab_w, repaired = _repair_contiguity(lab_w, zg_w, gcode_w, comp_w, w_w)
        lab_w = pd.factorize(lab_w)[0]
        stages.append(self._snapshot("E final repair", lab_w, zg_w, V_w, specs, gcode_w, comp_w, w_w, t0))
        if verbose:
            for s in stages:
                print(f"  {s['stage']:<32} T={s['territories']:<4} in-band={s['in_band']:<4} "
                      f"score={s['violation_score']:<10} multi-state={s['multi_state']:<3} "
                      f"fragments={s['avoidable_fragments']:<3} {s['seconds']}s")

        labels_out = np.full(n, -1, dtype=np.int64)
        labels_out[widx] = lab_w
        if full is not None:
            # back from merged states to every ZIP
            if keep_ is not None:
                lab_c = np.full(n_contracted, -1, dtype=np.int64)
                lab_c[keep_] = labels_out
                labels_out = lab_c
            labels_out = labels_out[rep_]
            df, zg = full
            self.graph = zg
            g_full = np.array([grouping["group_of_state"][s] for s in zg.state], dtype=object)
            gc_full = pd.factorize(g_full)[0]
            comp_full, _ = _label_components(zg.nbrs, zg.n, gc_full)
            V_full = np.column_stack([df[s["m"]].to_numpy(float) for s in specs])
            w_full = np.maximum(df[pm].to_numpy(float), 0.0)
            cov = np.where(labels_out >= 0)[0]
            if len(cov) == zg.n:
                stages.append(self._snapshot("F every ZIP (states expanded)", labels_out, zg, V_full, specs,
                                             gc_full, comp_full, w_full, t0))
            elif len(cov):
                zc_ = _induced_graph(zg, cov)
                cc_, _ = _label_components(zc_.nbrs, zc_.n, gc_full[cov])
                stages.append(self._snapshot("F every covered ZIP (states expanded)", labels_out[cov], zc_,
                                             V_full[cov], specs, gc_full[cov], cc_, w_full[cov], t0))
        df["final_territory"] = labels_out.astype(int)
        df["white_space"] = labels_out < 0
        self.report = {"plan": plan, "stages": stages, "milp_log": mlog, "seed_method": method,
                       "balancer": self.balancer, "seeds": n_seeds, "white_mode": bool(plan.get("white_mode")),
                       "soft_state": soft_state, "runtime_s": round(_time.time() - t0, 1),
                       "grouped": grouping is not None,
                       "state_groups": grouping["groups"] if grouping is not None else None,
                       "state_group_check": ({"small_states": grouping["small_states"],
                                              "predicted_out": grouping["predicted_out"]}
                                             if grouping is not None else None)}
        return df


# =========================================================
# 10B. BOUNDARY-SWAP REFINEMENT ENGINE
# =========================================================

def boundary_swap_refine(
    df: pd.DataFrame,
    constraints_cfg: dict,
    primary_metric: str = "Calls_KL",
    shapefile_path: str = None,
    max_iterations: int = 500,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Iterative boundary-swap refinement: the final polishing step.

    For each territory violating a constraint, examine every ZIP on its
    geographic border. Compute: "if this ZIP moves to its neighboring
    territory, does the total violation score improve?" Execute the best
    swap. Repeat until no beneficial swap exists or max_iterations hit.

    Properties:
      - Contiguity-preserving: only border ZIPs move, territories stay connected
      - Handles cascading effects: multiple passes catch chain reactions
      - No PuLP dependency: pure numpy/pandas arithmetic
      - Fast: each iteration evaluates ~100-500 border ZIPs, picks one to move
    """
    if nx is None:
        if verbose:
            print("  ⚠ networkx not installed — skipping boundary swap.")
        return df

    df = df.copy()
    df["zip"] = df["zip"].astype(str).str.zfill(5)

    # ── Build ZIP adjacency graph ─────────────────────────
    zip_adj = _build_zip_adjacency(df, shapefile_path)

    # ── State lockdown: build ZIP→state and territory→dominant_state maps ──
    zip_state = {}
    if "state" in df.columns:
        zip_state = df.set_index("zip")["state"].dropna().to_dict()
    elif "state_fips" in df.columns:
        zip_state = df.set_index("zip")["state_fips"].dropna().to_dict()
    # Territory dominant state: the state that holds the majority of ZIPs
    terr_dominant_state = {}
    if zip_state:
        for tid, grp in df.groupby("final_territory"):
            states_in_terr = grp["zip"].map(zip_state).dropna()
            if len(states_in_terr) > 0:
                terr_dominant_state[tid] = states_in_terr.value_counts().idxmax()
    state_lockdown_active = len(terr_dominant_state) > 0
    if verbose and state_lockdown_active:
        print(f"  State lockdown ACTIVE: {len(terr_dominant_state)} territories with dominant state assignments")

    def _compute_violation_score(df_in):
        """Total violation magnitude across all constrained metrics."""
        score = 0.0
        gb = df_in.groupby("final_territory")
        for m, cfg in constraints_cfg.items():
            if m not in df_in.columns or m == "Num_Territories":
                continue
            sums = gb[m].sum()
            lo, hi = cfg.get("min"), cfg.get("max")
            if lo is not None:
                under = sums[sums < lo]
                score += (lo - under).sum()  # magnitude below min
            if hi is not None:
                over = sums[sums > hi]
                score += (over - hi).sum()   # magnitude above max
        return float(score)

    def _count_violations(df_in):
        count = 0
        gb = df_in.groupby("final_territory")
        for m, cfg in constraints_cfg.items():
            if m not in df_in.columns or m == "Num_Territories":
                continue
            sums = gb[m].sum()
            if cfg.get("min") is not None: count += int((sums < cfg["min"]).sum())
            if cfg.get("max") is not None: count += int((sums > cfg["max"]).sum())
        return count

    initial_violations = _count_violations(df)
    if initial_violations == 0:
        if verbose:
            print("  ✅ Zero violations — no boundary swaps needed.")
        return df

    current_score = _compute_violation_score(df)
    if verbose:
        print(f"\n{'='*50}")
        print(f"BOUNDARY SWAP REFINEMENT")
        print(f"{'='*50}")
        print(f"  Starting: {initial_violations} violations, score={current_score:.1f}")

    # ── Pre-compute territory sums for fast delta evaluation ──
    terr_by_zip = df.set_index("zip")["final_territory"].to_dict()
    metric_cols = [m for m in constraints_cfg if m in df.columns and m != "Num_Territories"]
    zip_metrics = df.set_index("zip")[metric_cols].to_dict("index")  # {zip: {metric: val}}

    # Territory-level sums: {tid: {metric: sum}}
    terr_sums = {}
    for tid, grp in df.groupby("final_territory"):
        terr_sums[tid] = {m: float(grp[m].sum()) for m in metric_cols}

    # Territory-level ZIP counts (for contiguity check)
    terr_zip_counts = df.groupby("final_territory")["zip"].count().to_dict()

    swaps_made = 0
    for iteration in range(max_iterations):
        # ── Find all border ZIPs and their candidate moves ──
        best_delta = 0.0
        best_zip   = None
        best_from  = None
        best_to    = None

        # Identify violating territories to focus the search
        violating_tids = set()
        for m, cfg in constraints_cfg.items():
            if m not in terr_sums.get(list(terr_sums.keys())[0] if terr_sums else -1, {}):
                continue
            lo, hi = cfg.get("min"), cfg.get("max")
            for tid, sums in terr_sums.items():
                val = sums.get(m, 0)
                if (lo is not None and val < lo) or (hi is not None and val > hi):
                    violating_tids.add(tid)

        if not violating_tids:
            break

        # Only examine ZIPs in or adjacent to violating territories
        candidate_zips = set()
        for tid in violating_tids:
            tid_zips = set(df.loc[df["final_territory"] == tid, "zip"])
            candidate_zips |= tid_zips
            # Also include neighbor territory border ZIPs
            for z in tid_zips:
                if z in zip_adj:
                    for nbr_z in zip_adj.neighbors(z):
                        candidate_zips.add(nbr_z)

        for z in candidate_zips:
            if z not in zip_adj or z not in terr_by_zip:
                continue

            from_tid = terr_by_zip[z]

            # Don't orphan a territory (must keep at least 2 ZIPs)
            if terr_zip_counts.get(from_tid, 0) <= 2:
                continue

            z_metrics = zip_metrics.get(z, {})

            # Find neighboring territories this ZIP could move to
            neighbor_tids = set()
            for nbr_z in zip_adj.neighbors(z):
                nbr_tid = terr_by_zip.get(nbr_z)
                if nbr_tid is not None and nbr_tid != from_tid:
                    neighbor_tids.add(nbr_tid)

            if not neighbor_tids:
                continue

            # Evaluate each candidate move
            for to_tid in neighbor_tids:
                # ── STATE LOCKDOWN: reject cross-state swaps ──
                if state_lockdown_active:
                    z_state = zip_state.get(z)
                    to_state = terr_dominant_state.get(to_tid)
                    if z_state and to_state and z_state != to_state:
                        continue  # ZIP's state doesn't match target territory's dominant state

                # Compute delta: how does moving z from from_tid to to_tid
                # change the total violation score?
                delta = 0.0
                for m, cfg in constraints_cfg.items():
                    if m not in z_metrics or m == "Num_Territories":
                        continue
                    lo, hi = cfg.get("min"), cfg.get("max")
                    z_val = z_metrics.get(m, 0)

                    # from_tid loses z_val
                    old_from = terr_sums.get(from_tid, {}).get(m, 0)
                    new_from = old_from - z_val
                    # to_tid gains z_val
                    old_to = terr_sums.get(to_tid, {}).get(m, 0)
                    new_to = old_to + z_val

                    # Violation before
                    viol_before = 0.0
                    if lo is not None:
                        if old_from < lo: viol_before += (lo - old_from)
                        if old_to < lo:   viol_before += (lo - old_to)
                    if hi is not None:
                        if old_from > hi: viol_before += (old_from - hi)
                        if old_to > hi:   viol_before += (old_to - hi)

                    # Violation after
                    viol_after = 0.0
                    if lo is not None:
                        if new_from < lo: viol_after += (lo - new_from)
                        if new_to < lo:   viol_after += (lo - new_to)
                    if hi is not None:
                        if new_from > hi: viol_after += (new_from - hi)
                        if new_to > hi:   viol_after += (new_to - hi)

                    delta += (viol_before - viol_after)  # positive = improvement

                if delta > best_delta:
                    best_delta = delta
                    best_zip   = z
                    best_from  = from_tid
                    best_to    = to_tid

        # ── Execute the best swap ──────────────────────────
        if best_delta <= 0 or best_zip is None:
            if verbose:
                print(f"  Iteration {iteration+1}: no beneficial swap found — converged.")
            break

        # Move the ZIP
        df.loc[df["zip"] == best_zip, "final_territory"] = best_to
        terr_by_zip[best_zip] = best_to

        # Update territory sums incrementally
        z_met = zip_metrics.get(best_zip, {})
        for m in metric_cols:
            v = z_met.get(m, 0)
            if best_from in terr_sums:
                terr_sums[best_from][m] = terr_sums[best_from].get(m, 0) - v
            if best_to in terr_sums:
                terr_sums[best_to][m] = terr_sums[best_to].get(m, 0) + v

        # Update ZIP counts
        terr_zip_counts[best_from] = terr_zip_counts.get(best_from, 1) - 1
        terr_zip_counts[best_to]   = terr_zip_counts.get(best_to, 0) + 1

        swaps_made += 1
        current_score -= best_delta

        if verbose and (swaps_made <= 5 or swaps_made % 25 == 0):
            v_now = _count_violations(df)
            print(f"  Swap {swaps_made}: ZIP {best_zip} T{best_from}→T{best_to} "
                  f"(delta={best_delta:.1f}, violations={v_now}, score={current_score:.1f})")

    # ── Final report ──────────────────────────────────────
    df["final_territory"] = df["final_territory"].fillna(-1).astype(int)
    final_violations = _count_violations(df)
    if verbose:
        print(f"\n  Boundary swap complete: {swaps_made} swaps in {min(iteration+1, max_iterations)} iterations")
        print(f"  Violations: {initial_violations} → {final_violations}")
        if final_violations < initial_violations:
            print(f"  ✅ Reduced by {initial_violations - final_violations}")
        elif final_violations == initial_violations:
            print(f"  → No reduction achieved (constraints may be geographically infeasible)")

    return df


# =========================================================
# 10B. VORONOI OPTIMIZER  (from Operative_code)
# =========================================================

class VoronoiOptimizer:
    def __init__(self, df, constraints_cfg, primary_metric):
        self.df = df.copy()
        self.constraints = constraints_cfg
        self.primary_metric = primary_metric

    def calculate_constraint_violations(self, df):
        violations = 0
        gb = df.groupby("final_territory")
        for metric, cfg in self.constraints.items():
            if metric not in df.columns or metric == "Num_Territories":
                continue
            sums = gb[metric].sum()
            if cfg.get("min") is not None: violations += (sums < cfg["min"]).sum()
            if cfg.get("max") is not None: violations += (sums > cfg["max"]).sum()
        return violations

    def optimize(self, max_iterations=20):
        if not SCIPY_AVAILABLE:
            raise ImportError("scipy not installed.")
        pm_cfg = self.constraints.get(self.primary_metric, {})
        total  = self.df[self.primary_metric].sum() if self.primary_metric in self.df.columns else len(self.df)
        avg    = (pm_cfg.get("min", 0) + pm_cfg.get("max", float("inf"))) / 2
        k      = max(2, min(int(total / avg) if avg > 0 else 20, 100))
        coords = self.df[["latitude", "longitude"]].values
        if self.primary_metric in self.df.columns:
            w = self.df[self.primary_metric].values
            w_sum = w.sum()
            if w_sum > 0:
                w = w / w_sum
                seed_idx = np.random.choice(len(self.df), size=min(k, len(self.df)), replace=False, p=w)
            else:
                seed_idx = np.random.choice(len(self.df), size=min(k, len(self.df)), replace=False)
        else:
            seed_idx = np.random.choice(len(self.df), size=min(k, len(self.df)), replace=False)
        seeds = coords[seed_idx]
        old_seeds = seeds.copy()
        for it in range(max_iterations):
            kdtree = KDTree(seeds)
            _, labels = kdtree.query(coords)
            new_seeds = []
            for t in range(k):
                mask = labels.flatten() == t
                if not mask.any():
                    new_seeds.append(seeds[t])
                    continue
                if self.primary_metric in self.df.columns:
                    wt = self.df.loc[mask, self.primary_metric].values
                    ws = wt.sum()
                    if ws > 0:
                        new_seeds.append([
                            np.average(self.df.loc[mask, "latitude"].values, weights=wt),
                            np.average(self.df.loc[mask, "longitude"].values, weights=wt),
                        ])
                        continue
                new_seeds.append([
                    self.df.loc[mask, "latitude"].mean(),
                    self.df.loc[mask, "longitude"].mean(),
                ])
            seeds = np.array(new_seeds)
            if it > 0 and np.sqrt(((seeds - old_seeds) ** 2).sum(axis=1)).mean() < 0.01:
                break
            old_seeds = seeds.copy()
        result = self.df.copy()
        result["final_territory"] = labels.flatten()
        return result, self.calculate_constraint_violations(result)


# =========================================================
# 10C. ENFORCE NUM_TERRITORIES  (from Operative_code)
# =========================================================

def enforce_num_territories(
    df: pd.DataFrame,
    constraints_cfg: dict,
    primary_metric: str = "Calls_KL",
    verbose: bool = True,
) -> pd.DataFrame:
    nt_cfg = constraints_cfg.get("Num_Territories")
    if nt_cfg is None:
        return df
    nt_min = nt_cfg.get("min")
    nt_max = nt_cfg.get("max")
    if nt_min is None and nt_max is None:
        return df
    nt_min = int(nt_min) if nt_min is not None else None
    nt_max = int(nt_max) if nt_max is not None else None
    df = df.copy()
    next_tid = int(df["final_territory"].max()) + 1
    for iteration in range(500):
        T = int(df["final_territory"].nunique())
        if (nt_min is None or T >= nt_min) and (nt_max is None or T <= nt_max):
            break
        if nt_max is not None and T > nt_max:
            gb = df.groupby("final_territory").agg(
                total_primary=(primary_metric, "sum"),
                lat=("latitude", "mean"), lon=("longitude", "mean"),
            ).reset_index().sort_values("total_primary", ascending=True)
            centers = gb[["lat", "lon"]].values
            nn = NearestNeighbors(n_neighbors=min(len(centers), 10), algorithm="ball_tree")
            nn.fit(centers)
            merged = False
            for _, row in gb.iterrows():
                tid = int(row["final_territory"])
                row_pos = int(np.where(gb["final_territory"].values == tid)[0][0])
                _, nbrs = nn.kneighbors([centers[row_pos]])
                target = None
                for nb_pos in nbrs[0]:
                    cand = int(gb.iloc[nb_pos]["final_territory"])
                    if cand != tid:
                        target = cand
                        break
                if target is None:
                    continue
                df.loc[df["final_territory"] == tid, "final_territory"] = target
                merged = True
                break
            if not merged:
                break
        elif nt_min is not None and T < nt_min:
            gb = (
                df.groupby("final_territory")[primary_metric]
                .sum().reset_index(name="total_primary")
                .sort_values("total_primary", ascending=False)
            )
            split_done = False
            for _, row in gb.iterrows():
                tid = int(row["final_territory"])
                block = df[df["final_territory"] == tid]
                if len(block) < 2:
                    continue
                km = KMeans(n_clusters=2, random_state=42, n_init=10)
                lbls = km.fit_predict(block[["latitude", "longitude"]].values)
                df.loc[block.index[lbls == 0], "final_territory"] = tid
                df.loc[block.index[lbls == 1], "final_territory"] = next_tid
                next_tid += 1
                split_done = True
                break
            if not split_done:
                break
    df["final_territory"] = df["final_territory"].fillna(-1).astype(int)
    return df


# =========================================================
# 10D. REBALANCE STATE-SPLIT TERRITORIES  (from Operative_code)
# =========================================================

def rebalance_state_split_territories(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    constraints_cfg: dict,
    primary_metric: str = "Calls_KL",
    milp_time_limit: int = 30,
    verbose: bool = True,
) -> pd.DataFrame:
    if not PULP_AVAILABLE:
        return df_after
    df_result = df_after.copy()
    tids_before = set(df_before["final_territory"].unique())
    tids_after  = set(df_after["final_territory"].unique())
    new_tids = tids_after - tids_before
    if not new_tids:
        return df_result
    zip_to_old = df_before.set_index("zip")["final_territory"].to_dict()
    processed_groups = set()
    for new_tid in new_tids:
        new_zips = set(df_result.loc[df_result["final_territory"] == new_tid, "zip"])
        orig_tids = {zip_to_old[z] for z in new_zips if z in zip_to_old}
        for orig_tid in orig_tids:
            if orig_tid in processed_groups:
                continue
            processed_groups.add(orig_tid)
            orig_zips = set(df_before.loc[df_before["final_territory"] == orig_tid, "zip"])
            current_sub = df_result[df_result["zip"].isin(orig_zips)].copy()
            sub_tids = set(current_sub["final_territory"].unique())
            if len(sub_tids) <= 1:
                continue

            # ── STATE LOCKDOWN: run separate MILP per state group ──
            # After state splitting, each sub_tid should be single-state.
            # Group sub-territories by state and run MILP within each state.
            has_state = "state" in current_sub.columns and current_sub["state"].notna().any()
            if has_state:
                state_groups = current_sub.groupby("state")["final_territory"].apply(
                    lambda x: set(x.unique())
                ).to_dict()
            else:
                # No state column: treat all as one group
                state_groups = {"_all": sub_tids}

            for st_key, st_tids in state_groups.items():
                if len(st_tids) <= 1:
                    continue
                state_sub = current_sub[current_sub["final_territory"].isin(st_tids)].copy()
                k_local = len(st_tids)
                if len(state_sub) < 4:
                    continue
                try:
                    opt = MILPOptimizer(state_sub, constraints_cfg, primary_metric)
                    rebalanced, viol = opt.optimize(max_territories=k_local, time_limit=milp_time_limit)
                    st_tids_sorted = sorted(st_tids)
                    label_map = {i: st_tids_sorted[i] for i in range(min(len(st_tids_sorted), k_local))}
                    rebalanced["final_territory"] = (
                        rebalanced["final_territory"]
                        .map(label_map).fillna(orig_tid).astype(int)
                    )
                    # Use dict mapping to avoid pandas index-alignment NaN issue
                    zip_terr_map = dict(zip(rebalanced["zip"], rebalanced["final_territory"]))
                    state_zips = set(state_sub["zip"])
                    mask = df_result["zip"].isin(state_zips)
                    df_result.loc[mask, "final_territory"] = (
                        df_result.loc[mask, "zip"].map(zip_terr_map)
                        .fillna(df_result.loc[mask, "final_territory"])
                        .astype(int)
                    )
                except Exception:
                    continue
    return df_result


# =========================================================
# 10E. MAX DRIVING DISTANCE  (from Operative_code)
# =========================================================

def compute_max_drive_km_per_territory(
    df, max_bbox_deg=6.0, buffer_km=20.0, use_dijkstra=True,
    cache_size=100000, optimize_graph=True,
):
    try:
        import osmnx as ox
    except ImportError:
        return None
    lat_min, lat_max = df["latitude"].min(), df["latitude"].max()
    lon_min, lon_max = df["longitude"].min(), df["longitude"].max()
    if abs(lat_max - lat_min) > max_bbox_deg or abs(lon_max - lon_min) > max_bbox_deg:
        return None
    lat_pad = buffer_km / 111.0
    lon_pad = buffer_km / (85.0 * np.cos(np.radians((lat_min + lat_max) / 2)))
    north, south = lat_max + lat_pad, lat_min - lat_pad
    east,  west  = lon_max + lon_pad, lon_min - lon_pad
    try:
        try:
            # osmnx >= 2.0 takes one (left, bottom, right, top) tuple
            G = ox.graph_from_bbox((west, south, east, north), network_type="drive")
        except TypeError:
            G = ox.graph_from_bbox(north, south, east, west, network_type="drive")   # osmnx < 2.0
        if optimize_graph:
            G = ox.simplify_graph(G)
        if not nx.is_strongly_connected(G):
            G = G.to_undirected()
    except Exception:
        return None
    xs = df["longitude"].values
    ys = df["latitude"].values
    try:
        nodes = ox.distance.nearest_nodes(G, xs, ys)
    except AttributeError:
        nodes = ox.nearest_nodes(G, xs, ys)
    df_local = df.copy()
    df_local["osm_node"] = nodes

    def haversine(lat1, lon1, lat2, lon2):
        R = 6371.0
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        a = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
        return 2 * R * asin(sqrt(a))

    distance_cache = {}
    if use_dijkstra:
        centers = df_local.groupby("final_territory").agg(
            latitude=("latitude", "mean"), longitude=("longitude", "mean"),
            osm_node=("osm_node", "first"),
        ).reset_index()
        for _, crow in centers.iterrows():
            cn = crow["osm_node"]
            if cn not in G:
                continue
            try:
                distance_cache[cn] = nx.single_source_dijkstra_path_length(
                    G, cn, weight="length", cutoff=500000
                )
            except Exception:
                distance_cache[cn] = {}

    @lru_cache(maxsize=cache_size)
    def road_dist(u, v):
        try:
            if u in distance_cache and v in distance_cache[u]:
                return distance_cache[u][v] / 1000.0
            return nx.shortest_path_length(G, u, v, weight="length") / 1000.0
        except Exception:
            return float("inf")

    center_coords = df_local.groupby("final_territory")[["latitude", "longitude"]].mean().to_dict("index")
    # V0.12 fix: road distances are measured from the node nearest the
    # territory centre (earlier versions used the territory's first ZIP).
    _ct = list(center_coords.keys())
    try:
        _cn = ox.distance.nearest_nodes(G, [center_coords[t]["longitude"] for t in _ct],
                                        [center_coords[t]["latitude"] for t in _ct])
    except AttributeError:
        _cn = ox.nearest_nodes(G, [center_coords[t]["longitude"] for t in _ct],
                               [center_coords[t]["latitude"] for t in _ct])
    center_nodes = dict(zip(_ct, _cn))
    for cn in set(center_nodes.values()):
        if cn in G and cn not in distance_cache:
            try:
                distance_cache[cn] = nx.single_source_dijkstra_path_length(G, cn, weight="length", cutoff=500000)
            except Exception:
                distance_cache[cn] = {}
    max_drive = {}
    for tid, block in df_local.groupby("final_territory"):
        cn = center_nodes.get(tid)
        cc = center_coords.get(tid)
        if cn is None or cc is None:
            continue
        dists = []
        for _, row in block.iterrows():
            nd = row["osm_node"]
            if nd is None:
                dists.append(haversine(row["latitude"], row["longitude"], cc["latitude"], cc["longitude"]))
            else:
                d = road_dist(cn, nd)
                dists.append(d if np.isfinite(d) else haversine(row["latitude"], row["longitude"], cc["latitude"], cc["longitude"]))
        if dists:
            max_drive[tid] = max(dists)
    if not max_drive:
        return None
    s = pd.Series(max_drive, name="Max_Drive_KM")
    s.index.name = "final_territory"
    return s


# =========================================================
# 10F. V0.12 GEO CONTEXT CACHE  (ZIP adjacency + ZIP -> state)
# =========================================================
# The ZCTA shapefile is ~850 MB and earlier versions read it 5-6 times per
# optimizer run. V0.12 streams it ONCE in 2-degree spatial tiles (low memory),
# builds the ZIP adjacency (polygons that touch/intersect - same rule as
# enforce_contiguity) and the ZIP -> state lookup (polygon centroid within the
# state - same rule as attach_state_to_df), and caches both beside the
# shapefile as <name>.geoctx.npz (~1 MB). It rebuilds itself if either
# shapefile changes.

_GEO_CTX_MEMO: Dict[Tuple[str, str], dict] = {}
_DRIVE_CIRCUITY = 1.3   # road km ~= straight-line km x 1.3 (typical US circuity)


def _file_signature(path: str) -> str:
    s = os.stat(path)
    return f"{s.st_size}-{int(s.st_mtime)}"


def _hav_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _build_zip_geo_context(shapefile_path, state_shapefile_path, tile_deg=2.0, verbose=True):
    import pyogrio
    import shapely
    from collections import defaultdict

    fids, bounds = pyogrio.read_bounds(shapefile_path)
    xmin, ymin, xmax, ymax = bounds
    n = len(fids)
    tiles = defaultdict(list)
    wide = []
    for k in range(n):
        if xmax[k] - xmin[k] > 30.0:            # crosses the antimeridian (Aleutians)
            wide.append(k)
            continue
        for tx in range(int(np.floor(xmin[k] / tile_deg)), int(np.floor(xmax[k] / tile_deg)) + 1):
            for ty in range(int(np.floor(ymin[k] / tile_deg)), int(np.floor(ymax[k] / tile_deg)) + 1):
                tiles[(tx, ty)].append(k)
    for k in wide:
        for (tx, ty) in [key for key in tiles.keys() if key[0] != "wide"]:
            x0, y0 = tx * tile_deg, ty * tile_deg
            if xmin[k] <= x0 + tile_deg and xmax[k] >= x0 and ymin[k] <= y0 + tile_deg and ymax[k] >= y0:
                tiles[(tx, ty)].append(k)
        tiles[("wide", k)].append(k)            # guarantee it is read at least once

    zips = np.array([""] * n, dtype="<U5")
    cx = np.full(n, np.nan)
    cy = np.full(n, np.nan)
    pair_keys = []
    tile_list = list(tiles.values())
    for t_i, members in enumerate(tile_list):
        mem = np.array(sorted(set(members)), dtype=np.int64)
        fid_list = [int(fids[m]) for m in mem]
        gdf = pyogrio.read_dataframe(shapefile_path, fids=fid_list, columns=["ZCTA5CE10"], fid_as_index=True)
        gdf = gdf.loc[fid_list]
        geoms = np.asarray(gdf.geometry.values, dtype=object)
        new = zips[mem] == ""
        if new.any():
            codes = gdf["ZCTA5CE10"].astype(str).str.zfill(5).to_numpy()
            zips[mem[new]] = codes[new]
            cen = shapely.centroid(geoms[new])
            cx[mem[new]] = shapely.get_x(cen)
            cy[mem[new]] = shapely.get_y(cen)
        if len(mem) > 1:
            tree = shapely.STRtree(geoms)
            a, b = tree.query(geoms, predicate="intersects")
            keep = a < b
            ga, gb = mem[a[keep]], mem[b[keep]]
            pair_keys.append(np.minimum(ga, gb) * n + np.maximum(ga, gb))
        if verbose and t_i % 100 == 0:
            print(f"  geo cache: tile {t_i + 1}/{len(tile_list)}")
    keys = np.unique(np.concatenate(pair_keys)) if pair_keys else np.zeros(0, dtype=np.int64)
    edges = np.stack([keys // n, keys % n], axis=1).astype(np.int32)

    st_gdf = pyogrio.read_dataframe(state_shapefile_path, columns=["STUSPS"])
    z_crs = pyogrio.read_info(shapefile_path).get("crs")
    if st_gdf.crs is not None and z_crs:
        from pyproj import CRS
        if not st_gdf.crs.equals(CRS.from_user_input(z_crs)):
            st_gdf = st_gdf.to_crs(z_crs)
    sgeoms = np.asarray(st_gdf.geometry.values, dtype=object)
    scodes = st_gdf["STUSPS"].astype(str).to_numpy()
    pts = shapely.points(cx, cy)
    stree = shapely.STRtree(sgeoms)
    pi, si = stree.query(pts, predicate="within")
    state = np.array([""] * n, dtype="<U2")
    state[pi] = scodes[si]
    miss = np.where((state == "") & np.isfinite(cx))[0]
    if len(miss):
        mi, ms_ = stree.query_nearest(pts[miss])
        state[miss[mi]] = scodes[ms_]
    return {"zips": zips, "edges": edges, "state": state, "cx": cx, "cy": cy}


def _cache_paths(shapefile_path, suffix):
    """Where a cache for this shapefile may live: beside it, or (read-only
    hosts) in the temp folder."""
    import tempfile
    stem = os.path.splitext(os.path.basename(shapefile_path))[0] + suffix
    return [os.path.splitext(shapefile_path)[0] + suffix,
            os.path.join(tempfile.gettempdir(), "territory_cache", stem)]


def _save_cache(paths, writer):
    for p in paths:
        try:
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            writer(p)
            return p
        except OSError:
            continue
    return None


def geo_data_status(shapefile_path=DEFAULT_ZCTA_SHP):
    """What map data is available (for the UI)."""
    return {
        "shapefile": os.path.exists(shapefile_path),
        "adjacency_cache": any(os.path.exists(p) for p in _cache_paths(shapefile_path, ".geoctx.npz")),
        "map_cache": any(os.path.exists(p) for p in _cache_paths(shapefile_path, ".mapgeom.parquet")),
    }


def load_zip_geo_context(shapefile_path, state_shapefile_path, verbose=True):
    """ZIP adjacency + ZIP->state, cached in memory and on disk.

    Cloud: the 850 MB shapefile does not need to be deployed - the cache is
    used as-is when the shapefile is absent. When the shapefile is present and
    has changed, the cache is rebuilt (one-off, ~1 minute)."""
    key = (os.path.abspath(shapefile_path), os.path.abspath(state_shapefile_path))
    if key in _GEO_CTX_MEMO:
        return _GEO_CTX_MEMO[key]
    have_src = os.path.exists(shapefile_path) and os.path.exists(state_shapefile_path)
    sig = (_file_signature(shapefile_path) + "|" + _file_signature(state_shapefile_path)) if have_src else None
    paths = _cache_paths(shapefile_path, ".geoctx.npz")
    ctx = None
    for cache_path in paths:
        if not os.path.exists(cache_path):
            continue
        try:
            with np.load(cache_path, allow_pickle=False) as z:
                if sig is None or str(z["sig"]) == sig:
                    ctx = {k: z[k] for k in ("zips", "edges", "state", "cx", "cy")}
                    break
        except Exception:
            continue
    if ctx is None:
        if not have_src:
            raise FileNotFoundError(
                f"Map data not found: neither the ZIP adjacency cache ({os.path.basename(paths[0])}) nor the "
                f"shapefiles are in {os.path.dirname(shapefile_path) or '.'}.")
        if verbose:
            print("Building ZIP adjacency cache (one-off, about 1-2 minutes)...")
        ctx = _build_zip_geo_context(shapefile_path, state_shapefile_path, verbose=verbose)
        _save_cache(paths, lambda p: np.savez_compressed(p, sig=np.array(sig), **ctx))
    ctx["index"] = {z: i for i, z in enumerate(ctx["zips"].tolist())}
    _GEO_CTX_MEMO[key] = ctx
    return ctx


class _ZipGraph:
    """Adjacency of the ZIPs in one DataFrame (node i = row i of the frame)."""

    def __init__(self, df: pd.DataFrame, ctx: dict):
        zips = df["zip"].astype(str).str.zfill(5).to_numpy()
        self.n = n = len(zips)
        gidx = np.array([ctx["index"].get(z, -1) for z in zips], dtype=np.int64)
        self.has_poly = gidx >= 0
        lat = df["latitude"].to_numpy(float).copy()
        lon = df["longitude"].to_numpy(float).copy()
        bad = ~np.isfinite(lat) | ~np.isfinite(lon)
        fill = bad & self.has_poly
        lat[fill] = ctx["cy"][gidx[fill]]
        lon[fill] = ctx["cx"][gidx[fill]]
        bad = ~np.isfinite(lat) | ~np.isfinite(lon)
        if bad.any():
            lat[bad] = np.nanmean(lat)
            lon[bad] = np.nanmean(lon)
        self.lat, self.lon = lat, lon
        loc = np.full(len(ctx["zips"]), -1, dtype=np.int64)
        loc[gidx[self.has_poly]] = np.where(self.has_poly)[0]
        e = ctx["edges"]
        a, b = loc[e[:, 0]], loc[e[:, 1]]
        ok = (a >= 0) & (b >= 0)
        a, b = a[ok], b[ok]
        self.edges = np.stack([a, b], axis=1)
        src = np.concatenate([a, b])
        dst = np.concatenate([b, a])
        order = np.argsort(src, kind="stable")
        src, dst = src[order], dst[order]
        starts = np.searchsorted(src, np.arange(n + 1))
        self.nbrs = [dst[starts[i]:starts[i + 1]] for i in range(n)]
        st_ = np.array([str(ctx["state"][g]) if g >= 0 else "" for g in gidx], dtype=object)
        missing = st_ == ""
        if missing.any() and (~missing).any():
            tree = KDTree(np.c_[lat[~missing], lon[~missing]])
            _, nn_ = tree.query(np.c_[lat[missing], lon[missing]], k=1)
            st_[missing] = st_[~missing][nn_.ravel()]
        self.state = st_.astype(str)
        self._nx = None

    def nx_graph(self):
        if self._nx is None:
            G = nx.Graph()
            G.add_nodes_from(range(self.n))
            G.add_edges_from(map(tuple, self.edges.tolist()))
            self._nx = G
        return self._nx


def _label_components(nbrs, n, same):
    """Connected components where an edge only counts if both ends share `same`."""
    same = np.asarray(same)
    comp = np.full(n, -1, dtype=np.int64)
    c = 0
    for s in range(n):
        if comp[s] >= 0:
            continue
        comp[s] = c
        stack = [s]
        g = same[s]
        while stack:
            v = stack.pop()
            for u in nbrs[v]:
                if comp[u] < 0 and same[u] == g:
                    comp[u] = c
                    stack.append(u)
        c += 1
    return comp, c


# =========================================================
# 10G. V0.12 CHAINED ENGINE BUILDING BLOCKS
# =========================================================

def _metric_specs(constraints_cfg, df, primary_metric):
    """Additive band constraints the balancer works on (hard weighted 100x)."""
    specs = []
    for m, c in constraints_cfg.items():
        if c is None or m in ("Num_Territories", "Max_Drive_KM") or m not in df.columns:
            continue
        lo, hi = c.get("min"), c.get("max")
        if lo is None or hi is None:
            continue
        lo, hi = float(lo), float(hi)
        specs.append({
            "m": m, "lo": lo, "hi": hi, "hard": bool(c.get("hard", False)),
            "scale": max(0.5 * (lo + hi), 1e-9),
            "wt": (100.0 if c.get("hard", False) else 1.0) * (2.0 if m == primary_metric else 1.0),
        })
    return specs


def _spec_arrays(specs):
    lo = np.array([s["lo"] for s in specs], dtype=float)
    hi = np.array([s["hi"] for s in specs], dtype=float)
    k = np.array([s["wt"] / s["scale"] for s in specs], dtype=float)
    return lo, hi, k


def _terr_sums(labels, V, T):
    S = np.zeros((T, V.shape[1]))
    np.add.at(S, labels, V)
    return S


def _terr_scores(S, lo, hi, k):
    return ((np.maximum(0.0, lo - S) + np.maximum(0.0, S - hi)) * k).sum(axis=1)


def _weighted_centres(labels, lat, lon, w, T):
    ww = np.where(w > 0, w, 0.0) + 1e-6
    W = np.bincount(labels, weights=ww, minlength=T)
    return (np.bincount(labels, weights=ww * lat, minlength=T) / W,
            np.bincount(labels, weights=ww * lon, minlength=T) / W)


def _plan_territory_counts(w, gcode, gnames, comp, lo, hi, nt_cfg, enforce_state, primary_metric,
                           allow_white=True, fixed_counts=None):
    """How many territories each group (state, or the whole map) and each
    connected land mass gets. Count range from Num_Territories is respected
    unless state boundaries make it impossible."""
    mid = 0.5 * (lo + hi)
    G = int(gcode.max()) + 1
    Wg = np.bincount(gcode, weights=w, minlength=G)
    nzg = np.bincount(gcode, weights=(w > 0).astype(float), minlength=G).astype(int)
    cap = np.maximum(1, nzg)

    def split_cost(g, k):
        """Cost of splitting group g's workload evenly into k territories:
        fewest out-of-band territories first (matches the Alignment Score),
        then the smallest total band violation."""
        if k < 1:
            return np.inf
        per = Wg[g] / k
        mag = max(0.0, lo - per) + max(0.0, per - hi)
        return (k if mag > 1e-9 else 0) * 1e6 + k * mag

    # best count per group: the one with the lowest split cost
    # (ties -> closest to workload / band mid-point)
    ideal = np.ones(G, dtype=int)
    for g in range(G):
        top = int(min(cap[g], max(1, np.ceil(Wg[g] / max(lo, 1e-9)) + 1)))
        opts = range(1, top + 1)
        ideal[g] = min(opts, key=lambda k_: (round(split_cost(g, k_), 6), abs(k_ - Wg[g] / mid)))
    T_ideal = int(ideal.sum())
    # feasible count range per group (groups no count can fit use their best count)
    k_lo_g = np.array([max(1, int(np.ceil(Wg[g] / hi))) if hi > 0 else 1 for g in range(G)])
    k_hi_g = np.array([int(np.floor(Wg[g] / lo)) if lo > 0 else cap[g] for g in range(G)])
    bad = k_lo_g > k_hi_g
    k_lo_g[bad] = ideal[bad]
    k_hi_g[bad] = ideal[bad]
    k_hi_g = np.minimum(k_hi_g, cap)
    k_lo_g = np.minimum(k_lo_g, k_hi_g)
    auto_range = (int(k_lo_g.sum()), int(k_hi_g.sum()))
    notes = []
    nt_lo = nt_hi = None
    if nt_cfg and not nt_cfg.get("auto"):          # auto ranges ignore state lines: don't clamp
        nt_lo, nt_hi = nt_cfg.get("min"), nt_cfg.get("max")
    T = T_ideal
    if nt_lo is not None:
        T = max(T, int(nt_lo))
    if nt_hi is not None:
        T = min(T, int(nt_hi))
    # V0.15: white space only when the user allows it; with state groups the
    # count per group comes from _state_group_plan
    white_mode = bool(allow_white and fixed_counts is None and enforce_state
                      and nt_hi is not None and T < T_ideal)
    if fixed_counts is not None:
        n_g = np.asarray(fixed_counts, dtype=int)
    elif white_mode:
        # V0.14: state lines are hard AND the count is fixed -> place exactly T
        # territories where they cover the most workload; states left without
        # a territory (and remote ZIPs beyond a territory's band) are white space
        T = max(1, int(nt_hi))
        n_g = _coverage_allocation(Wg, cap, T, lo, hi)
        if nt_lo is not None:   # drop trailing territories that add nothing, down to the minimum
            while n_g.sum() > max(int(nt_lo), 1):
                cov = np.minimum(Wg, n_g * hi)
                gains = [cov[g] - min(Wg[g], (n_g[g] - 1) * hi) if n_g[g] > 0 else np.inf for g in range(G)]
                g = int(np.argmin(gains))
                if gains[g] > 1e-9:
                    break
                n_g[g] -= 1
        white_groups = [str(gnames[g]) for g in range(G) if n_g[g] == 0]
        covered = float(np.minimum(Wg, n_g * hi).sum())
        notes.append(
            f"State boundaries are on with {int(n_g.sum())} territories (the data covers {G} states/territories). "
            f"Territories are placed where the workload is; {len(white_groups)} states/territories get none and "
            f"stay white space ({', '.join(white_groups[:10])}{'...' if len(white_groups) > 10 else ''}). "
            f"About {100 * covered / max(float(Wg.sum()), 1e-9):.0f}% of {primary_metric} is covered."
        )
    else:
        if T < G:
            if enforce_state:
                notes.append(
                    f"State boundaries are on and the data covers {G} states/territories, so at least "
                    f"{G} territories are needed. Num_Territories max is {nt_hi}; using {G}. "
                    f"For this band the best count with state boundaries is {T_ideal} "
                    f"(set Num_Territories to include {T_ideal}, or switch it off)."
                )
            T = G
        # move from the ideal counts to T one territory at a time, always where it
        # adds the least band violation
        n_g = ideal.copy()
        while n_g.sum() < T:
            inc = [split_cost(g, n_g[g] + 1) - split_cost(g, n_g[g]) if n_g[g] < cap[g] else np.inf for g in range(G)]
            g = int(np.argmin(inc))
            if not np.isfinite(inc[g]):
                break
            n_g[g] += 1
        while n_g.sum() > T:
            inc = [split_cost(g, n_g[g] - 1) - split_cost(g, n_g[g]) if n_g[g] > 1 else np.inf for g in range(G)]
            g = int(np.argmin(inc))
            if not np.isfinite(inc[g]):
                break
            n_g[g] -= 1
    T = int(n_g.sum())
    total = float(w.sum())
    if T > 0 and not white_mode and not (fixed_counts is not None and allow_white) and not (lo <= total / T <= hi):
        notes.append(
            f"{T} territories give an average {primary_metric} of {total / T:,.0f}, outside the "
            f"band [{lo:,.0f}, {hi:,.0f}], so some territories cannot be in band."
        )
    infeasible = []
    for g in range(G):
        k_lo = max(1, int(np.ceil(Wg[g] / hi))) if hi > 0 else 1
        k_hi = int(np.floor(Wg[g] / lo)) if lo > 0 else 10 ** 9
        if enforce_state and k_lo > k_hi and n_g[g] > 0:
            infeasible.append(str(gnames[g]))
    if enforce_state and infeasible and not white_mode and fixed_counts is None:
        notes.append(
            f"{len(infeasible)} states have a total {primary_metric} that no whole number of "
            f"territories can keep inside [{lo:,.0f}, {hi:,.0f}] (e.g. {', '.join(infeasible[:8])}). "
            f"Each of them will have at least one territory out of band."
        )
    # split each group's count across its land masses (islands without a
    # territory of their own are attached to the nearest territory later)
    Wc = np.bincount(comp, weights=w)
    Sc = np.bincount(comp)
    NZc = np.bincount(comp, weights=(w > 0).astype(float)).astype(int)
    comp_group = np.zeros(len(Wc), dtype=int)
    comp_group[comp] = gcode
    alloc = {}
    for g in range(G):
        if n_g[g] == 0:          # white-space group: no territory at all
            continue
        cs = np.where(comp_group == g)[0]
        cs = cs[np.lexsort((-Sc[cs], -Wc[cs]))]
        # a land mass gets its own territory only if it can carry one in band;
        # smaller ones join a neighbouring territory as an exclave
        eligible = [int(c) for c in cs if Wc[c] >= lo] or [int(cs[0])]
        budget = int(n_g[g])
        cnt = {}
        for c in eligible:
            if budget == 0:
                break
            cnt[c] = 1
            budget -= 1
        while budget > 0:
            pool = [c for c in cnt if cnt[c] < max(1, NZc[c])] or list(cnt)
            c = max(pool, key=lambda c_: Wc[c_] / cnt[c_])
            cnt[c] += 1
            budget -= 1
        alloc.update(cnt)
    return {
        "T": T, "T_ideal": T_ideal, "auto_range": auto_range,
        "per_group": {str(gnames[g]): int(n_g[g]) for g in range(G)},
        "alloc": alloc, "notes": notes,
        "infeasible_groups": infeasible, "lb_unavoidable": len(infeasible),
        "white_mode": white_mode,
        "white_groups": [str(gnames[g]) for g in range(G) if n_g[g] == 0] if white_mode else [],
    }


def _coverage_allocation(Wg, cap, T, lo, hi):
    """Place exactly T territories across groups (states) to cover the most
    workload. Order of preference for each next territory:
      1. one that covers more workload and stays in band (k*lo <= W),
      2. one that covers more workload (a small state, below band),
      3. one that stays in band but covers nothing new (a split),
      4. anything else.
    A state's k territories can cover at most k * band max; the rest of its
    workload (remote ZIPs) becomes white space."""
    G = len(Wg)
    k = np.zeros(G, dtype=int)

    def cov(g, kk):
        return min(float(Wg[g]), kk * hi) if kk > 0 else 0.0

    for _ in range(int(T)):
        best, best_key = None, None
        for g in range(G):
            if k[g] >= cap[g] or Wg[g] <= 0:
                continue
            kn = k[g] + 1
            gain = cov(g, kn) - cov(g, k[g])
            inband = Wg[g] >= kn * lo - 1e-9
            key = (inband and gain > 1e-9, gain > 1e-9, inband, gain)
            if best_key is None or key > best_key:
                best, best_key = g, key
        if best is None:
            break
        k[best] += 1
    return k


# =========================================================
# 10H. V0.15 STATE GROUPING (state toggle on, white space off)
# =========================================================
# Territory lines follow state lines while the territory count and the band
# come first: a big state is split inside itself, a small state (below the
# band minimum) is never split and is combined whole with its neighbours -
# either with a piece of a big neighbour or with other whole small states.

_ISLAND_LINKS = 2            # a state with no land neighbour (HI, AK, PR...) links to its 2 nearest states
_GROUP_MAX_CANDS = 12000     # candidate budget for the grouping MILP (solves in seconds)
_GROUP_STATE_PEN = 0.002     # per extra whole state in a territory: keeps a state alone when that is as good
_GROUP_MAX_SIZE = 8          # most states in one group (fewer when the budget is reached)
_GROUP_WHITE_W = 0.4         # V0.16 white space per unit of workload (a band miss costs 1 per unit + 1 per territory)
_GROUP_WHITE_STATE = 0.003   # per state left white: covers a zero-workload state when that is free


def _state_adjacency(zg, w):
    """State-level adjacency from the ZIP adjacency. States without a land
    neighbour are linked to their nearest states, and any part of the state
    graph left unconnected is linked to the rest, so every state can join a
    group. Returns (codes per ZIP, state names, neighbour sets, states touching
    each state's main land mass, island links)."""
    state, edges, lat, lon = zg.state, zg.edges, zg.lat, zg.lon
    codes, names = pd.factorize(np.asarray(state))
    names = np.asarray(names).astype(str)
    S = len(names)
    adj = [set() for _ in range(S)]
    if len(edges):
        a, b = codes[edges[:, 0]], codes[edges[:, 1]]
        m = a != b
        for x, y in set(zip(a[m].tolist(), b[m].tolist())):
            adj[x].add(y)
            adj[y].add(x)
    ww = np.where(w > 0, w, 0.0) + 1e-6
    # main land mass of each state (e.g. lower Michigan, not the Upper Peninsula):
    # a small state may only join a big state's piece through it
    lm, n_lm = _label_components(zg.nbrs, zg.n, codes)
    lm_w = np.bincount(lm, weights=ww, minlength=n_lm)
    lm_state = np.zeros(n_lm, dtype=np.int64)
    lm_state[lm] = codes
    main_lm = np.full(S, -1)
    for c_ in np.argsort(lm_w):            # heaviest last wins
        main_lm[lm_state[c_]] = c_
    in_main = lm == main_lm[codes]
    main_adj = [set() for _ in range(S)]
    if len(edges):
        a, b = codes[edges[:, 0]], codes[edges[:, 1]]
        m = a != b
        for x, y, mx, my in zip(a[m].tolist(), b[m].tolist(), in_main[edges[m, 0]].tolist(), in_main[edges[m, 1]].tolist()):
            if mx:
                main_adj[x].add(y)
            if my:
                main_adj[y].add(x)
    isl = [set() for _ in range(S)]
    Ws = np.bincount(codes, weights=ww, minlength=S)
    clat = np.bincount(codes, weights=ww * lat, minlength=S) / Ws
    clon = np.bincount(codes, weights=ww * lon, minlength=S) / Ws

    def dist_from(s):
        d = _hav_km(clat[s], clon[s], clat, clon)
        d[s] = np.inf
        return d

    for s in range(S):
        if not adj[s] and S > 1:
            for t in np.argsort(dist_from(s))[:_ISLAND_LINKS]:
                adj[s].add(int(t))
                adj[int(t)].add(s)
                isl[s].add(int(t))
                isl[int(t)].add(s)
    # connect leftover parts (e.g. a cluster of Pacific islands) to the main part
    while S > 1:
        comp = np.full(S, -1)
        c = 0
        for s in range(S):
            if comp[s] >= 0:
                continue
            stack, comp[s] = [s], c
            while stack:
                v = stack.pop()
                for u in adj[v]:
                    if comp[u] < 0:
                        comp[u] = c
                        stack.append(u)
            c += 1
        if c == 1:
            break
        main = int(np.argmax(np.bincount(comp, weights=Ws)))
        best = None
        for s in np.where(comp != main)[0]:
            d = dist_from(s)
            d[comp != main] = np.inf
            t = int(np.argmin(d))
            if best is None or d[t] < best[0]:
                best = (d[t], int(s), t)
        adj[best[1]].add(best[2])
        adj[best[2]].add(best[1])
        isl[best[1]].add(best[2])
        isl[best[2]].add(best[1])
    return codes, names, adj, main_adj, isl


def _state_group_plan(zg, w, lo, hi, nt_lo=None, nt_hi=None, time_limit=60, allow_white=False):
    """V0.15: choose how states form territories when state lines are on.
    V0.16: with `allow_white`, a state may also be left as white space and a
    group whose territories would go over the band leaves its remote workload
    white - only where that keeps the band and the count. Every territory is one of
      - a piece of one big state (the state is split into k territories), and
        that piece may also take whole small neighbouring states, or
      - a group of whole neighbouring states.
    Small states (workload below the band minimum) are never split. An exact
    set-partition MILP picks the grouping and the count per group with the
    fewest out-of-band territories, then the smallest band violation; ties keep
    a state on its own. The count is held to [nt_lo, nt_hi] (soft, heavily
    penalised). Loads are estimated as an even split of each group's workload.
    Returns None when there is nothing to group."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import csr_matrix
    lo, hi = float(lo), float(hi)
    if not (hi > lo > 0):
        return None
    codes, names, adj, main_adj, isl = _state_adjacency(zg, w)
    S = len(names)
    if S < 2:
        return None
    W = np.bincount(codes, weights=w, minlength=S)
    nzc = np.bincount(codes, weights=(w > 0).astype(float), minlength=S).astype(int)
    mid = 0.5 * (lo + hi)
    small = W < lo
    cap = 1.5 * hi                  # most whole-state workload one territory / one big-state group takes on

    def tcost(x):
        mag = max(0.0, lo - x) + max(0.0, x - hi)
        return (1.0 if mag > 1e-9 else 0.0) + mag / mid + 1e-4 * abs(x - mid) / mid

    members, ks, anchors, costs, whites = [], [], [], [], []

    def add(mem, k, anchor):
        tot = float(W[list(mem)].sum())
        c_ = k * tcost(tot / k) + _GROUP_STATE_PEN * (len(mem) - 1)
        wh = 0.0
        if allow_white and tot / k > hi:
            # V0.16: territories at the band max, the rest (remote ZIPs) white -
            # only ZIPs of a big state, and at most _TRIM_MAX_FRAC of it
            trim_s = anchor if anchor >= 0 else max(mem, key=lambda s_: W[s_])
            cut = tot - k * hi
            if W[trim_s] >= lo and cut <= _TRIM_MAX_FRAC * W[trim_s]:
                c_trim = k * tcost(hi) + _GROUP_WHITE_W * cut / mid + _GROUP_STATE_PEN * (len(mem) - 1)
                if c_trim < c_:
                    c_, wh = c_trim, cut
        members.append(tuple(sorted(mem)))
        ks.append(int(k))
        anchors.append(int(anchor))
        costs.append(c_)
        whites.append(wh)

    # 1. a state on its own, split into k territories (a small state is never split)
    for s in range(S):
        kmax = 1 if small[s] else max(1, min(max(int(nzc[s]), 1), int(W[s] // (0.5 * lo)), 400))
        for k in range(1, kmax + 1):
            add((s,), k, s if k > 1 else -1)
        if allow_white and small[s]:   # V0.16: or a whole small state left as white space
            members.append((s,))
            ks.append(0)
            anchors.append(-1)
            costs.append(_GROUP_WHITE_W * float(W[s]) / mid + _GROUP_WHITE_STATE)
            whites.append(float(W[s]))

    # 2. whole neighbouring states forming one territory, and 3. a big state split
    # into k pieces that also take whole small neighbours - grown one state at a
    # time; levels[i] = candidates up to group size i + 1
    levels = [len(members)]
    seen, seen2 = set(), set()
    whole_front = [frozenset([s]) for s in range(S)]
    anchor_front = {a_: [frozenset([a_])] for a_ in range(S) if not small[a_]}
    for _size in range(2, _GROUP_MAX_SIZE + 1):
        nxt = []
        for g in whole_front:
            tot = float(W[list(g)].sum())
            for t in set().union(*(adj[s] for s in g)) - g:
                g2 = g | {t}
                if g2 in seen or tot + W[t] > cap:
                    continue
                seen.add(g2)
                nxt.append(g2)
                if tot + W[t] >= 0.5 * lo:      # far below the band: only a stepping stone
                    add(g2, 1, -1)
        whole_front = nxt
        for a_, front in anchor_front.items():
            nxt_a = []
            for g in front:
                att = float(W[list(g - {a_})].sum()) if len(g) > 1 else 0.0
                # through the big state's main land mass (or an island link), or a joined small state
                reach = (main_adj[a_] | isl[a_]).union(*(adj[s] for s in g if s != a_)) - g
                for t in reach:
                    if not small[t] or att + W[t] > cap:
                        continue
                    g2 = g | {t}
                    if g2 in seen2:
                        continue
                    seen2.add(g2)
                    nxt_a.append(g2)
                    tot = float(W[list(g2)].sum())
                    biggest_small = float(W[list(g2 - {a_})].max())
                    for k in range(2, 400):
                        per = tot / k
                        if per < biggest_small or per < 0.5 * lo:
                            break
                        add(g2, k, a_)
            anchor_front[a_] = nxt_a
        levels.append(len(members))
        if len(members) > _GROUP_MAX_CANDS or (not whole_front and not any(anchor_front.values())):
            break

    # exact set partition: every state in exactly one candidate; count held to
    # [nt_lo, nt_hi] with slack priced above any band miss
    t_lo = int(nt_lo) if nt_lo is not None else 1
    t_hi = int(nt_hi) if nt_hi is not None else 10 ** 6

    def solve(C):
        rows = [s for mem in members[:C] for s in mem]
        cols = [j for j, mem in enumerate(members[:C]) for _ in mem]
        A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(S, C + 2))
        K = np.r_[np.asarray(ks[:C], dtype=float), 0.0, 0.0]
        cons = [LinearConstraint(A, 1, 1),
                LinearConstraint(K + np.r_[np.zeros(C), 1.0, 0.0], t_lo, np.inf),     # K.x + short >= t_lo
                LinearConstraint(K - np.r_[np.zeros(C), 0.0, 1.0], -np.inf, t_hi)]    # K.x - over  <= t_hi
        try:
            r = milp(np.r_[np.asarray(costs[:C]), 10.0, 10.0], constraints=cons,
                     integrality=np.r_[np.ones(C), 0, 0],
                     bounds=Bounds(np.zeros(C + 2), np.r_[np.ones(C), np.inf, np.inf]),
                     options={"time_limit": time_limit, "disp": False})
        except Exception:
            return None
        return r if r.x is not None else None

    # largest groups that fit the candidate budget first; smaller ones if that
    # set is not solved to optimality in time
    best = None
    for C_ in sorted({lv for lv in levels if lv <= _GROUP_MAX_CANDS}, reverse=True):
        r = solve(C_)
        if r is None:
            continue
        if best is None or r.fun < best[0].fun - 1e-9:
            best = (r, C_)
        if r.status == 0:
            break
    if best is None:
        return None
    res, C = best
    picks = np.where(res.x[:C] > 0.5)[0]

    groups, group_of_state, merge_states = [], {}, []
    pred_out = 0
    planned_white = 0.0
    for j in picks:
        mem, k, a = members[j], ks[j], anchors[j]
        order = sorted(mem, key=lambda s_: (s_ != a, -W[s_]))
        name = "+".join(names[s] for s in order)
        planned_white += whites[j]
        per = (float(W[list(mem)].sum()) - whites[j]) / k if k > 0 else 0.0
        out = k if k > 0 and (per < lo - 1e-9 or per > hi + 1e-9) else 0
        pred_out += out
        groups.append({"name": name, "states": [str(names[s]) for s in order], "k": int(k),
                       "split_state": str(names[a]) if a >= 0 else None,
                       "planned_load": round(per, 1), "planned_out_of_band": int(out),
                       "planned_white": round(whites[j], 1), "white": bool(k == 0)})
        for s in mem:
            group_of_state[str(names[s])] = name
        trim = -1
        if k > 0 and whites[j] > 1e-9:
            trim = a if a >= 0 else max(mem, key=lambda s_: W[s_])
            groups[-1]["trim_state"] = str(names[trim])
        if len(mem) > 1 and k > 0:
            merge_states += [str(names[s]) for s in mem if s != a and s != trim]
    groups.sort(key=lambda g_: (-g_["k"], -g_["planned_load"]))
    T = int(sum(g_["k"] for g_ in groups))
    n_split = sum(1 for g_ in groups if g_["k"] > 1)
    n_comb = sum(g_["k"] for g_ in groups if len(g_["states"]) > 1)
    notes = [
        f"State boundaries are on with {T} territories, and territory lines follow state lines: "
        f"{n_split} big states are split inside, {n_comb} territories combine whole neighbouring "
        f"states, and no small state is split. The state plan expects {T - pred_out} of {T} "
        f"territories in band."
    ]
    white_states = [g_["name"] for g_ in groups if g_["white"]]
    if allow_white:
        notes.append(
            f"White space allowed: {planned_white / max(float(W.sum()), 1e-9) * 100:.1f}% of the workload is planned "
            f"as white space" + (f" (states: {', '.join(white_states)})" if white_states else "")
            + ("; none was needed to keep the count and the band." if planned_white <= 1e-9 else "."))
    if T < t_lo or T > t_hi:
        notes.append(f"Num_Territories [{nt_lo}, {nt_hi}] could not be met with whole small states; using {T}.")
    return {"T": T, "groups": groups, "group_of_state": group_of_state, "optimal": bool(res.status == 0),
            "merge_states": sorted(set(merge_states)),
            "small_states": [str(names[s]) for s in range(S) if small[s]],
            "predicted_out": int(pred_out), "candidates": C, "notes": notes,
            "white_states": white_states, "planned_white": float(planned_white)}


def _induced_graph(zg, idx):
    """V0.16: the part of a _ZipGraph on nodes `idx` (renumbered 0..len-1).
    Same result as rebuilding from the geo cache, and it also works on a graph
    with merged-state nodes."""
    idx = np.asarray(idx, dtype=np.int64)
    n = len(idx)
    loc = np.full(zg.n, -1, dtype=np.int64)
    loc[idx] = np.arange(n)
    sub = object.__new__(_ZipGraph)
    sub.n = n
    sub.has_poly = np.asarray(zg.has_poly)[idx]
    sub.lat, sub.lon = np.asarray(zg.lat)[idx], np.asarray(zg.lon)[idx]
    e = loc[zg.edges] if len(zg.edges) else np.zeros((0, 2), dtype=np.int64)
    e = e[(e[:, 0] >= 0) & (e[:, 1] >= 0)] if len(e) else e
    sub.edges = e
    src = np.concatenate([e[:, 0], e[:, 1]]) if len(e) else np.zeros(0, dtype=np.int64)
    dst = np.concatenate([e[:, 1], e[:, 0]]) if len(e) else np.zeros(0, dtype=np.int64)
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    starts = np.searchsorted(src, np.arange(n + 1))
    sub.nbrs = [dst[starts[i]:starts[i + 1]] for i in range(n)]
    sub.state = np.asarray(zg.state)[idx]
    sub._nx = None
    return sub


_TRIM_TO = 0.99      # V0.16: a group that sheds workload is trimmed to 99% of k x band max
_TRIM_MAX_FRAC = 0.25  # V0.16: remote ZIPs left white: at most this share of the (big) state's workload


def _peel_remote(zg, nodes, protect, w, amount):
    """V0.16: pick nodes of `nodes` to leave as white space, most remote first
    (by hops from the group's workload centre, then distance), until `amount`
    of workload is removed. Protected nodes (whole small states) and the path
    to them are never removed, so the rest stays connected."""
    from collections import deque
    nodes = np.asarray(nodes, dtype=np.int64)
    if len(nodes) == 0 or amount <= 0:
        return np.zeros(0, dtype=np.int64)
    inset = np.zeros(zg.n, dtype=bool)
    inset[nodes] = True
    ww = np.maximum(w[nodes], 0.0) + 1e-9
    c_lat = float(np.average(zg.lat[nodes], weights=ww))
    c_lon = float(np.average(zg.lon[nodes], weights=ww))
    dist = _hav_km(zg.lat[nodes], zg.lon[nodes], c_lat, c_lon)
    root = int(nodes[int(np.argmin(dist - 1e-3 * (w[nodes] > 0)))])
    depth = np.full(zg.n, np.inf)
    parent = np.full(zg.n, -1, dtype=np.int64)
    depth[root] = 0
    q = deque([root])
    while q:
        v = q.popleft()
        for u in zg.nbrs[v]:
            if inset[u] and depth[u] == np.inf:
                depth[u] = depth[v] + 1
                parent[u] = v
                q.append(u)
    keep = np.zeros(zg.n, dtype=bool)
    keep[root] = True
    for p in np.asarray(protect, dtype=np.int64):
        v = int(p)
        while v >= 0 and not keep[v]:
            keep[v] = True
            v = int(parent[v])
    d_of = np.zeros(zg.n)
    d_of[nodes] = dist
    cand = [int(v) for v in nodes if not keep[v]]
    cand.sort(key=lambda v: (-depth[v], -d_of[v]))
    out, acc = [], 0.0
    for v in cand:
        if acc >= amount:
            break
        out.append(v)
        acc += max(float(w[v]), 0.0)
    return np.asarray(out, dtype=np.int64)


def _planned_white_nodes(zg, w, grouping, hi):
    """V0.16: nodes the state plan leaves as white space - every node of a state
    planned white, and the most remote ZIPs of a group whose territories would
    otherwise go over the band max."""
    st_ = np.asarray(zg.state).astype(str)
    gname = np.array([grouping["group_of_state"].get(x, "") for x in st_], dtype=object)
    merged = set(grouping["merge_states"])
    out = []
    for g in grouping["groups"]:
        idx = np.where(gname == g["name"])[0]
        if len(idx) == 0:
            continue
        if g["k"] == 0:
            out.append(idx)
            continue
        if g.get("planned_white", 0.0) <= 0:
            continue
        excess = float(np.maximum(w[idx], 0).sum()) - g["k"] * _TRIM_TO * hi
        if excess <= 0:
            continue
        protect = idx[np.isin(st_[idx], list(merged))]
        out.append(_peel_remote(zg, idx, protect, w, excess))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, dtype=np.int64)


def _contract_state_nodes(df, zg, merge_states, w):
    """V0.15: merge all ZIPs of each listed state into one node, so the engine
    can only move that state as a whole. Returns (rep, df_c, zg_c) where
    rep[i] is the contracted node of original node i."""
    st_ = np.asarray(zg.state).astype(str)
    merge = np.isin(st_, list(merge_states))
    keep = np.where(~merge)[0]
    m_states = sorted(set(st_[merge].tolist()))
    nc = len(keep) + len(m_states)
    rep = np.empty(zg.n, dtype=np.int64)
    rep[keep] = np.arange(len(keep))
    for i, s in enumerate(m_states):
        rep[st_ == s] = len(keep) + i

    no_sum = set(RESERVED_COLUMNS) | {"white_space"}
    num = [c for c in df.columns if c not in no_sum and pd.api.types.is_numeric_dtype(df[c])]
    agg = {c: ("sum" if c in num else "first") for c in df.columns}
    df_c = df.groupby(rep, sort=True).agg(agg)[list(df.columns)].reset_index(drop=True)
    ww = np.maximum(np.asarray(w, dtype=float), 0.0) + 1e-6
    Wn = np.bincount(rep, weights=ww, minlength=nc)
    lat_c = np.bincount(rep, weights=ww * zg.lat, minlength=nc) / Wn
    lon_c = np.bincount(rep, weights=ww * zg.lon, minlength=nc) / Wn
    df_c["latitude"], df_c["longitude"] = lat_c, lon_c
    for i, s in enumerate(m_states):
        df_c.loc[len(keep) + i, "zip"] = f"ST-{s}"

    zc = object.__new__(_ZipGraph)
    zc.n = nc
    zc.has_poly = np.ones(nc, dtype=bool)
    zc.lat, zc.lon = lat_c, lon_c
    e = rep[zg.edges] if len(zg.edges) else np.zeros((0, 2), dtype=np.int64)
    e = e[e[:, 0] != e[:, 1]]
    e = np.unique(np.sort(e, axis=1), axis=0) if len(e) else e
    zc.edges = e
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    starts = np.searchsorted(src, np.arange(nc + 1))
    zc.nbrs = [dst[starts[i]:starts[i + 1]] for i in range(nc)]
    first = np.full(nc, -1)
    first[rep[::-1]] = np.arange(zg.n)[::-1]
    zc.state = st_[first]
    zc._nx = None
    return rep, df_c, zc


def _pmedian_centres(lat, lon, w, k, time_limit=30, n_cells=300, n_cand=12, rs=42):
    """MILP seeding: capacitated p-median on workload-weighted demand cells."""
    if not PULP_AVAILABLE or len(lat) < k:
        return None
    m = int(min(n_cells, len(lat)))
    km = KMeans(n_clusters=m, random_state=rs, n_init=3).fit(np.c_[lat, lon], sample_weight=w)
    cells = km.cluster_centers_
    cw = np.bincount(km.labels_, weights=w, minlength=m)
    keep = np.where(cw > 0)[0]
    if len(keep) < k:
        return None
    cells, cw = cells[keep], cw[keep]
    m = len(cells)
    D = _hav_km(cells[:, None, 0], cells[:, None, 1], cells[None, :, 0], cells[None, :, 1])
    target = cw.sum() / k
    prob = pulp.LpProblem("pmedian_seed", pulp.LpMinimize)
    y = [pulp.LpVariable(f"y{f}", cat="Binary") for f in range(m)]
    x = {}
    for d in range(m):
        for f in np.argsort(D[d])[:n_cand]:
            x[(d, int(f))] = pulp.LpVariable(f"x{d}_{int(f)}", cat="Binary")
    over = [pulp.LpVariable(f"o{f}", lowBound=0) for f in range(m)]
    under = [pulp.LpVariable(f"u{f}", lowBound=0) for f in range(m)]
    by_f = defaultdict(list)
    by_d = defaultdict(list)
    for (d, f), v in x.items():
        by_f[f].append((d, v))
        by_d[d].append(v)
    for d in range(m):
        prob += pulp.lpSum(by_d[d]) == 1
    for (d, f), v in x.items():
        prob += v <= y[f]
    prob += pulp.lpSum(y) == k
    for f in range(m):
        load = pulp.lpSum(cw[d] * v for d, v in by_f[f])
        prob += load <= 1.2 * target * y[f] + over[f]
        prob += load >= 0.8 * target * y[f] - under[f]
    scale_d = max(float(np.mean(D)), 1.0) * cw.sum()
    prob += (pulp.lpSum(cw[d] * D[d, f] * v for (d, f), v in x.items()) / scale_d
             + 5.0 * pulp.lpSum(over + under) / target)
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    if prob.sol_status not in (1, 2):
        return None
    chosen = [f for f in range(m) if (y[f].value() or 0) > 0.5]
    return cells[chosen] if len(chosen) == k else None


def _kl_partition_centres(zg, nodes, k, lat, lon, w, seed=42):
    """Graph seeding: recursive Kernighan-Lin bisection of the ZIP graph."""
    from networkx.algorithms.community import kernighan_lin_bisection
    G = zg.nx_graph().subgraph(nodes.tolist()).copy()

    def bisect(graph, parts_needed):
        if parts_needed <= 1 or graph.number_of_nodes() < 2:
            return [list(graph.nodes)]
        pa, pb = kernighan_lin_bisection(graph, max_iter=4, seed=seed)
        ka = max(1, int(round(parts_needed * len(pa) / graph.number_of_nodes())))
        ka = min(ka, parts_needed - 1)
        return bisect(graph.subgraph(pa).copy(), ka) + bisect(graph.subgraph(pb).copy(), parts_needed - ka)

    out = []
    for part in bisect(G, k):
        part = np.array(part, dtype=np.int64)
        ww = w[part] + 1e-6
        out.append([np.average(lat[part], weights=ww), np.average(lon[part], weights=ww)])
    return np.array(out)


def _seed_nodes(df, nodes, k, w, lat, lon, method, primary_metric, zg, dbscan_kwargs, random_state=42):
    """Pick k seed ZIPs inside one land mass. Only this step depends on the
    user's algorithm choice - everything after it is the same engine."""
    if k <= 0:
        return []
    nz = nodes[w[nodes] > 0]
    pool = nz if len(nz) else nodes
    if k == 1 or len(pool) < 2:
        ww = w[pool] + 1e-6
        c_lat, c_lon = np.average(lat[pool], weights=ww), np.average(lon[pool], weights=ww)
        first = pool[int(np.argmin(_hav_km(lat[pool], lon[pool], c_lat, c_lon)))]
        seeds = [int(first)]
        centres = None
    else:
        centres = None
        kk = min(k, len(pool))
        try:
            if method in ("dbscan", "kmeans", "hierarchical"):
                sub = df.iloc[nodes]
                extra = dict(dbscan_kwargs or {}) if method == "dbscan" else {}
                cl = initial_clustering(sub, n_clusters=kk, primary_metric=primary_metric,
                                        method=method, verbose=False, **extra)
                lab = cl["cluster"].to_numpy()
                centres = []
                for c in np.unique(lab):
                    mem = nodes[lab == c]
                    ww = w[mem] + 1e-6
                    centres.append([np.average(lat[mem], weights=ww), np.average(lon[mem], weights=ww)])
                centres = np.array(centres)
            elif method == "voronoi":
                km = KMeans(n_clusters=kk, random_state=random_state, n_init=10)
                km.fit(np.c_[lat[pool], lon[pool]], sample_weight=w[pool] + 1e-6)
                centres = km.cluster_centers_
            elif method == "graph":
                centres = _kl_partition_centres(zg, nodes, kk, lat, lon, w, seed=random_state)
            elif method == "milp":
                centres = _pmedian_centres(lat[pool], lon[pool], w[pool] + 1e-6, kk, rs=random_state)
        except Exception:
            centres = None
        if centres is None:
            km = KMeans(n_clusters=kk, random_state=random_state, n_init=10)
            km.fit(np.c_[lat[pool], lon[pool]], sample_weight=w[pool] + 1e-6)
            centres = km.cluster_centers_
        seeds = []
        used = set()
        tree = KDTree(np.c_[lat[pool], lon[pool]])
        for c_lat, c_lon in centres:
            _, idx = tree.query([[c_lat, c_lon]], k=min(len(pool), 25))
            for j in idx[0]:
                cand = int(pool[j])
                if cand not in used:
                    seeds.append(cand)
                    used.add(cand)
                    break
    # top up (DBSCAN can return fewer centres than asked): farthest-point by workload
    used = set(seeds)
    while len(seeds) < k:
        rest = np.array([v for v in pool if v not in used] or [v for v in nodes if v not in used])
        if len(rest) == 0:
            break
        d = np.min(_hav_km(lat[rest][:, None], lon[rest][:, None],
                           lat[seeds][None, :], lon[seeds][None, :]), axis=1)
        pick = int(rest[int(np.argmax(d * (w[rest] + 1e-6)))])
        seeds.append(pick)
        used.add(pick)
    return seeds[:k]


def _grow_contiguous(zg, nodes, seeds, w, lat, lon, gamma=1.0):
    """Fill-first multi-source growth on the ZIP graph.

    A ZIP can only join a territory it touches, so every territory is
    contiguous by construction. The heap key is (fill tier, path km): a
    territory below its fair share (tier 0) always claims ZIPs before one that
    is full (tier 1, 2, ...), so sparse-area territories can reach their
    workload instead of being boxed in by dense metro territories.
    `gamma` scales the tier width (1.0 = one fair share per tier)."""
    import heapq
    in_set = np.zeros(zg.n, dtype=bool)
    in_set[nodes] = True
    load_w = w if w[nodes].sum() > 0 else np.ones_like(w)
    target = max(load_w[nodes].sum() / max(len(seeds), 1), 1e-9) * max(gamma, 1e-3)
    load = np.zeros(len(seeds))
    out = {}
    heap = [(0, 0.0, int(s), t) for t, s in enumerate(seeds)]
    heapq.heapify(heap)
    while heap:
        tier, pdist, v, t = heapq.heappop(heap)
        if v in out:
            continue
        cur = int(load[t] // target)
        if cur > tier:
            heapq.heappush(heap, (cur, pdist, v, t))
            continue
        out[v] = t
        load[t] += load_w[v]
        tier_t = int(load[t] // target)
        for u in zg.nbrs[v]:
            u = int(u)
            if in_set[u] and u not in out:
                d = pdist + float(_hav_km(lat[v], lon[v], lat[u], lon[u]))
                heapq.heappush(heap, (tier_t, d, u, t))
    return out


def _capacitated_assignment(lat, lon, Wm, centres, cap_lo, cap_hi, pen, n_near=8, D=None, white_pen=None):
    """Transport LP (HiGHS): give every workload ZIP to one of its n_near nearest
    centres so each centre's load of every metric j stays in [cap_lo[j],
    cap_hi[j]] (soft, penalty pen[j] per unit), minimising workload-weighted
    distance. Column 0 of Wm is the primary metric. A transport LP splits very
    few ZIPs; they are placed exactly by _round_split_zips.

    V0.14: with `white_pen`, a point may also be left as white space (label K)
    at that cost per unit of workload. It is cheaper than going over a band but
    dearer than any normal assignment, so white space is only used when a
    territory would otherwise exceed its band - and the LP picks the most
    remote ZIPs for it. Returns the centre per point (K = white space)."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, vstack, hstack, identity
    Wm = np.atleast_2d(np.asarray(Wm, dtype=float))
    if Wm.shape[0] != len(lat):
        Wm = Wm.T
    N, M = Wm.shape
    K = len(centres)
    w = Wm[:, 0]
    nn_ = min(n_near, K)
    if D is None:
        D = _hav_km(lat[:, None], lon[:, None], centres[None, :, 0], centres[None, :, 1])
    D = np.where(np.isfinite(D), D, 1e7)
    near = np.argsort(D, axis=1)[:, :nn_]
    dmean = max(float(np.take_along_axis(D, near, axis=1).mean()), 1.0)
    wd = np.where(w > 0, w, Wm.max(axis=1))          # distance weight
    CN = (wd[:, None] + 1e-9) * np.take_along_axis(D, near, axis=1) / (max(float(wd.sum()), 1e-9) * dmean)
    if white_pen is not None:
        tgts = np.maximum(Wm.sum(axis=0) / K, 1e-9)
        wcost = white_pen * (Wm / tgts).mean(axis=1) + 1e-9
        near = np.hstack([near, np.full((N, 1), K)])
        CN = np.hstack([CN, wcost[:, None]])
    C_ = near.shape[1]
    rows = np.repeat(np.arange(N), C_)
    cols = near.ravel()
    nv = N * C_
    real = cols < K
    c_parts, ub_blocks, b_ub = [CN.ravel()], [], []
    I_ = identity(K, format="csr")
    Z_ = csr_matrix((K, K))
    n_slack = 2 * K * M
    for j in range(M):
        tgt = max(float(Wm[:, j].sum()) / K, 1e-9)
        c_parts.append(np.full(2 * K, pen[j] / tgt))
        load = csr_matrix((Wm[rows[real], j], (cols[real], np.arange(nv)[real])), shape=(K, nv))
        left = [csr_matrix((K, 2 * K * j))] if j else []
        right = [csr_matrix((K, 2 * K * (M - j - 1)))] if j < M - 1 else []
        ub_blocks.append(hstack([load] + left + [Z_, -I_] + right))    # load - over <= hi
        ub_blocks.append(hstack([-load] + left + [-I_, Z_] + right))   # -load - under <= -lo
        b_ub += [np.full(K, cap_hi[j]), -np.full(K, cap_lo[j])]
    c = np.concatenate(c_parts)
    A_ub = vstack(ub_blocks).tocsr()
    A_eq = csr_matrix((np.ones(nv), (rows, np.arange(nv))), shape=(N, nv + n_slack))
    bounds = [(0, 1)] * nv + [(0, None)] * n_slack
    res = linprog(c, A_ub=A_ub, b_ub=np.concatenate(b_ub), A_eq=A_eq, b_eq=np.ones(N),
                  bounds=bounds, method="highs")
    if res.status != 0:
        return None
    x = res.x[:nv].reshape(N, C_)
    lab = near[np.arange(N), np.argmax(x, axis=1)]
    frac = np.where(x.max(axis=1) < 1 - 1e-6)[0]
    if 0 < len(frac) <= 3000:
        lab = _round_split_zips(lab, frac, near, Wm, CN, cap_lo, cap_hi, pen, K)
    return lab


def _round_split_zips(lab, frac, near, Wm, CN, cap_lo, cap_hi, pen, K):
    """Exact integer placement of the few ZIPs the transport LP split: keep all
    whole-ZIP placements fixed and solve a small MILP (HiGHS) for the rest.
    CN = cost per (point, candidate); candidate K means white space."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import csr_matrix, vstack, hstack, identity
    N, M = Wm.shape
    fixed = np.ones(N, dtype=bool)
    fixed[frac] = False
    keep = fixed & (lab < K)
    base = np.stack([np.bincount(lab[keep], weights=Wm[keep, j], minlength=K) for j in range(M)], axis=1)
    F, C = len(frac), near.shape[1]
    rows = np.repeat(np.arange(F), C)
    cols = near[frac].ravel()
    nv = F * C
    real = cols < K
    c_x = CN[frac].ravel()
    I_ = identity(K, format="csr")
    Z_ = csr_matrix((K, K))
    c_parts, blocks, lo_b, hi_b = [c_x], [], [], []
    for j in range(M):
        tgt = max(float(Wm[:, j].sum()) / K, 1e-9)
        c_parts.append(np.full(2 * K, pen[j] / tgt))
        load = csr_matrix((Wm[frac[rows[real]], j], (cols[real], np.arange(nv)[real])), shape=(K, nv))
        left = [csr_matrix((K, 2 * K * j))] if j else []
        right = [csr_matrix((K, 2 * K * (M - j - 1)))] if j < M - 1 else []
        blocks.append(hstack([load] + left + [Z_, -I_] + right))     # load - over  <= hi - base
        lo_b.append(np.full(K, -np.inf)); hi_b.append(cap_hi[j] - base[:, j])
        blocks.append(hstack([load] + left + [I_, Z_] + right))      # load + under >= lo - base
        lo_b.append(cap_lo[j] - base[:, j]); hi_b.append(np.full(K, np.inf))
    n_slack = 2 * K * M
    A_one = csr_matrix((np.ones(nv), (rows, np.arange(nv))), shape=(F, nv + n_slack))
    cons = [LinearConstraint(vstack(blocks).tocsr(), np.concatenate(lo_b), np.concatenate(hi_b)),
            LinearConstraint(A_one, np.ones(F), np.ones(F))]
    integrality = np.concatenate([np.ones(nv), np.zeros(n_slack)])
    ub = np.concatenate([np.ones(nv), np.full(n_slack, np.inf)])
    res = milp(np.concatenate(c_parts), constraints=cons, integrality=integrality,
               bounds=Bounds(np.zeros(nv + n_slack), ub), options={"time_limit": 20})
    if res.x is None:
        return lab
    y = res.x[:nv].reshape(F, C)
    out = lab.copy()
    out[frac] = near[frac, np.argmax(y, axis=1)]
    return out


def _balanced_kmeans(lat, lon, Wm, centres, cap_lo, cap_hi, pen, iters=8, net=None,
                     white_pen=None, pt_state=None, home=None, state_km=0.0):
    """Capacitated k-means: alternate the transport LP and centre updates.

    `net` = (csgraph, pool_local_idx, node_lat, node_lon): distances are
    measured along the ZIP graph, so a ZIP is only drawn to a centre it can
    actually connect to. V0.14: `pt_state`/`home`/`state_km` add a soft
    penalty (in km) for giving a ZIP to a centre whose home state differs -
    state lines are followed unless balance needs otherwise. `white_pen`
    allows white space (label K)."""
    lab = None
    centres = np.asarray(centres, dtype=float).copy()
    K = len(centres)
    w = np.asarray(Wm, dtype=float)[:, 0]
    if net is not None:
        from scipy.sparse.csgraph import dijkstra
        cg, pool_loc, n_lat, n_lon = net
        node_tree = KDTree(np.c_[n_lat, n_lon])
    home = None if home is None else np.asarray(home).copy()
    for _ in range(iters):
        if net is not None:
            _, cn = node_tree.query(centres, k=1)
            dist = dijkstra(cg, directed=False, indices=cn.ravel())
            D = dist[:, pool_loc].T
        else:
            D = _hav_km(lat[:, None], lon[:, None], centres[None, :, 0], centres[None, :, 1])
        if pt_state is not None and home is not None and state_km > 0:
            D = D + state_km * (pt_state[:, None] != home[None, :])
        new = _capacitated_assignment(lat, lon, Wm, centres, cap_lo, cap_hi, pen, D=D, white_pen=white_pen)
        if new is None:
            break
        real = new < K
        ww = w + 1e-9
        cnt = np.bincount(new[real], weights=ww[real], minlength=K)
        has = cnt > 0
        nc = centres.copy()
        nc[has, 0] = (np.bincount(new[real], weights=(ww * lat)[real], minlength=K) / np.maximum(cnt, 1e-12))[has]
        nc[has, 1] = (np.bincount(new[real], weights=(ww * lon)[real], minlength=K) / np.maximum(cnt, 1e-12))[has]
        if pt_state is not None and home is not None:
            hs = pd.DataFrame({"c": new[real], "s": pt_state[real], "w": ww[real]}).groupby(["c", "s"]).w.sum()
            for c_, s_ in hs.groupby(level=0).idxmax().tolist():
                home[c_] = s_
        shift = float(_hav_km(centres[:, 0], centres[:, 1], nc[:, 0], nc[:, 1]).max())
        centres, lab = nc, new
        if shift < 2.0:
            break
    return lab


def _graph_voronoi(zg, nodes, src_nodes, src_labels, lat, lon, state=None, cross_km=0.0):
    """Every ZIP joins the label of its nearest source along the ZIP graph.
    V0.14: crossing a state line adds `cross_km`, so empty areas near a state
    line join a territory of their own state where possible."""
    import heapq
    in_set = np.zeros(zg.n, dtype=bool)
    in_set[nodes] = True
    out = {}
    heap = [(0.0, int(v), int(t)) for v, t in zip(src_nodes, src_labels)]
    heapq.heapify(heap)
    while heap:
        d, v, t = heapq.heappop(heap)
        if v in out:
            continue
        out[v] = t
        for u in zg.nbrs[v]:
            u = int(u)
            if in_set[u] and u not in out:
                step = float(_hav_km(lat[v], lon[v], lat[u], lon[u]))
                if state is not None and state[u] != state[v]:
                    step += cross_km
                heapq.heappush(heap, (d + step, u, t))
    return out


_STATE_KM = 400.0      # soft state lines: a foreign-state ZIP "costs" this many extra km (tuned on Dataset.csv)
_STATE_CROSS_KM = 300.0
_WHITE_PEN = 20.0      # white space per unit of workload (band overage costs 50)


def _capacitated_contiguous(zg, nodes, seeds, V, specs, primary_metric, lat, lon, tol=0.05,
                            virtual=None, allow_white=False, soft_state=False):
    """Stage C: balanced grouping of the workload ZIPs (capacitated k-means from
    the seeds, every enabled metric in the LP), then the ZIP graph fills the
    gaps (graph Voronoi from the workload ZIPs). Fragments are fixed afterwards
    by _repair_contiguity.

    `virtual` = list of (island_metric_totals, anchor_node): islands without a
    territory of their own enter the LP as one point at their anchor, so their
    workload is balanced in. `allow_white`: ZIPs may be left as white space
    (returned label = k) when a territory would otherwise exceed its band.
    `soft_state`: prefer keeping each territory inside one state.
    Returns (labels_by_node, labels_for_virtual)."""
    k = len(seeds)
    names = [s["m"] for s in specs]
    order_ = [names.index(primary_metric)] + [j for j in range(len(specs)) if names[j] != primary_metric]
    Vs = V[:, order_]
    sp = [specs[j] for j in order_]
    pool = nodes[(Vs[nodes] > 0).any(axis=1)]
    if k < 1 or (k < 2 and not allow_white) or len(pool) < k:
        return None
    virtual = virtual or []
    v_rows = np.array([np.asarray(tot, dtype=float)[order_] for tot, _ in virtual]).reshape(-1, len(order_))
    v_anchor = np.array([int(a) for _, a in virtual], dtype=np.int64)
    p_all = np.concatenate([pool, v_anchor])             # anchor coords / graph node for islands
    W_all = np.vstack([Vs[pool], v_rows]) if len(v_rows) else Vs[pool]
    cap_lo, cap_hi, pen = [], [], []
    for j, s in enumerate(sp):
        tgt = W_all[:, j].sum() / k
        if j == 0:   # primary: aim tight around the fair share, inside the band
            if allow_white and tgt > s["hi"]:
                # more workload than the territories can hold in band: fill each to
                # the top of the band and leave the rest (remote ZIPs) as white space
                lo_c, hi_c = max(s["lo"], (1 - tol) * s["hi"]), s["hi"]
            else:
                lo_c, hi_c = max(s["lo"], (1 - tol) * tgt), min(s["hi"], (1 + tol) * tgt)
                if lo_c >= hi_c or not (s["lo"] <= tgt <= s["hi"]):
                    lo_c, hi_c = (1 - tol) * tgt, (1 + tol) * tgt
        else:        # secondary: the user's band
            lo_c, hi_c = s["lo"], s["hi"]
        cap_lo.append(lo_c)
        cap_hi.append(hi_c)
        pen.append((50.0 if s["hard"] else 5.0) * (2.0 if j == 0 else 1.0))
    centres = np.c_[lat[seeds], lon[seeds]]
    # ZIP graph of this land mass for network distances
    from scipy.sparse import csr_matrix
    loc = np.full(zg.n, -1, dtype=np.int64)
    loc[nodes] = np.arange(len(nodes))
    a, b = zg.edges[:, 0], zg.edges[:, 1]
    m = (loc[a] >= 0) & (loc[b] >= 0)
    a, b = a[m], b[m]
    elen = np.maximum(_hav_km(lat[a], lon[a], lat[b], lon[b]), 0.05)
    st_codes = None
    if soft_state:
        st_codes = pd.factorize(zg.state)[0]
        elen = elen + _STATE_CROSS_KM * (st_codes[a] != st_codes[b])
    cg = csr_matrix((elen, (loc[a], loc[b])), shape=(len(nodes), len(nodes)))
    net = (cg, loc[p_all], lat[nodes], lon[nodes])
    lab = _balanced_kmeans(lat[p_all], lon[p_all], W_all, centres, cap_lo, cap_hi, pen, net=net,
                           white_pen=_WHITE_PEN if allow_white else None,
                           pt_state=None if st_codes is None else st_codes[p_all],
                           home=None if st_codes is None else st_codes[np.asarray(seeds)],
                           state_km=_STATE_KM if soft_state else 0.0)
    if lab is None:
        return None
    grown = _graph_voronoi(zg, nodes, pool, lab[:len(pool)], lat, lon,
                           state=st_codes, cross_km=_STATE_CROSS_KM if soft_state else 0.0)
    return grown, lab[len(pool):]


def _attach_islands(labels, unassigned_comps, comp, gcode, lat, lon):
    """Land masses without a seed join the nearest territory in the same group."""
    for c in unassigned_comps:
        mem = np.where(comp == c)[0]
        g = gcode[mem[0]]
        cand = np.where((labels >= 0) & (gcode == g))[0]
        if len(cand) == 0:
            continue
        tree = KDTree(np.c_[lat[cand], lon[cand]])
        d, idx = tree.query(np.c_[lat[mem], lon[mem]], k=1)
        labels[mem] = labels[cand[idx[int(np.argmin(d[:, 0])), 0]]]
    return labels


def _territory_pieces(labels, zg, comp, w):
    """Split every territory into land-connected pieces and pick its main body.

    A piece that is a whole land mass is an exclave (island). The main body is
    the heaviest piece that is NOT an exclave, so a territory that owns part of
    a mainland plus a whole island keeps its mainland part as the body."""
    n = zg.n
    comp_size = np.bincount(comp)
    pieces, P = _label_components(zg.nbrs, n, labels)
    p_size = np.bincount(pieces, minlength=P)
    p_score = np.bincount(pieces, weights=w, minlength=P) + 1e-6 * p_size
    first = np.full(P, -1)
    first[pieces[::-1]] = np.arange(n)[::-1]
    p_terr = labels[first]
    # V0.15: a piece made only of complete land masses (e.g. whole states joined
    # to a territory across another state's land) is an exclave, not a fragment
    _pc = pd.DataFrame({"p": pieces, "c": comp}).drop_duplicates()
    cover = np.bincount(_pc["p"].to_numpy(), weights=comp_size[_pc["c"].to_numpy()], minlength=P)
    whole = np.abs(cover - p_size) < 0.5
    main = {}
    for p in range(P):
        t = p_terr[p]
        key = (not whole[p], p_score[p])
        if t not in main or key > main[t][0]:
            main[t] = (key, p)
    main = {t: p for t, (_, p) in main.items()}
    return pieces, P, p_size, first, p_terr, main, whole


def _repair_contiguity(labels, zg, gcode, comp, w, max_passes=6):
    """Move every avoidable fragment to the same-group neighbour it shares the
    most borders with. Pieces that are a whole land mass (islands) are kept."""
    from collections import Counter
    n = zg.n
    comp_size = np.bincount(comp)
    moved = 0
    for _ in range(max_passes):
        pieces, P, p_size, first, p_terr, main, _whole = _territory_pieces(labels, zg, comp, w)
        order = np.argsort(pieces, kind="stable")
        bounds_ = np.searchsorted(pieces[order], np.arange(P + 1))
        changed = 0
        for p in range(P):
            t = p_terr[p]
            if main[t] == p:
                continue
            mem = order[bounds_[p]:bounds_[p + 1]]
            if p_size[p] == comp_size[comp[mem[0]]]:
                continue                                    # whole island: unavoidable
            cnt = Counter()
            for v in mem:
                for u in zg.nbrs[v]:
                    if labels[u] != t and gcode[u] == gcode[v]:
                        cnt[int(labels[u])] += 1
            if cnt:
                labels[mem] = cnt.most_common(1)[0][0]
                changed += 1
        moved += changed
        if not changed:
            break
    return labels, moved


def _territory_adjacency(labels, zg, gcode, g):
    a, b = zg.edges[:, 0], zg.edges[:, 1]
    m = (gcode[a] == g) & (gcode[b] == g) & (labels[a] != labels[b])
    adj = defaultdict(set)
    for x_, y_ in zip(labels[a[m]].tolist(), labels[b[m]].tolist()):
        adj[x_].add(y_)
        adj[y_].add(x_)
    return adj


def _milp_round_group(labels, g, zg, V, specs, gcode, lat, lon, w, scores, drive_cfg,
                      depth=2, time_limit=20, ring=1, targets=None):
    """One MILP boundary-trading round inside one group. Returns ZIPs moved.

    Only ZIPs within `depth` hops of another territory can move; a ZIP may only
    join a territory through a chain of neighbours that also end in it; cut
    vertices (articulation points) never leave their territory; every
    territory keeps at least one ZIP. Balance violations are minimised, with a
    small penalty for moving a ZIP further from the territory centre."""
    lo, hi, k = _spec_arrays(specs)
    T = labels.max() + 1
    nodes_g = np.where(gcode == g)[0]
    terrs = np.unique(labels[nodes_g])
    if len(terrs) < 2:
        return 0
    adj = _territory_adjacency(labels, zg, gcode, g)
    viol_t = [int(t) for t in terrs if scores[t] > 1e-9]
    active = set(viol_t)
    frontier = set(viol_t)
    for _ in range(max(1, ring)):              # violating territories + `ring` rings of neighbours
        nxt = set()
        for t in frontier:
            nxt |= adj.get(t, set())
        nxt -= active
        active |= nxt
        frontier = nxt
    if len(active) < 2:
        return 0
    in_active = np.isin(labels, list(active)) & (gcode == g)
    Gnx = zg.nx_graph()
    members = {t: np.where(labels == t)[0] for t in active}
    ap = set()
    for t in active:
        ap |= set(nx.articulation_points(Gnx.subgraph(members[t].tolist())))
    c_lat, c_lon = _weighted_centres(labels, lat, lon, w, T)

    drive_max = drive_hard = None
    if drive_cfg and drive_cfg.get("max") is not None:
        drive_max, drive_hard = float(drive_cfg["max"]), bool(drive_cfg.get("hard", False))

    # candidate moves (z -> u) with their hop distance from u's current body
    cand = {}
    for u in active:
        hop = {int(v): 0 for v in members[u]}
        cur = list(hop)
        for h in range(1, depth + 1):
            nxt = []
            for v in cur:
                for z in zg.nbrs[v]:
                    z = int(z)
                    if z in hop or not in_active[z]:
                        continue
                    hop[z] = h
                    nxt.append(z)
            for z in nxt:
                if z in ap:
                    continue
                if drive_hard and _hav_km(lat[z], lon[z], c_lat[u], c_lon[u]) * _DRIVE_CIRCUITY > drive_max:
                    continue
                cand[(z, u)] = h
            cur = nxt
    if not cand:
        return 0
    kept = {}
    for (z, u), h in sorted(cand.items(), key=lambda kv: kv[1]):
        ok = False
        for nb in zg.nbrs[z]:
            nb = int(nb)
            if (h == 1 and labels[nb] == u) or (h > 1 and kept.get((nb, u)) == h - 1):
                ok = True
                break
        if ok:
            kept[(z, u)] = h
    if not kept:
        return 0
    movable = sorted({z for (z, _) in kept})
    prob = pulp.LpProblem("boundary_trade", pulp.LpMinimize)
    stay = {z: pulp.LpVariable(f"s{z}", cat="Binary") for z in movable}
    mv = {(z, u): pulp.LpVariable(f"x{z}_{u}", cat="Binary") for (z, u) in kept}
    by_z = defaultdict(list)
    for (z, u), v in mv.items():
        by_z[z].append(v)
    for z in movable:
        prob += stay[z] + pulp.lpSum(by_z[z]) == 1
    for (z, u), h in kept.items():
        sup = []
        const = False
        for nb in zg.nbrs[z]:
            nb = int(nb)
            if h == 1 and labels[nb] == u:
                if nb in stay:
                    sup.append(stay[nb])
                else:
                    const = True
                    break
            elif h > 1 and (nb, u) in mv and kept[(nb, u)] == h - 1:
                sup.append(mv[(nb, u)])
        if not const:
            prob += mv[(z, u)] <= pulp.lpSum(sup)
    mov_set = set(movable)
    for t in active:
        if all(int(z) in mov_set for z in members[t]):
            prob += pulp.lpSum(stay[int(z)] for z in members[t]) >= 1
    S = _terr_sums(labels, V, T)
    if targets is None:
        targets = _fair_shares(V, gcode, labels, T)
    objective = []
    into = defaultdict(list)
    for (z, u), v in mv.items():
        into[u].append((z, v))
    for t in active:
        stay_t = [z for z in members[t] if int(z) in mov_set]
        fixed = S[t] - V[stay_t].sum(axis=0) if stay_t else S[t]
        for j, sp in enumerate(specs):
            expr = float(fixed[j]) + pulp.lpSum(float(V[z, j]) * stay[int(z)] for z in stay_t if V[z, j] != 0) \
                + pulp.lpSum(float(V[z, j]) * v for z, v in into[t] if V[z, j] != 0)
            und = pulp.LpVariable(f"und{t}_{j}", lowBound=0)
            ovr = pulp.LpVariable(f"ovr{t}_{j}", lowBound=0)
            prob += expr + und >= sp["lo"]
            prob += expr - ovr <= sp["hi"]
            objective.append(k[j] * (und + ovr))
            # V0.13: small pull towards the fair share, so that when a band cannot
            # be met the excess is spread evenly instead of piling on one territory
            dp = pulp.LpVariable(f"dp{t}_{j}", lowBound=0)
            dm = pulp.LpVariable(f"dm{t}_{j}", lowBound=0)
            prob += expr - float(targets[t, j]) == dp - dm
            objective.append(_EVEN_W * k[j] * (dp + dm))
    for (z, u), v in mv.items():
        c_from = labels[z]
        extra = float(_hav_km(lat[z], lon[z], c_lat[u], c_lon[u]) - _hav_km(lat[z], lon[z], c_lat[c_from], c_lon[c_from]))
        cost = 0.002 * max(0.0, extra) / 100.0 + 1e-4
        if drive_max is not None and not drive_hard:
            excess = float(_hav_km(lat[z], lon[z], c_lat[u], c_lon[u])) * _DRIVE_CIRCUITY - drive_max
            cost += 0.01 * max(0.0, excess) / 100.0
        objective.append(cost * v)
    prob += pulp.lpSum(objective)
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, gapRel=0.005))
    if prob.sol_status not in (1, 2):
        return 0
    new = labels.copy()
    for (z, u), v in mv.items():
        if (v.value() or 0) > 0.5:
            new[z] = u
    act = np.array(sorted(active))
    before = _combined_scores(_terr_sums(labels, V, T)[act], lo, hi, k, targets[act]).sum()
    after = _combined_scores(_terr_sums(new, V, T)[act], lo, hi, k, targets[act]).sum()
    if after >= before - 1e-9:
        return 0
    n_moved = int((new != labels).sum())
    labels[:] = new
    return n_moved


def _home_states(labels, st_codes, w, T):
    """Home state of each territory: the state holding most of its workload
    (ZIP count breaks ties for territories without workload)."""
    d = pd.DataFrame({"t": labels, "s": st_codes, "w": np.maximum(w, 0) + 1e-6})
    best = d.groupby(["t", "s"]).w.sum().groupby(level=0).idxmax()
    home = np.full(T, -1, dtype=np.int64)
    for t, s in best.tolist():
        home[t] = s
    return home


def _state_tidy_round(labels, zg, V, specs, st_codes, lat, lon, w, depth=3, time_limit=30):
    """One 'follow state lines' MILP round (state toggle off).

    Moves ZIPs that sit in a territory of another state into a neighbouring
    territory of their own state. Every territory that is in band stays in
    band, and none that is out of band gets worse - band first. Moves keep
    territories connected (chains of neighbours, cut vertices stay)."""
    lo, hi, _k = _spec_arrays(specs)
    T = labels.max() + 1
    S = _terr_sums(labels, V, T)
    home = _home_states(labels, st_codes, w, T)
    mism = st_codes != home[labels]
    if not mism.any():
        return 0
    Gnx = zg.nx_graph()
    members = {t: np.where(labels == t)[0] for t in range(T)}
    src_terr = set(np.unique(labels[mism]).tolist())
    ap = set()
    for t in src_terr:
        ap |= set(nx.articulation_points(Gnx.subgraph(members[t].tolist())))
    cand = {}
    for u in range(T):
        hs = home[u]
        if hs < 0 or not np.any(mism & (st_codes == hs)):
            continue
        hop = {int(v): 0 for v in members[u]}
        cur = list(hop)
        for h in range(1, depth + 1):
            nxt = []
            for v in cur:
                for z in zg.nbrs[v]:
                    z = int(z)
                    if z in hop or not mism[z] or st_codes[z] != hs or labels[z] == u:
                        continue
                    hop[z] = h
                    nxt.append(z)
            for z in nxt:
                if z not in ap:
                    cand[(z, u)] = h
            cur = nxt
    if not cand:
        return 0
    kept = {}
    for (z, u), h in sorted(cand.items(), key=lambda kv: kv[1]):
        if any((h == 1 and labels[int(nb)] == u) or (h > 1 and kept.get((int(nb), u)) == h - 1) for nb in zg.nbrs[z]):
            kept[(z, u)] = h
    if not kept:
        return 0
    prob = pulp.LpProblem("state_tidy", pulp.LpMinimize)
    mv = {(z, u): pulp.LpVariable(f"m{z}_{u}", cat="Binary") for (z, u) in kept}
    by_z = defaultdict(list)
    for (z, u), v in mv.items():
        by_z[z].append(v)
    for z, vs in by_z.items():
        if len(vs) > 1:
            prob += pulp.lpSum(vs) <= 1
    for (z, u), h in kept.items():
        if h > 1:
            prob += mv[(z, u)] <= pulp.lpSum(mv[(int(nb), u)] for nb in zg.nbrs[z]
                                              if (int(nb), u) in mv and kept[(int(nb), u)] == h - 1)
    out_of = defaultdict(list)
    into = defaultdict(list)
    for (z, u), v in mv.items():
        out_of[int(labels[z])].append((z, v))
        into[u].append((z, v))
    for t in set(out_of) | set(into):
        movable_here = {z for z, _ in out_of.get(t, [])}
        if len(movable_here) >= len(members[t]):
            prob += pulp.lpSum(v for _, v in out_of[t]) <= len(members[t]) - 1
        for j in range(V.shape[1]):
            delta = pulp.lpSum(float(V[z, j]) * v for z, v in into.get(t, []) if V[z, j] != 0) \
                - pulp.lpSum(float(V[z, j]) * v for z, v in out_of.get(t, []) if V[z, j] != 0)
            s0 = float(S[t, j])
            if lo[j] - 1e-9 <= s0 <= hi[j] + 1e-9:
                prob += s0 + delta >= lo[j]
                prob += s0 + delta <= hi[j]
            elif s0 < lo[j]:
                prob += delta >= 0
            else:
                prob += delta <= 0
    c_lat, c_lon = _weighted_centres(labels, lat, lon, w, T)
    prob += pulp.lpSum(v * (-1.0 + 1e-4 * float(_hav_km(lat[z], lon[z], c_lat[u], c_lon[u])) / 100.0)
                       for (z, u), v in mv.items())
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    if prob.sol_status not in (1, 2):
        return 0
    moved = 0
    for (z, u), v in mv.items():
        if (v.value() or 0) > 0.5:
            labels[z] = u
            moved += 1
    return moved


def _state_tidy(labels, zg, V, specs, gcode, comp, w, passes=60, deadline=None):
    """State toggle off: after balancing, follow state lines wherever that does
    not make any band worse. One ZIP at a time, a ZIP sitting in a territory
    of another state moves to a neighbouring territory of its own state, if
      - it is not a cut vertex of its territory (territories stay connected),
      - its territory keeps at least one ZIP, and
      - neither territory's band gets worse (in band stays in band; out of
        band does not move further out).
    Repeats pass by pass (each pass peels one layer) until nothing moves.
    Returns (labels, ZIPs moved)."""
    import time as _time
    st = pd.factorize(zg.state)[0]
    lo, hi, _k = _spec_arrays(specs)
    T = int(labels.max()) + 1
    S = _terr_sums(labels, V, T)
    Gnx = zg.nx_graph()
    members = {t: set(np.where(labels == t)[0].tolist()) for t in range(T)}
    ap_cache = {}

    def ap_of(t):
        if t not in ap_cache:
            ap_cache[t] = set(nx.articulation_points(Gnx.subgraph(members[t])))
        return ap_cache[t]

    def not_worse(old, new):
        inb = (old >= lo - 1e-9) & (old <= hi + 1e-9)
        ok_in = (new >= lo - 1e-9) & (new <= hi + 1e-9)
        ok_lo = new >= old - 1e-9
        ok_hi = new <= old + 1e-9
        return bool(np.all(np.where(inb, ok_in, np.where(old < lo, ok_lo, ok_hi))))

    total = 0
    for _ in range(passes):
        home = _home_states(labels, st, w, T)
        mism = np.where(st != home[labels])[0]
        moved = 0
        for z in mism.tolist():
            t = int(labels[z])
            if st[z] == home[t] or len(members[t]) <= 1:
                continue
            dests = {int(labels[u]) for u in zg.nbrs[z]
                     if labels[u] != t and home[labels[u]] == st[z] and gcode[u] == gcode[z]}
            if not dests or z in ap_of(t):
                continue
            new_t = S[t] - V[z]
            if not not_worse(S[t], new_t):
                continue
            for u in sorted(dests):
                new_u = S[u] + V[z]
                if not_worse(S[u], new_u):
                    labels[z] = u
                    S[t], S[u] = new_t, new_u
                    members[t].discard(z)
                    members[u].add(z)
                    ap_cache.pop(t, None)
                    ap_cache.pop(u, None)
                    moved += 1
                    break
        total += moved
        if moved == 0 or (deadline is not None and _time.time() > deadline):
            break
    return labels, total


_EVEN_W = 0.02   # evenness weight: 1 unit of band violation counts 50x more than 1 unit off the fair share


def _fair_shares(V, gcode, labels, T):
    """Fair share per territory and metric: its group's total / the group's
    territory count (group = state when the state toggle is on)."""
    G = int(gcode.max()) + 1
    tgroup = np.zeros(T, dtype=int)
    tgroup[labels] = gcode
    gt = np.zeros((G, V.shape[1]))
    np.add.at(gt, gcode, V)
    ng = np.bincount(tgroup, minlength=G)
    return gt[tgroup] / np.maximum(ng[tgroup], 1)[:, None]


def _combined_scores(S, lo, hi, k, targets):
    return _terr_scores(S, lo, hi, k) + _EVEN_W * (np.abs(S - targets) * k).sum(axis=1)


def _milp_balance(labels, zg, V, specs, gcode, comp, w, drive_cfg=None, rounds=25,
                  depth=2, time_limit=20, log=None, deadline=None):
    """Iterative MILP boundary trading: MILP round -> contiguity repair -> repeat
    until nothing is out of band or a round stops improving."""
    import time as _time
    lo, hi, k = _spec_arrays(specs)
    T = labels.max() + 1
    lat, lon = zg.lat, zg.lon
    targets = _fair_shares(V, gcode, labels, T)
    ring, d_ = 1, depth
    for r in range(rounds):
        scores = _terr_scores(_terr_sums(labels, V, T), lo, hi, k)
        if scores.sum() <= 1e-9:
            break
        total = _combined_scores(_terr_sums(labels, V, T), lo, hi, k, targets).sum()
        groups = np.unique(gcode[np.isin(labels, np.where(scores > 1e-9)[0])])
        moved = 0
        for g in groups:
            moved += _milp_round_group(labels, g, zg, V, specs, gcode, lat, lon, w, scores,
                                       drive_cfg, depth=d_, time_limit=time_limit, ring=ring, targets=targets)
        labels, rep = _repair_contiguity(labels, zg, gcode, comp, w)
        new_total = _combined_scores(_terr_sums(labels, V, T), lo, hi, k, targets).sum()
        if log is not None:
            log.append({"round": r + 1, "ring": ring, "depth": d_, "moved": moved, "repaired": rep,
                        "score_before": round(float(total), 4), "score_after": round(float(new_total), 4)})
        stalled = moved == 0 or new_total > total - 1e-3 * max(total, 1e-9)
        if stalled:
            # widen step by step: more territories in the trade (ring), then longer
            # chains so workload deep inside a territory can reach the border (depth)
            if ring < 3:
                ring, d_ = ring + 1, min(d_ + 1, 4)
            elif d_ < 8:
                d_ += 2
            else:
                break
        if deadline is not None and _time.time() > deadline:
            break
    return labels


def _greedy_swap_balance(labels, zg, V, specs, gcode, w, drive_cfg=None, max_moves=3000, deadline=None):
    """Greedy boundary swap: best single ZIP move per step. Contiguity-safe
    (cut vertices never move) and group/state-safe."""
    import time as _time
    lo, hi, k = _spec_arrays(specs)
    T = labels.max() + 1
    lat, lon = zg.lat, zg.lon
    S = _terr_sums(labels, V, T)
    sc = _terr_scores(S, lo, hi, k)
    Gnx = zg.nx_graph()
    members = {t: set(np.where(labels == t)[0].tolist()) for t in range(T)}
    ap = {t: set(nx.articulation_points(Gnx.subgraph(members[t]))) for t in range(T)}
    c_lat, c_lon = _weighted_centres(labels, lat, lon, w, T)
    drive_max = drive_hard = None
    if drive_cfg and drive_cfg.get("max") is not None:
        drive_max, drive_hard = float(drive_cfg["max"]), bool(drive_cfg.get("hard", False))

    def score_row(row):
        return float(((np.maximum(0.0, lo - row) + np.maximum(0.0, row - hi)) * k).sum())

    border = set()
    for v in range(zg.n):
        if any(labels[u] != labels[v] and gcode[u] == gcode[v] for u in zg.nbrs[v]):
            border.add(v)
    moves = 0
    while moves < max_moves:
        viol = set(np.where(sc > 1e-9)[0].tolist())
        if not viol:
            break
        if deadline is not None and _time.time() > deadline:
            break
        best = (1e-9, None, None, None)
        for z in border:
            c = int(labels[z])
            if len(members[c]) <= 1 or z in ap[c]:
                continue
            dests = {int(labels[u]) for u in zg.nbrs[z] if labels[u] != c and gcode[u] == gcode[z]}
            if c not in viol and not (dests & viol):
                continue
            for u in dests:
                if c not in viol and u not in viol:
                    continue
                if drive_hard and _hav_km(lat[z], lon[z], c_lat[u], c_lon[u]) * _DRIVE_CIRCUITY > drive_max:
                    continue
                delta = sc[c] + sc[u] - score_row(S[c] - V[z]) - score_row(S[u] + V[z])
                if delta > best[0]:
                    best = (delta, z, c, u)
        if best[1] is None:
            break
        _, z, c, u = best
        labels[z] = u
        S[c] -= V[z]
        S[u] += V[z]
        sc[c], sc[u] = score_row(S[c]), score_row(S[u])
        members[c].discard(z)
        members[u].add(z)
        for t in (c, u):
            ap[t] = set(nx.articulation_points(Gnx.subgraph(members[t])))
        for v in [z] + [int(x) for x in zg.nbrs[z]]:
            if any(labels[x] != labels[v] and gcode[x] == gcode[v] for x in zg.nbrs[v]):
                border.add(v)
            else:
                border.discard(v)
        moves += 1
    return labels


def _fragment_stats(labels, zg, comp, w):
    """Count territory pieces that are not the territory's main body.
    A piece that is a whole land mass (island/exclave with no land link inside
    its group) is unavoidable; any other extra piece is an avoidable fragment."""
    pieces, P, p_size, first, p_terr, main, whole = _territory_pieces(labels, zg, comp, w)
    avoidable, exclaves, frag_t, frag_zips = 0, 0, set(), 0
    for p in range(P):
        if main[p_terr[p]] == p:
            continue
        if whole[p]:
            exclaves += 1
        else:
            avoidable += 1
            frag_zips += int(p_size[p])
            frag_t.add(int(p_terr[p]))
    return avoidable, exclaves, frag_t, frag_zips


def _main_piece_mask(labels, zg, w, comp=None):
    """True for ZIPs in their territory's main land-connected body."""
    if comp is None:
        comp, _ = _label_components(zg.nbrs, zg.n, np.zeros(zg.n, dtype=int))
    pieces, P, _, _, _, main, _ = _territory_pieces(labels, zg, comp, w)
    keep = np.zeros(P, dtype=bool)
    keep[list(main.values())] = True
    return keep[pieces]


def _estimated_drive_km(labels, lat, lon, w, T, mask=None):
    """Per-territory max distance from the workload-weighted centre x circuity.
    With `mask` (e.g. _main_piece_mask) only land-connected ZIPs count, so an
    island exclave is not measured as an ocean 'drive'."""
    m = np.ones(len(labels), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    lab, la, lo_, ww = labels[m], lat[m], lon[m], w[m]
    c_lat, c_lon = _weighted_centres(lab, la, lo_, ww, T)
    d = _hav_km(la, lo_, c_lat[lab], c_lon[lab]) * _DRIVE_CIRCUITY
    out = np.zeros(T)
    np.maximum.at(out, lab, d)
    return out


def validate_alignment(df_final, constraints_cfg, primary_metric, enforce_state=True,
                       geo_ctx=None, shapefile_path=None, state_shapefile_path=None,
                       drive_km=None, drive_method=None, white_space_ok=False, state_groups=None):
    """Check an alignment against everything the front end promises.

    V0.14: with `white_space_ok` (state boundaries on + fixed count) ZIPs
    without a territory are reported as white space and the other checks run
    on the covered ZIPs. With the state toggle off, the share of ZIPs inside
    their territory's home state is reported (state lines are soft).

    Returns {"rows": [...], "summary": {...}}; each row has Check / Result /
    Detail. Result is Pass, Fail (hard), Soft miss, Warning, Off or Info."""
    ctx = geo_ctx or load_zip_geo_context(shapefile_path, state_shapefile_path, verbose=False)
    df = df_final.reset_index(drop=True)
    raw = pd.to_numeric(df["final_territory"], errors="coerce")
    unassigned_mask = (raw.isna() | (raw < 0)).to_numpy()
    unassigned = int(unassigned_mask.sum())
    rows = []

    def add(check, result, detail):
        rows.append({"Check": check, "Result": result, "Detail": detail})

    white_zips, white_pct = 0, 0.0
    if white_space_ok and unassigned:
        pm_all = df[primary_metric].to_numpy(float) if primary_metric in df.columns else np.zeros(len(df))
        white_zips = unassigned
        white_pct = 100.0 * float(pm_all[unassigned_mask].sum()) / max(float(pm_all.sum()), 1e-9)
        add("White space", "Info", f"{white_zips:,} of {len(df):,} ZIPs ({white_pct:.1f}% of {primary_metric}) "
            f"left without a territory to keep the territory count and the band along state lines")
        df = df[~unassigned_mask].reset_index(drop=True)
        raw = raw[~unassigned_mask].reset_index(drop=True)
        unassigned = 0
    zg = _ZipGraph(df, ctx)
    n = zg.n
    labels, raw_ids = pd.factorize(raw.fillna(-1))
    T = int(labels.max()) + 1

    add("Every ZIP assigned" if not white_zips else "Every covered ZIP assigned",
        "Pass" if unassigned == 0 else "Fail", f"{unassigned:,} of {n:,} ZIPs unassigned")

    nt = constraints_cfg.get("Num_Territories")
    if nt:
        ok = (nt.get("min") is None or T >= nt["min"]) and (nt.get("max") is None or T <= nt["max"])
        tag = " (auto)" if nt.get("auto") else ""
        add(f"Number of territories{tag}", "Pass" if ok else ("Fail" if nt.get("hard") else "Soft miss"),
            f"{T} territories; allowed [{nt.get('min')}, {nt.get('max')}]")

    st_arr = zg.state
    n_states = pd.Series(st_arr).groupby(labels).nunique()
    multi = int((n_states > 1).sum())
    pm_w0 = np.maximum(df[primary_metric].to_numpy(float), 0) if primary_metric in df.columns else np.zeros(n)
    st_codes0 = pd.factorize(st_arr)[0]
    in_home = st_codes0 == _home_states(labels, st_codes0, pm_w0, T)[labels]
    home_zip_pct = 100.0 * float(in_home.mean()) if n else 100.0
    home_wl_pct = 100.0 * float(pm_w0[in_home].sum()) / max(float(pm_w0.sum()), 1e-9)
    if enforce_state and state_groups:
        # V0.15: territory lines follow state lines - a state is split only when it
        # is big, small states stay whole, no territory holds parts of two split states
        per_state = pd.Series(labels).groupby(st_arr).nunique()
        split_states = set(per_state.index[per_state > 1])
        bad_small = sorted(split_states & set(state_groups.get("small_states", [])))
        _tt = pd.DataFrame({"t": labels, "s": st_arr})
        _tt = _tt[_tt["s"].isin(split_states)].groupby("t")["s"].nunique()
        bad_t = int((_tt > 1).sum())
        add("State boundaries (grouped)", "Pass" if not bad_small and bad_t == 0 else "Fail",
            f"Territory lines follow state lines: {len(split_states)} big states split inside, "
            f"{multi} of {T} territories combine whole states; "
            + ("no small state split" if not bad_small else f"small states split: {', '.join(bad_small)}")
            + ("" if bad_t == 0 else f"; {bad_t} territories hold parts of two split states"))
    elif enforce_state:
        add("State boundaries", "Pass" if multi == 0 else "Fail",
            f"{multi} of {T} territories span more than one state")
    else:
        add("State boundaries (soft)", "Off",
            f"Toggle off: state lines followed where balance allows; {multi} of {T} territories cross a state "
            f"line; {home_zip_pct:.1f}% of ZIPs ({home_wl_pct:.1f}% of {primary_metric}) are in their territory's home state")

    gkey = st_arr if enforce_state else np.full(n, "ALL")
    gcode = pd.factorize(gkey)[0]
    comp, _ = _label_components(zg.nbrs, n, gcode)
    pm_w = df[primary_metric].to_numpy(float) if primary_metric in df.columns else np.zeros(n)
    avoidable, exclaves, frag_t, frag_zips = _fragment_stats(labels, zg, comp, np.maximum(pm_w, 0))
    add("Contiguity", "Pass" if avoidable == 0 else "Fail",
        f"{len(frag_t)} territories have {avoidable} avoidable fragments ({frag_zips:,} ZIPs); "
        f"{exclaves} island/exclave pieces with no land link (unavoidable)")

    specs = _metric_specs(constraints_cfg, df, primary_metric)
    metric_summary = {}
    for sp in specs:
        s = pd.Series(df[sp["m"]].to_numpy(float)).groupby(labels).sum()
        below, above = int((s < sp["lo"]).sum()), int((s > sp["hi"]).sum())
        lb = 0
        if enforce_state and state_groups and sp["m"] == primary_metric:
            lb = int(state_groups.get("predicted_out", 0))
        elif enforce_state and sp["m"] == primary_metric:
            Ws = pd.Series(df[sp["m"]].to_numpy(float)).groupby(st_arr).sum()
            k_lo = np.maximum(1, np.ceil(Ws / sp["hi"]))
            k_hi = np.floor(Ws / sp["lo"]) if sp["lo"] > 0 else np.inf
            lb = int((k_lo > k_hi).sum())
        viol = below + above
        res = "Pass" if viol == 0 else ("Fail" if sp["hard"] else "Soft miss")
        det = (f"{T - viol}/{T} in [{sp['lo']:,.0f}, {sp['hi']:,.0f}]; {below} below, {above} above; "
               f"range {s.min():,.0f}-{s.max():,.0f}")
        if lb and state_groups:
            det += f"; {lb} expected by the state plan (whole states are lumpy)"
        elif lb:
            det += f"; at least {lb} unavoidable (states too small for the band)"
        add(f"{sp['m']} band ({'hard' if sp['hard'] else 'soft'})", res, det)
        metric_summary[sp["m"]] = {"in_band": T - viol, "below": below, "above": above,
                                   "unavoidable_lb": lb, "avoidable": max(0, viol - lb),
                                   "cv": float(s.std(ddof=0) / s.mean() * 100) if s.mean() > 0 else 0.0}

    drive = constraints_cfg.get("Max_Drive_KM")
    if drive_km is not None:
        dk = pd.Series(drive_km).reindex(np.asarray(raw_ids)).to_numpy(float)
        method_txt = drive_method or "provided"
    else:
        dk = _estimated_drive_km(labels, zg.lat, zg.lon, np.maximum(pm_w, 0), T,
                                 mask=_main_piece_mask(labels, zg, np.maximum(pm_w, 0)))
        method_txt = f"straight line x {_DRIVE_CIRCUITY}, islands excluded"
    if drive and drive.get("max") is not None:
        dv = int((np.nan_to_num(dk) > float(drive["max"])).sum())
        add(f"Max drive km ({'hard' if drive.get('hard') else 'soft'})",
            "Pass" if dv == 0 else ("Fail" if drive.get("hard") else "Soft miss"),
            f"{T - dv}/{T} within {float(drive['max']):,.0f} km; worst {np.nanmax(dk):,.0f} km ({method_txt})")

    s_pm = pd.Series(pm_w).groupby(labels).sum()
    zero = int((s_pm <= 0).sum())
    if zero:
        add("Zero-workload territories", "Warning",
            f"{zero} territories have no {primary_metric} (usually ZIP-only states like GU/AS/MP/VI)")

    summary = {"T": T, "unassigned": unassigned, "multi_state": multi,
               "white_zips": white_zips, "white_pct": white_pct,
               "home_state_zip_pct": home_zip_pct, "home_state_wl_pct": home_wl_pct,
               "avoidable_fragments": avoidable, "fragment_zips": frag_zips, "exclaves": exclaves,
               "metrics": metric_summary, "max_drive_km": float(np.nanmax(dk)), "zero_territories": zero}
    return {"rows": rows, "summary": summary}


# =========================================================
# 11. HIGH-LEVEL OPTIMIZER PIPELINE
# =========================================================

def run_optimizer_pipeline(
    df_prepared: pd.DataFrame,
    shapefile_path: str,
    constraints_cfg: dict,
    primary_metric: str = "Calls_KL",
    algorithm: str = "auto",
    algorithm_sequence: Optional[List[str]] = None,
    enforce_state_boundary: bool = True,
    state_shapefile_path: str = DEFAULT_STATE_SHP,
    dbscan_kwargs: Optional[dict] = None,
    verbose: bool = True,
    output_root: Optional[str] = None,
    balancer: str = "milp",
    write_map: bool = True,
    progress=None,
    use_road_network: bool = True,
    allow_white_space: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict, str, str]:
    """
    V0.12 pipeline - the single entry point the UI calls.

      Stage 0  feasibility check + auto Num_Territories (if not set)
      Stage 1  chained engine: plan -> seed (`algorithm`) -> contiguous growth
               -> balance (`balancer`) -> contiguity repair
      Stage 2  metrics, drive distance, pipeline checks (validate_alignment)
      Stage 3  output files (map HTML, territories.geojson, CSVs)

    `algorithm` only changes the seeding step ("auto" = DBSCAN density seeds).
    "auto_fallback" still runs the pre-V0.12 pipeline for comparison.
    Checks and warnings are returned in metrics["pipeline_checks"] and
    metrics["warnings"].
    """
    if algorithm == "auto_fallback":
        return _run_optimizer_pipeline_legacy(
            df_prepared, shapefile_path, constraints_cfg, primary_metric, algorithm,
            algorithm_sequence, enforce_state_boundary, state_shapefile_path,
            dbscan_kwargs, verbose, output_root,
        )
    say = progress or (lambda frac, msg: None)
    df = df_prepared.copy()
    constraints_cfg = {m: dict(c) for m, c in constraints_cfg.items() if c is not None}
    warnings_: List[str] = []

    # ── Stage 0: feasibility + auto Num_Territories ────────
    ranges = {
        m: (float(c["min"]), float(c["max"]))
        for m, c in constraints_cfg.items()
        if m in df.columns and c.get("min") is not None and c.get("max") is not None
    }
    if primary_metric not in ranges:
        raise ValueError(f"Primary metric '{primary_metric}' needs a min/max band.")
    feasible, _, (gmin, gmax), _ = feasibility_check(df, ranges)
    if "Num_Territories" not in constraints_cfg:
        constraints_cfg["Num_Territories"] = {
            "min": int(gmin), "max": int(max(gmin, gmax)), "hard": False, "auto": True,
        }
    if not feasible:
        warnings_.append(
            f"The metric bands cannot all hold at once: they need at least {gmin} territories "
            f"but at most {gmax}. Widen a band."
        )
    else:
        nt = constraints_cfg["Num_Territories"]
        if nt.get("max") is not None and nt["max"] < gmin:
            warnings_.append(
                f"Num_Territories max {nt['max']} is below the {gmin} territories needed to keep "
                f"every territory under the band maximum."
            )
        if nt.get("min") is not None and nt["min"] > gmax:
            warnings_.append(
                f"Num_Territories min {nt['min']} is above the {gmax} territories the band minimum allows."
            )
    if verbose:
        print(f"Feasibility: {gmin}-{gmax} territories; Num_Territories={constraints_cfg['Num_Territories']}")

    # ── Stage 1: chained engine ────────────────────────────
    engine = ChainedOptimizationEngine(
        df, constraints_cfg, primary_metric, shapefile_path=shapefile_path,
        state_shapefile_path=state_shapefile_path, enforce_state=enforce_state_boundary,
        balancer=balancer, allow_white=allow_white_space,
    )
    df_all = engine.run(phase1_method=algorithm, verbose=verbose,
                        dbscan_kwargs=dbscan_kwargs or {}, progress=say)
    warnings_ += engine.plan["notes"]
    # V0.14: white space (state boundaries on + fixed count) is kept out of the
    # territory metrics / map; it is reported and written to the assignments CSV
    _white = df_all["final_territory"].to_numpy() < 0
    df_final = df_all[~_white].reset_index(drop=True)
    final_graph = engine.graph if not _white.any() else _ZipGraph(df_final, engine.geo_ctx_used)
    white_info = {"zips": int(_white.sum())}
    if _white.any():
        pm_tot = float(df_all[primary_metric].sum())
        st_all = df_all.groupby("state")["white_space"].agg(["all", "any"])
        white_info.update({
            "workload": float(df_all.loc[_white, primary_metric].sum()),
            "workload_pct": 100.0 * float(df_all.loc[_white, primary_metric].sum()) / max(pm_tot, 1e-9),
            "states_whole": sorted(st_all.index[st_all["all"]].tolist()),
            "states_partial": sorted(st_all.index[st_all["any"] & ~st_all["all"]].tolist()),
        })
        white_info["states_text"] = (", ".join(white_info["states_whole"]) or "none") + (
            f"; remote ZIPs left in {len(white_info['states_partial'])} covered states"
            if white_info["states_partial"] else "")
    if constraints_cfg["Num_Territories"].get("auto"):
        # report the state-aware range the plan actually worked within
        a_lo, a_hi = engine.plan["auto_range"]
        constraints_cfg["Num_Territories"].update({"min": min(a_lo, engine.plan["T"]),
                                                   "max": max(a_hi, engine.plan["T"])})

    # ── Stage 2: metrics, drive distance, checks ───────────
    say(0.85, "Computing metrics and pipeline checks...")
    territory_summary, metrics = recompute_metrics_and_summary(
        df_final, constraints_cfg=constraints_cfg, primary_metric=primary_metric
    )
    dom_state = df_final.groupby("final_territory")["state"].agg(lambda s: s.value_counts().index[0])
    if engine.report.get("grouped"):
        # V0.15: a territory may combine whole states - list them, biggest workload first
        _wl = df_final.groupby(["final_territory", "state"])[primary_metric].sum().reset_index()
        _wl = _wl.sort_values(["final_territory", primary_metric], ascending=[True, False])
        dom_state = _wl.groupby("final_territory")["state"].agg(lambda s: "+".join(s))
    territory_summary.insert(1, "state", territory_summary["final_territory"].map(dom_state))

    drive_cfg = constraints_cfg.get("Max_Drive_KM")
    drive_series, drive_method = None, None
    if drive_cfg is not None:
        if use_road_network:
            try:
                drive_series = compute_max_drive_km_per_territory(df_final)
            except Exception:
                drive_series = None
            if drive_series is not None:
                drive_method = "road network (OpenStreetMap)"
        if drive_series is None:
            lab = df_final["final_territory"].to_numpy()
            T = int(lab.max()) + 1
            w_pm = np.maximum(df_final[primary_metric].to_numpy(float), 0)
            est = _estimated_drive_km(lab, df_final["latitude"].to_numpy(float),
                                      df_final["longitude"].to_numpy(float), w_pm, T,
                                      mask=_main_piece_mask(lab, final_graph, w_pm))
            drive_series = pd.Series(est, index=pd.Index(range(T), name="final_territory"))
            drive_method = f"estimate (straight line x {_DRIVE_CIRCUITY}, islands excluded)"
        drive_series = drive_series.rename("Max_Drive_KM")
        drive_series.index.name = "final_territory"
        territory_summary = territory_summary.merge(drive_series, left_on="final_territory",
                                                    right_index=True, how="left")
        df_final = df_final.merge(drive_series, left_on="final_territory", right_index=True, how="left")
        s = territory_summary["Max_Drive_KM"].astype(float)
        dmax = drive_cfg.get("max")
        n_over = int((s > float(dmax)).sum()) if dmax is not None else 0
        metrics["per_metric"]["Max_Drive_KM"] = {
            "min": float(s.min()), "max": float(s.max()), "mean": float(s.mean()),
            "std": float(s.std(ddof=0)), "cv_percent": float(s.std(ddof=0) / s.mean() * 100) if s.mean() else 0.0,
            "num_territories": int(len(s)), "num_violating_min": 0, "num_violating_max": n_over,
        }
        if drive_cfg.get("hard") and n_over:
            metrics["hard_constraints_satisfied"] = False
            metrics["hard_violation_messages"].append(f"- Max_Drive_KM: {n_over} territories over {dmax}")

    checks = validate_alignment(df_all, constraints_cfg, primary_metric,
                                enforce_state=enforce_state_boundary, geo_ctx=engine.geo_ctx_used,
                                drive_km=drive_series, drive_method=drive_method,
                                white_space_ok=bool(engine.plan.get("white_mode")),
                                state_groups=engine.report.get("state_group_check"))
    metrics["white_space"] = white_info
    metrics["pipeline_checks"] = checks["rows"]
    metrics["check_summary"] = checks["summary"]
    metrics["warnings"] = warnings_
    metrics["engine_report"] = engine.report
    metrics["drive_method"] = drive_method
    metrics["all_hard_checks_pass"] = not any(r["Result"] == "Fail" for r in checks["rows"])
    metrics["constraints_used"] = constraints_cfg

    # ── Stage 3: output files ──────────────────────────────
    say(0.92, "Writing output files...")
    if output_root:
        output_dir = os.path.join(output_root, f"territory_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(output_dir, exist_ok=True)
    else:
        output_dir = new_output_dir("territory_output")   # V0.13: per-run folder under OUTPUT_ROOT

    # V0.13: every mapped metric column is summarised, whatever its name
    internal = {"zip", "latitude", "longitude", "Terr", "final_territory", "state", "state_fips",
                "cluster", "Terr_label", "Max_Drive_KM", "white_space"}
    data_metrics = [c for c in df_final.columns if c not in internal and pd.api.types.is_numeric_dtype(df_final[c])]
    extra = [c for c in data_metrics if c not in territory_summary.columns]
    if extra:
        sums = df_final.groupby("final_territory")[extra].sum()
        territory_summary = territory_summary.merge(sums, left_on="final_territory", right_index=True, how="left")

    html_path = None
    if write_map:
        html_path = os.path.join(output_dir, "territory_map_espatial.html")
        try:
            _, gdf_terr, _ = create_territory_map(
                df_final, shapefile_path,
                constraint_text=_constraints_to_text(constraints_cfg),
                output_html=html_path, show_zip_points=True,
                constraints_cfg=constraints_cfg, primary_metric=primary_metric,
            )
            gj = gdf_terr.drop(columns=[c for c in ("ZCTA5CE10", "zip") if c in gdf_terr.columns])
            gj = gj.merge(territory_summary[["final_territory", "state"]], on="final_territory", how="left")
            gj.to_file(os.path.join(output_dir, "territories.geojson"), driver="GeoJSON")
        except Exception as e:
            metrics["warnings"].append(f"Map could not be drawn ({e}); the CSV outputs are complete.")
            html_path = None if not os.path.exists(html_path) else html_path

    asgn_cols = ["zip", "final_territory", "state"] + [
        c for c in (["Terr", "latitude", "longitude"] + data_metrics + ["Max_Drive_KM"])
        if c in df_final.columns
    ]
    out_all = df_all.drop(columns=[c for c in ("Max_Drive_KM",) if c in df_all.columns])
    if "Max_Drive_KM" in df_final.columns:
        out_all = out_all.merge(df_final[["zip", "Max_Drive_KM"]], on="zip", how="left")
    out_all = out_all[[c for c in asgn_cols if c in out_all.columns]].copy()
    if _white.any():
        out_all["final_territory"] = out_all["final_territory"].astype(object)
        out_all.loc[out_all["final_territory"].astype(int) < 0, "final_territory"] = "WHITE SPACE"
    out_all.to_csv(os.path.join(output_dir, "zip_territory_assignments.csv"), index=False)
    territory_summary.to_csv(os.path.join(output_dir, "territory_summary.csv"), index=False)
    pd.DataFrame(checks["rows"]).to_csv(os.path.join(output_dir, "pipeline_checks.csv"), index=False)
    say(1.0, "Done")
    return df_final, territory_summary, metrics, output_dir, html_path


def _run_optimizer_pipeline_legacy(
    df_prepared: pd.DataFrame,
    shapefile_path: str,
    constraints_cfg: dict,
    primary_metric: str = "Calls_KL",
    algorithm: str = "auto",
    algorithm_sequence: Optional[List[str]] = None,
    enforce_state_boundary: bool = True,
    state_shapefile_path: str = DEFAULT_STATE_SHP,
    dbscan_kwargs: Optional[dict] = None,
    verbose: bool = True,
    output_root: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict, str, str]:

    df = df_prepared.copy()
    dbscan_kwargs = dbscan_kwargs or {}

    # ── Stage 0: Feasibility check + auto-NT (from Operative_code) ──
    _ranges = {
        m: (float(cfg["min"]), float(cfg["max"]))
        for m, cfg in constraints_cfg.items()
        if m in df.columns and cfg.get("min") is not None and cfg.get("max") is not None
    }
    if _ranges:
        _feasible, _per_m, (_gmin, _gmax), _totals = feasibility_check(df, _ranges)
        if verbose:
            print(f"Feasibility: gmin={_gmin}, gmax={_gmax}, feasible={_feasible}")
        # Auto-add Num_Territories if not specified, using feasible range
        _nt = constraints_cfg.get("Num_Territories")
        if _nt is None:
            constraints_cfg = dict(constraints_cfg)
            constraints_cfg["Num_Territories"] = {
                "min": int(_gmin),
                "max": max(int(_gmax), int(_gmin) + 20),
                "hard": True,
            }
        elif _nt.get("min", 0) < _gmin:
            constraints_cfg = dict(constraints_cfg)
            constraints_cfg["Num_Territories"] = dict(_nt)
            constraints_cfg["Num_Territories"]["min"] = int(_gmin)

    # ── Stage 1: Algorithm selection & clustering ──────────
    if algorithm == "auto":
        # Chained pipeline: Phase 1 (Hierarchical) → Phase 2 (Graph contiguity) → Phase 3 (local MILP)
        engine = ChainedOptimizationEngine(
            df, constraints_cfg, primary_metric, shapefile_path=shapefile_path,
        )
        df_final = engine.run(
            phase1_method="hierarchical", verbose=verbose, dbscan_kwargs=dbscan_kwargs,
        )
    elif algorithm == "auto_fallback":
        # Legacy competition mode: try each algo, pick best
        orchestrator = TerritoryOptimizationOrchestrator(
            df, constraints_cfg, primary_metric, shapefile_path=shapefile_path,
        )
        seq      = algorithm_sequence or ["hierarchical", "graph", "milp"]
        df_final = orchestrator.solve_with_fallback(
            algorithm_sequence=seq, verbose=verbose, dbscan_kwargs=dbscan_kwargs,
        )
    elif algorithm in ("kmeans", "hierarchical", "dbscan", "voronoi", "graph", "milp"):
        # User selected a specific Phase 1 seed → run chained pipeline with that seed
        engine = ChainedOptimizationEngine(
            df, constraints_cfg, primary_metric, shapefile_path=shapefile_path,
        )
        df_final = engine.run(
            phase1_method=algorithm, verbose=verbose, dbscan_kwargs=dbscan_kwargs,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    # ── Stage 2: Contiguity enforcement ────────────────────
    df_final = enforce_contiguity(df_final, shapefile_path, verbose=verbose)

    # ── Stage 3: State boundary enforcement + rebalance ────
    if enforce_state_boundary:
        try:
            df_before_state = df_final.copy()
            df_final = attach_state_to_df(df_final, shapefile_path, state_shapefile_path)
            df_final = enforce_state_boundaries(df_final, verbose=verbose)
            df_final = rebalance_state_split_territories(
                df_before_state, df_final,
                constraints_cfg=constraints_cfg,
                primary_metric=primary_metric,
                verbose=verbose,
            )
        except Exception as e:
            if verbose:
                print(f"⚠ State enforcement failed: {e}")

    # Safety: ensure no NaN in final_territory after state enforcement
    if df_final["final_territory"].isna().any():
        df_final["final_territory"] = df_final["final_territory"].fillna(-1)
    df_final["final_territory"] = df_final["final_territory"].astype(int)

    # ── Stage 4: Recompute after state enforcement ─────────
    territory_summary, metrics = recompute_metrics_and_summary(
        df_final, constraints_cfg=constraints_cfg, primary_metric=primary_metric
    )

    # ── Stage 5: Enforce territory count constraint ────────
    df_final = enforce_num_territories(
        df_final, constraints_cfg=constraints_cfg,
        primary_metric=primary_metric, verbose=verbose,
    )

    # ── Stage 6: Final recompute after NT enforcement ──────
    territory_summary, metrics = recompute_metrics_and_summary(
        df_final, constraints_cfg=constraints_cfg, primary_metric=primary_metric
    )

    # ── Stage 6.5: Boundary-swap refinement (final polish) ─
    df_final = boundary_swap_refine(
        df_final, constraints_cfg=constraints_cfg,
        primary_metric=primary_metric, shapefile_path=shapefile_path,
        max_iterations=500, verbose=verbose,
    )
    # Re-run contiguity check after swaps (safety net)
    df_final = enforce_contiguity(df_final, shapefile_path, verbose=False)
    df_final["final_territory"] = df_final["final_territory"].fillna(-1).astype(int)
    territory_summary, metrics = recompute_metrics_and_summary(
        df_final, constraints_cfg=constraints_cfg, primary_metric=primary_metric
    )

    # ── Stage 7: Driving distance (if constraint active) ───
    if "Max_Drive_KM" in constraints_cfg:
        max_drive_series = compute_max_drive_km_per_territory(df_final)
        if max_drive_series is not None:
            df_final = df_final.merge(
                max_drive_series, left_on="final_territory", right_index=True, how="left"
            )
            territory_summary = territory_summary.merge(
                max_drive_series, left_on="final_territory", right_index=True, how="left"
            )

    # ── Stage 8: Output files ──────────────────────────────
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (os.path.join(output_root, f"territory_output_{timestamp}") if output_root
                  else new_output_dir("territory_output"))
    os.makedirs(output_dir, exist_ok=True)

    html_path = os.path.join(output_dir, "territory_map_espatial.html")
    create_territory_map(
        df_final, shapefile_path,
        constraint_text=_constraints_to_text(constraints_cfg),
        output_html=html_path, show_zip_points=True,
        constraints_cfg=constraints_cfg, primary_metric=primary_metric,
    )

    asgn_cols = ["zip", "final_territory"] + [
        c for c in ["Calls_KL", "Workload_Index", "Calculated_Workload_Index",
                    "Targets", "Top_Targets", "latitude", "longitude", "Terr", "Max_Drive_KM"]
        if c in df_final.columns
    ]
    df_final[asgn_cols].to_csv(os.path.join(output_dir, "zip_territory_assignments.csv"), index=False)
    territory_summary.to_csv(os.path.join(output_dir, "territory_summary.csv"), index=False)

    return df_final, territory_summary, metrics, output_dir, html_path



# ═══════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════
#
#   12–13. STREAMLIT UI  (ENTERPRISE PHARMA DASHBOARD)
#
#   Design System:
#     Background: #F5F6F8   Card: #FFFFFF
#     Accent Orange: #F47B20   Accent Dark: #D8650F
#     Text Primary: #1E293B   Text Secondary: #64748B
#     Borders: #E2E8F0       Header BG: #F8F9FB
#     Violation BG: #FFF4EB   Success BG: #F0FAF4
#
#   Layout: Single-page linear scroll, no module selector,
#           no tabs. Header > Upload/Config > Baseline KPIs >
#           Optimized KPIs + Disruption > Map > Audit Tables >
#           Charts > Download.
#
# ═══════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════


# ------------------------------------------------------------------
# DESIGN TOKENS
# ------------------------------------------------------------------
_C = {
    "bg":        "#F5F6F8",
    "card":      "#FFFFFF",
    "accent":    "#F47B20",
    "accent_dk": "#D8650F",
    "accent_lt": "#FFF4EB",
    "txt":       "#1E293B",
    "txt2":      "#64748B",
    "border":    "#E2E8F0",
    "hdr_bg":    "#F8F9FB",
    "green":     "#16A34A",
    "green_bg":  "#F0FAF4",
    "red":       "#DC2626",
    "red_bg":    "#FEF2F2",
}


# ------------------------------------------------------------------
# GLOBAL CSS
# ------------------------------------------------------------------
_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

/* ── Root ──────────────────────────────────────────────── */
html, body, .stApp {{
    background-color: {_C['bg']} !important;
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}}
.stApp * {{
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}}
/* Override font-family on Streamlit's Material icon elements so the icon
   glyphs render properly instead of showing raw icon names like
   "arrow_drop_down" or "keyboard_arrow_right" as plain text. */
.stApp [data-testid="stIconMaterial"],
.stApp span[class*="material-symbols"],
.stApp span[class*="MaterialIcon"],
.stApp i.material-icons,
.stApp i.material-symbols-outlined,
.stApp i.material-symbols-rounded {{
    font-family: "Material Symbols Rounded", "Material Symbols Outlined", "Material Icons" !important;
    font-feature-settings: "liga" !important;
}}

/* ── Sidebar ──────────────────────────────────────────── */
section[data-testid="stSidebar"] {{
    background: {_C['card']} !important;
    border-right: 1px solid {_C['border']};
}}
section[data-testid="stSidebar"] * {{
    color: {_C['txt']} !important;
}}
section[data-testid="stSidebar"] label {{
    font-size: 13px !important;
    font-weight: 500 !important;
    color: {_C['txt2']} !important;
}}

/* ── Top header ───────────────────────────────────────── */
.ps-top-bar {{
    background: {_C['card']};
    border-bottom: 1px solid {_C['border']};
    padding: 14px 32px;
    display: flex;
    align-items: center;
    gap: 18px;
    margin: -1rem -1rem 28px -1rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}}
.ps-top-bar img {{
    height: 34px;
    width: auto;
}}
.ps-top-bar .title {{
    font-size: 19px;
    font-weight: 700;
    color: {_C['txt']};
    letter-spacing: -0.3px;
}}
.ps-top-bar .sub {{
    font-size: 12px;
    color: {_C['txt2']};
    margin-top: 1px;
}}
.ps-top-bar .right-tag {{
    margin-left: auto;
    font-size: 11px;
    font-weight: 600;
    color: {_C['accent']};
    background: {_C['accent_lt']};
    border: 1px solid {_C['accent']};
    border-radius: 6px;
    padding: 4px 12px;
    letter-spacing: 0.3px;
    text-transform: uppercase;
}}

/* ── Section headers ──────────────────────────────────── */
.sec-title {{
    font-size: 15px;
    font-weight: 700;
    color: {_C['txt']};
    margin: 32px 0 16px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid {_C['accent']};
    display: inline-block;
}}

/* ── KPI card ─────────────────────────────────────────── */
.kpi-card {{
    background: {_C['card']};
    border: 1px solid {_C['border']};
    border-radius: 10px;
    padding: 20px 22px 18px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    position: relative;
}}
.kpi-label {{
    font-size: 12px;
    font-weight: 500;
    color: {_C['txt2']};
    margin-bottom: 6px;
    letter-spacing: 0.2px;
    display: flex;
    align-items: center;
    gap: 6px;
}}
.kpi-number {{
    font-size: 28px;
    font-weight: 700;
    color: {_C['txt']};
    line-height: 1.1;
}}
.kpi-number .sub {{
    font-size: 13px;
    font-weight: 400;
    color: {_C['txt2']};
    margin-left: 3px;
}}
.kpi-card.accent {{ border-top: 3px solid {_C['accent']}; }}
.kpi-card.warn   {{ border-top: 3px solid {_C['accent']}; background: {_C['accent_lt']}; }}
.kpi-card.ok     {{ border-top: 3px solid {_C['green']}; }}
.kpi-card.critical {{ border-top: 3px solid #DC2626; background: #FEF2F2; }}

/* ── KPI info tooltip ─────────────────────────────────── */
.kpi-info {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    border: 1.5px solid {_C['border']};
    background: {_C['bg']};
    color: {_C['txt2']};
    font-size: 10px;
    font-weight: 700;
    font-style: normal;
    cursor: help;
    position: relative;
    flex-shrink: 0;
    line-height: 1;
}}
.kpi-info:hover {{
    border-color: {_C['accent']};
    color: {_C['accent']};
    background: {_C['accent_lt']};
}}
.kpi-info .kpi-tip {{
    visibility: hidden;
    opacity: 0;
    position: absolute;
    bottom: calc(100% + 8px);
    left: 50%;
    transform: translateX(-50%);
    background: {_C['txt']};
    color: white;
    font-size: 11px;
    font-weight: 400;
    font-style: normal;
    line-height: 1.4;
    padding: 8px 12px;
    border-radius: 6px;
    white-space: nowrap;
    max-width: 260px;
    white-space: normal;
    z-index: 100;
    pointer-events: none;
    transition: opacity 0.15s, visibility 0.15s;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
}}
.kpi-info .kpi-tip::after {{
    content: '';
    position: absolute;
    top: 100%;
    left: 50%;
    transform: translateX(-50%);
    border: 5px solid transparent;
    border-top-color: {_C['txt']};
}}
.kpi-info:hover .kpi-tip {{
    visibility: visible;
    opacity: 1;
}}

/* ── Disruption badge ─────────────────────────────────── */
.disrupt-row {{
    display: flex;
    align-items: center;
    gap: 24px;
    background: {_C['card']};
    border: 1px solid {_C['border']};
    border-left: 4px solid {_C['accent']};
    border-radius: 10px;
    padding: 18px 28px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    margin: 8px 0;
}}
.disrupt-row .big {{
    font-size: 30px;
    font-weight: 700;
    color: {_C['accent']};
    line-height: 1;
}}
.disrupt-row .lbl {{
    font-size: 12px;
    color: {_C['txt2']};
    margin-top: 2px;
}}
.disrupt-row .sep {{
    width: 1px;
    height: 44px;
    background: {_C['border']};
}}

/* ── Module cards (landing) ───────────────────────────── */
.mod-card {{
    background: {_C['card']};
    border: 1px solid {_C['border']};
    border-radius: 10px;
    padding: 32px 24px 24px;
    text-align: center;
    transition: all .2s;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    min-height: 200px;
}}
.mod-card:hover {{
    border-color: {_C['accent']};
    box-shadow: 0 4px 16px rgba(244,123,32,0.10);
}}
.mod-card h3 {{
    margin: 12px 0 8px;
    font-size: 17px;
    font-weight: 700;
    color: {_C['txt']};
}}
.mod-card p {{
    margin: 0;
    font-size: 13px;
    color: {_C['txt2']};
    line-height: 1.5;
}}

/* ── OR pill ──────────────────────────────────────────── */
.or-wrap {{
    display: flex;
    align-items: center;
    justify-content: center;
    height: 100%;
    min-height: 200px;
}}
.or-wrap span {{
    background: {_C['bg']};
    border: 1px solid {_C['border']};
    color: {_C['txt2']};
    font-weight: 700;
    font-size: 11px;
    padding: 6px 14px;
    border-radius: 20px;
}}

/* ── Breadcrumb ───────────────────────────────────────── */
.crumb {{
    font-size: 12px;
    color: {_C['txt2']};
    margin-bottom: 16px;
}}
.crumb b {{ color: {_C['accent']}; }}

/* ── Map container ────────────────────────────────────── */
.map-frame {{
    border: 1px solid {_C['border']};
    border-radius: 10px;
    overflow: hidden;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}}

/* ── Buttons ──────────────────────────────────────────── */
.stButton > button {{
    background: {_C['accent']} !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    padding: 10px 22px !important;
    font-size: 13px !important;
    transition: all .15s !important;
    box-shadow: 0 2px 6px rgba(244,123,32,0.20) !important;
}}
/* Force white + bold on ALL child elements (p, div, span) inside buttons
   because newer Streamlit wraps label text in nested elements that
   inherit the dark text color from .stApp * universal rule. */
.stButton > button *,
.stButton > button p,
.stButton > button div,
.stButton > button span {{
    color: white !important;
    font-weight: 700 !important;
}}
.stButton > button:hover {{
    background: {_C['accent_dk']} !important;
    box-shadow: 0 4px 12px rgba(244,123,32,0.28) !important;
}}
.stButton > button:hover *,
.stButton > button:hover p,
.stButton > button:hover div,
.stButton > button:hover span {{
    color: white !important;
}}
.stDownloadButton > button {{
    background: {_C['card']} !important;
    color: {_C['accent']} !important;
    border: 1.5px solid {_C['accent']} !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-size: 12px !important;
}}
.stDownloadButton > button *,
.stDownloadButton > button p,
.stDownloadButton > button div,
.stDownloadButton > button span {{
    color: {_C['accent']} !important;
    font-weight: 700 !important;
}}
.stDownloadButton > button:hover {{
    background: {_C['accent']} !important;
    color: white !important;
}}
.stDownloadButton > button:hover *,
.stDownloadButton > button:hover p,
.stDownloadButton > button:hover div,
.stDownloadButton > button:hover span {{
    color: white !important;
}}

/* ── Sidebar labels ───────────────────────────────────── */
.sb-hdr {{
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: {_C['txt2']};
    margin: 20px 0 6px 0;
    padding-top: 12px;
    border-top: 1px solid {_C['border']};
}}

/* ── Streamlit metric override ────────────────────────── */
div[data-testid="metric-container"] {{
    background: {_C['card']} !important;
    border: 1px solid {_C['border']};
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03);
}}
div[data-testid="metric-container"] label {{
    color: {_C['txt2']} !important;
    font-size: 12px !important;
}}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    color: {_C['txt']} !important;
    font-weight: 700 !important;
}}

/* ── Tabs ─────────────────────────────────────────────── */
div[data-testid="stTabs"] button {{
    font-weight: 600 !important;
    color: {_C['txt2']} !important;
    font-size: 13px !important;
}}
div[data-testid="stTabs"] button[aria-selected="true"] {{
    color: {_C['accent']} !important;
    border-bottom: 3px solid {_C['accent']} !important;
}}

/* ── DataFrames / Tables — force light theme ──────────── */
.stDataFrame {{
    border-radius: 8px !important;
    overflow: hidden;
}}
.stDataFrame [data-testid="stDataFrameResizable"],
.stDataFrame div[class*="glideDataEditor"],
.stDataFrame [data-testid="StyledDataFrameDataCell"],
.stDataFrame [data-testid="StyledDataFrameRowHeader"],
.stDataFrame [data-testid="StyledDataFrameColumnHeader"],
.stDataFrame .dvn-scroller,
.stDataFrame canvas + div {{
    background-color: {_C['card']} !important;
    color: {_C['txt']} !important;
}}

/* ── Upload area — white bg, orange button ────────────── */
[data-testid="stFileUploader"] section {{
    border: 2px dashed {_C['border']} !important;
    border-radius: 8px !important;
    background: {_C['bg']} !important;
}}
[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section span {{
    color: {_C['txt2']} !important;
}}
[data-testid="stFileUploader"] button {{
    background: {_C['accent']} !important;
    color: white !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 12px !important;
}}
[data-testid="stFileUploader"] button:hover {{
    background: {_C['accent_dk']} !important;
}}
/* File info row (filename, size, X button) */
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {{
    background: {_C['bg']} !important;
    border: 1px solid {_C['border']} !important;
    border-radius: 6px !important;
    color: {_C['txt']} !important;
}}
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] * {{
    color: {_C['txt']} !important;
}}
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button {{
    background: transparent !important;
    color: {_C['txt2']} !important;
}}

/* ── Text inputs — force light background everywhere ───── */
input[type="text"],
.stTextInput input,
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] .stTextInput input,
section[data-testid="stSidebar"] input[type="text"],
section[data-testid="stSidebar"] [data-baseweb="input"] input,
section[data-testid="stSidebar"] [data-baseweb="base-input"] {{
    background-color: {_C['card']} !important;
    color: {_C['txt']} !important;
    border: 1px solid {_C['border']} !important;
    border-radius: 6px !important;
    font-size: 13px !important;
    -webkit-text-fill-color: {_C['txt']} !important;
}}
section[data-testid="stSidebar"] [data-baseweb="base-input"] {{
    background-color: {_C['card']} !important;
}}
.stTextInput input:focus,
section[data-testid="stSidebar"] .stTextInput input:focus,
section[data-testid="stSidebar"] input:focus {{
    border-color: {_C['accent']} !important;
    box-shadow: 0 0 0 1px {_C['accent']}33 !important;
}}

/* ── Number inputs — light background ─────────────────── */
.stNumberInput input,
section[data-testid="stSidebar"] .stNumberInput input {{
    background-color: {_C['card']} !important;
    color: {_C['txt']} !important;
    border: 1px solid {_C['border']} !important;
    border-radius: 6px !important;
}}

/* ── Select boxes — light background ──────────────────── */
.stSelectbox [data-baseweb="select"],
section[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"],
.stMultiSelect [data-baseweb="select"],
section[data-testid="stSidebar"] .stMultiSelect [data-baseweb="select"] {{
    background-color: {_C['card']} !important;
    border-color: {_C['border']} !important;
    border-radius: 6px !important;
}}
.stSelectbox [data-baseweb="select"] *,
section[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] *,
.stMultiSelect [data-baseweb="select"] *,
section[data-testid="stSidebar"] .stMultiSelect [data-baseweb="select"] * {{
    color: {_C['txt']} !important;
}}
/* Dropdown menu */
[data-baseweb="popover"], [data-baseweb="menu"],
[data-baseweb="popover"] ul, [data-baseweb="menu"] ul {{
    background-color: {_C['card']} !important;
    border: 1px solid {_C['border']} !important;
}}
[data-baseweb="popover"] li, [data-baseweb="menu"] li {{
    color: {_C['txt']} !important;
    background-color: {_C['card']} !important;
}}
[data-baseweb="popover"] li:hover, [data-baseweb="menu"] li:hover {{
    background-color: {_C['bg']} !important;
}}

/* ── Toggle / checkbox — accent color ─────────────────── */
section[data-testid="stSidebar"] [data-testid="stCheckbox"] label span,
.stCheckbox label span {{
    color: {_C['txt']} !important;
}}

/* ── Slider — accent track ────────────────────────────── */
section[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[role="slider"] {{
    background-color: {_C['accent']} !important;
}}
section[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[data-testid="stThumbValue"] {{
    color: {_C['txt']} !important;
}}

/* ── Caption text ─────────────────────────────────────── */
section[data-testid="stSidebar"] .stCaption, .stCaption {{
    color: {_C['txt2']} !important;
}}

/* ── Info / success / warning boxes ───────────────────── */
section[data-testid="stSidebar"] .stAlert {{
    background-color: {_C['accent_lt']} !important;
    color: {_C['txt']} !important;
    border: 1px solid {_C['accent']} !important;
}}
section[data-testid="stSidebar"] .stAlert * {{
    color: {_C['txt']} !important;
}}

/* ── Alerts (main area) ───────────────────────────────── */
.stAlert {{ border-radius: 8px !important; }}

/* ── Expander ─────────────────────────────────────────── */
.streamlit-expanderHeader {{ font-weight: 600 !important; color: {_C['txt']} !important; }}

/* ── Progress ─────────────────────────────────────────── */
.stProgress > div > div {{ background-color: {_C['accent']} !important; }}

/* ── General text ─────────────────────────────────────── */
.stMarkdown p, .stMarkdown li, .stMarkdown span {{ color: {_C['txt']}; }}
h1, h2, h3, h4 {{ color: {_C['txt']} !important; }}

/* ── Hide Streamlit chrome ────────────────────────────── */
#MainMenu {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
footer {{ visibility: hidden; }}

html {{ scroll-behavior: smooth; }}

/* ── Page footer / trademark ──────────────────────────── */
.ps-footer {{
    margin-top: 48px;
    padding: 20px 0 12px;
    border-top: 1px solid {_C['border']};
    text-align: center;
    font-size: 11px;
    color: {_C['txt2']};
    line-height: 1.6;
    letter-spacing: 0.1px;
}}
.ps-footer .tm {{
    color: {_C['txt']};
    font-weight: 600;
}}
</style>
"""


# ------------------------------------------------------------------
# UI HELPERS
# ------------------------------------------------------------------

def _force_light_theme():
    """The design is light-only. Without a .streamlit/config.toml where
    `streamlit run` is started, Streamlit follows the browser's dark mode and
    the sidebar widgets turn dark-on-dark. Set the light theme for this server
    (Streamlit sends the theme at the start of every run) and rerun once."""
    try:
        from streamlit import config as _stc
        if _stc.get_option("theme.base") == "light":
            return
        _stc.set_option("theme.base", "light")
    except Exception:
        return
    if not st.session_state.get("_light_theme_rerun"):
        st.session_state["_light_theme_rerun"] = True
        st.rerun()


def _logo_b64() -> str:
    for p in [os.path.join(APP_DIR, "logo.png"), os.path.join(APP_DIR, "Pharmsight_Logo.png")]:
        try:
            with open(p, "rb") as f:
                return base64.b64encode(f.read()).decode()
        except Exception:
            continue
    return ""


def _header():
    logo = _logo_b64()
    logo_tag = f'<img src="data:image/png;base64,{logo}" alt="PharmSight">' if logo else (
        f'<span style="font-size:15px;font-weight:800;letter-spacing:1.5px;color:{_C["accent"]};">PHARMSIGHT</span>'
    )
    st.markdown(f"""
    <div class="ps-top-bar">
      {logo_tag}
      <div>
        <div class="title">Territory Alignment Accelerator</div>
        <div class="sub">PharmSight Research &amp; Analytics</div>
      </div>
      <div class="right-tag">Health Check &amp; Optimization</div>
    </div>
    """, unsafe_allow_html=True)


def _sec(title: str, tip: str = ""):
    info_html = ""
    if tip:
        info_html = (
            f' <span class="kpi-info" style="vertical-align:middle;margin-left:6px;">'
            f'i<span class="kpi-tip">{tip}</span></span>'
        )
    st.markdown(f'<div class="sec-title">{title}{info_html}</div>', unsafe_allow_html=True)


def _footer():
    """Render trademark footer at the bottom of every page."""
    year = datetime.now().year
    st.markdown(f"""
    <div class="ps-footer">
      <span class="tm">Territory Alignment Accelerator</span> is a proprietary product of
      <span class="tm">PharmSight Research &amp; Analytics</span>.<br>
      &copy; {year} PharmSight Research &amp; Analytics. All rights reserved.
      Unauthorized reproduction or distribution is prohibited.<br>
      <span style="color:{_C['txt2']};">PharmSight&trade; and Territory Alignment Accelerator&trade; are trademarks of PharmSight Research &amp; Analytics.</span>
    </div>
    """, unsafe_allow_html=True)


def _kpi(label: str, value, cls: str = "accent", tip: str = ""):
    info_html = ""
    if tip:
        info_html = f'<span class="kpi-info">i<span class="kpi-tip">{tip}</span></span>'
    st.markdown(f"""
    <div class="kpi-card {cls}">
      <div class="kpi-label">{label}{info_html}</div>
      <div class="kpi-number">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def _clean_map_html(html_data: str) -> str:
    """Post-process Folium HTML to remove circles and layer control (UI only)."""
    import re
    # Hide circle markers via CSS injection (polygons remain)
    css_inject = (
        '<style>'
        '.leaflet-interactive[r],.leaflet-marker-icon,'
        '.leaflet-control-layers{display:none!important;}'
        'path.leaflet-interactive{display:block!important;}'
        '</style>'
    )
    html_data = html_data.replace('</head>', css_inject + '</head>', 1)
    # Remove the "Circle = territory centre" legend line
    html_data = re.sub(
        r'<div[^>]*>&#9679;[^<]*territory centre</div>', '', html_data
    )
    return html_data


def _render_map_html(html_path: str, height: int = 650):
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            html_data = f.read()
        html_data = _clean_map_html(html_data)
        st.markdown('<div class="map-frame">', unsafe_allow_html=True)
        components.html(html_data, height=height, scrolling=True)
        st.markdown('</div>', unsafe_allow_html=True)
        encoded = base64.b64encode(html_data.encode()).decode()
        st.markdown(
            f'<a href="data:text/html;base64,{encoded}" download="territory_map.html" '
            f'style="font-size:12px;color:{_C["accent"]};text-decoration:none;'
            f'font-weight:600;margin-top:8px;display:inline-block;">'
            f'Download Interactive Map HTML</a>',
            unsafe_allow_html=True,
        )
    except Exception as e:
        st.warning(f"Could not embed map: {e}")


def _styled_table(df_display: pd.DataFrame, violation_col: str = None,
                   violation_vals: list = None, height: int = None):
    """Render an HTML table matching enterprise spec:
       white bg, 13-14px font, light grey header, right-aligned numbers,
       light orange for violations, ~80% container width."""
    if df_display.empty:
        st.info("No data to display.")
        return

    hdr_bg = _C["hdr_bg"]
    bdr = _C["border"]
    viol_bg = _C["accent_lt"]
    txt = _C["txt"]
    txt2 = _C["txt2"]

    numeric_cols = set()
    for col in df_display.columns:
        if pd.api.types.is_numeric_dtype(df_display[col]):
            numeric_cols.add(col)

    html = (
        f'<div style="max-width:82%;margin:0 auto;">'
        f'<table style="width:100%;border-collapse:collapse;font-size:13px;'
        f'background:{_C["card"]};border:1px solid {bdr};border-radius:8px;overflow:hidden;">'
        f'<thead><tr>'
    )
    for col in df_display.columns:
        align = "right" if col in numeric_cols else "left"
        html += (
            f'<th style="background:{hdr_bg};padding:10px 14px;text-align:{align};'
            f'font-weight:600;color:{txt2};font-size:12px;border-bottom:1px solid {bdr};'
            f'letter-spacing:0.2px;">{col}</th>'
        )
    html += '</tr></thead><tbody>'

    for _, row in df_display.iterrows():
        is_viol = False
        if violation_col and violation_vals and violation_col in row.index:
            is_viol = str(row[violation_col]) in [str(v) for v in violation_vals]

        row_bg = viol_bg if is_viol else _C["card"]
        html += f'<tr style="background:{row_bg};">'
        for col in df_display.columns:
            val = row[col]
            align = "right" if col in numeric_cols else "left"
            if col in numeric_cols and isinstance(val, (int, float)):
                display_val = f"{val:,.1f}" if isinstance(val, float) else f"{val:,}"
            else:
                display_val = str(val)
            html += (
                f'<td style="padding:9px 14px;text-align:{align};color:{txt};'
                f'border-bottom:1px solid {bdr};font-size:13px;">{display_val}</td>'
            )
        html += '</tr>'

    html += '</tbody></table></div>'
    st.markdown(html, unsafe_allow_html=True)


def _distribution_chart(territory_summary, primary_metric, constraints_cfg):
    if primary_metric not in territory_summary.columns:
        return
    fig, ax = plt.subplots(figsize=(8, 3))
    fig.patch.set_facecolor(_C["bg"])
    ax.set_facecolor(_C["bg"])

    vals = territory_summary[primary_metric].values
    ax.hist(vals, bins=min(25, max(len(vals), 5)), color=_C["accent"],
            edgecolor="white", linewidth=0.5, alpha=0.85)

    cfg = constraints_cfg.get(primary_metric, {})
    if cfg.get("min"):
        ax.axvline(cfg["min"], color=_C["red"], linestyle="--", linewidth=1.2,
                   label=f"Min: {cfg['min']:,.0f}")
    if cfg.get("max"):
        ax.axvline(cfg["max"], color=_C["green"], linestyle="--", linewidth=1.2,
                   label=f"Max: {cfg['max']:,.0f}")

    ax.set_xlabel(primary_metric, fontsize=11, color=_C["txt2"], labelpad=6)
    ax.set_ylabel("Territory Count", fontsize=11, color=_C["txt2"], labelpad=6)
    ax.tick_params(colors=_C["txt2"], labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_C["border"])
    ax.spines["bottom"].set_color(_C["border"])
    ax.grid(axis="y", alpha=0.15, color=_C["border"])
    ax.legend(fontsize=10, framealpha=0.9, edgecolor=_C["border"])
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------
# MODULE SELECTOR (LANDING PAGE)
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# V0.13 UPLOAD + COLUMN MAPPING HELPERS
# ------------------------------------------------------------------
_NONE = "(none)"
_KNOWN_METRICS = ("Calls_KL", "Targets", "Workload_Index", "PI_Calls")   # the demo metrics: picked by default
UPLOAD_TYPES = ["csv", "txt", "xlsx", "xls"]


def _file_key(uploaded) -> str:
    return f"{getattr(uploaded, 'name', '')}_{getattr(uploaded, 'size', 0)}".replace(" ", "_")


def _read_upload(uploaded):
    """Read an uploaded file once per session (re-reads only when it changes)."""
    if uploaded is None:
        return None
    cache = st.session_state.setdefault("_upload_cache", {})
    k = _file_key(uploaded)
    if k not in cache:
        if len(cache) >= 4:
            cache.pop(next(iter(cache)))
        cache[k] = read_uploaded_table(uploaded)
    return cache[k]


def _column_mapping_ui(df_raw, prefix, file_key, terr_required=False, want_metrics=True):
    """Sidebar controls to map the user's columns, in expanders like the
    constraint sections (V0.15). Returns the mapping dict; "numeric" lists every
    numeric column, carried along for the Workload Index calculator."""
    g = guess_column_mapping(df_raw)
    cols = list(df_raw.columns)
    k = f"{prefix}_{file_key}"
    opt = [_NONE] + cols

    def pick(label, guess, key, help_=None):
        return st.selectbox(label, opt, index=opt.index(guess) if guess in opt else 0, key=key, help=help_)

    with st.sidebar.expander("ZIP & Territory", expanded=(g["zip"] is None or (terr_required and not g["terr"]))):
        zip_col = st.selectbox("ZIP code column", cols, index=cols.index(g["zip"]) if g["zip"] in cols else 0,
                               key=f"{k}_zip", help="5-digit ZIP/ZCTA. Leading zeros, ZIP+4 and numbers like 601 are handled.")
        terr = pick("Territory column" + ("" if terr_required else " (optional)"), g["terr"], f"{k}_terr",
                    "Existing territory name or code for each ZIP." +
                    ("" if terr_required else " Used to compare the new alignment with today's."))
    with st.sidebar.expander("Coordinates", expanded=False):
        lat = pick("Latitude column (optional)", g["lat"], f"{k}_lat",
                   "Leave as (none) to use the centre of each ZIP's polygon.")
        lon = pick("Longitude column (optional)", g["lon"], f"{k}_lon",
                   "Leave as (none) to use the centre of each ZIP's polygon.")
    metrics, numeric = [], []
    if want_metrics:
        chosen = {zip_col, terr, lat, lon}
        numeric = [c for c in cols if c not in chosen and (c in g["numeric"] or c in g["metrics"])]
        known = [c for c in numeric if c in _KNOWN_METRICS]
        default = known or [m for m in g["metrics"] if m in numeric]
        with st.sidebar.expander("Metric Columns", expanded=not default):
            metrics = st.multiselect("Metric columns", numeric, default=default, key=f"{k}_metrics",
                                     help="Numeric columns to balance or audit (workload, calls, targets...). "
                                          "Each one gets a band under Constraints.")
    return {"zip": zip_col, "terr": None if terr == _NONE else terr,
            "lat": None if lat == _NONE else lat, "lon": None if lon == _NONE else lon,
            "metrics": metrics, "numeric": numeric}


def _mapped_frame(df_raw, mp, shapefile_path, state_shapefile_path, cache_key):
    """Apply the mapping once per (file, mapping) and cache the result."""
    cache = st.session_state.setdefault("_mapped_cache", {})
    # every numeric column is carried (the calculator can use any of them);
    # only the picked metric columns get constraint bands
    carry = list(mp.get("numeric") or [])
    carry += [c for c in mp["metrics"] if c not in carry]
    key = (cache_key, mp["zip"], mp["terr"], mp["lat"], mp["lon"], tuple(carry))
    if key not in cache:
        try:
            ctx = load_zip_geo_context(shapefile_path, state_shapefile_path, verbose=False)
        except Exception:
            ctx = None
        if len(cache) >= 6:
            cache.pop(next(iter(cache)))
        cache[key] = apply_column_mapping(df_raw, mp["zip"], mp["lat"], mp["lon"], mp["terr"], carry, ctx)
    return cache[key]


def _nice_round(x):
    """788 -> 790, 1182 -> 1180, 25,430 -> 25,400 (keeps ~2-3 significant digits)."""
    if x <= 0 or not np.isfinite(x):
        return 0.0
    mag = int(np.floor(np.log10(x)))
    p = 10 ** (mag - 1 if mag < 3 else mag - 2)
    return float(round(x / p) * p)


def _suggest_band(total, planned):
    mean = total / max(planned, 1)
    return _nice_round(0.8 * mean), _nice_round(1.2 * mean)


def _module_selector() -> str:
    current = st.session_state.get("module", "")
    st.markdown(
        f'<p style="text-align:center;color:{_C["txt2"]};font-size:14px;'
        f'font-weight:500;margin-bottom:20px;">Select a module to begin</p>',
        unsafe_allow_html=True,
    )

    col_l, col_d, col_r = st.columns([11, 1, 11])
    with col_l:
        st.markdown(f"""
        <div class="mod-card">
          <div style="font-size:32px;color:{_C['accent']};">&#9776;</div>
          <h3>Health Check</h3>
          <p>Audit an existing territory alignment for workload balance,
             state boundary compliance, contiguity, and scenario disruption.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Open Health Check", key="btn_hc", use_container_width=True):
            st.session_state["module"] = "Health Check"
            st.session_state["hc_data"] = {}
            st.rerun()

    with col_d:
        st.markdown('<div class="or-wrap"><span>OR</span></div>', unsafe_allow_html=True)

    with col_r:
        st.markdown(f"""
        <div class="mod-card">
          <div style="font-size:32px;color:{_C['accent']};">&#9881;</div>
          <h3>Alignment Optimizer</h3>
          <p>Generate an optimised territory alignment using multi-algorithm
             spatial clustering with workload index calculator and constraint enforcement.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Open Optimizer", key="btn_opt", use_container_width=True):
            st.session_state["module"] = "Alignment Optimizer"
            st.session_state["opt_data"] = {}
            st.rerun()

    _footer()
    return current


# ═══════════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════════

def main():
    if st is None:
        raise RuntimeError("Install Streamlit: pip install streamlit")
    _force_light_theme()

    st.set_page_config(
        page_title="Territory Alignment Accelerator | PharmSight",
        page_icon="https://i.imgur.com/placeholder.png",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(_CSS, unsafe_allow_html=True)

    # ── Session state ────────────────────────────────────
    for key, default in [("module", ""), ("hc_data", {}), ("opt_data", {})]:
        if key not in st.session_state:
            st.session_state[key] = default

    module = st.session_state["module"]

    # ── Sidebar — logo ───────────────────────────────────
    logo = _logo_b64()
    if logo:
        st.sidebar.image(f"data:image/png;base64,{logo}", use_container_width=True)
    else:
        st.sidebar.markdown(
            f'<div style="font-weight:800;font-size:15px;color:{_C["accent"]};'
            f'padding:4px 0;letter-spacing:1.5px;">PHARMSIGHT</div>',
            unsafe_allow_html=True,
        )
    st.sidebar.markdown(
        f'<div style="font-size:11px;color:{_C["txt2"]};padding-bottom:10px;'
        f'border-bottom:1px solid {_C["border"]};margin-bottom:4px;">'
        f'Territory Alignment Accelerator</div>',
        unsafe_allow_html=True,
    )

    # ══════════════════════════════════════════════════════
    # SIDEBAR CONTROLS — per module
    # ══════════════════════════════════════════════════════

    if module == "Health Check":
        st.sidebar.markdown(f'<div class="sb-hdr" style="border-top:none;padding-top:0;">Data Source</div>', unsafe_allow_html=True)
        pi_data_file = st.sidebar.file_uploader("Primary CSV (must have Terr column)", type=UPLOAD_TYPES, key="hc_primary_upload")
        secondary_file = st.sidebar.file_uploader("Secondary Scenario CSV (optional)", type=UPLOAD_TYPES, key="hc_secondary_upload")

        st.sidebar.markdown(f'<div class="sb-hdr">Shapefile Paths</div>', unsafe_allow_html=True)
        shapefile_path = _resolve_path(st.sidebar.text_input("ZCTA Shapefile", value=REL_ZCTA_SHP, key="hc_shp"))
        state_shapefile_path = _resolve_path(st.sidebar.text_input("State Shapefile", value=REL_STATE_SHP, key="hc_st_shp"))

        # V0.14: users pick their own columns (any names, CSV or Excel)
        hc_primary_df = hc_secondary_df = None
        hc_map_error = None
        if pi_data_file is not None:
            st.sidebar.markdown(f'<div class="sb-hdr">Column Mapping: Primary</div>', unsafe_allow_html=True)
            try:
                _raw_p = _read_upload(pi_data_file)
                _mp_p = _column_mapping_ui(_raw_p, "hcp", _file_key(pi_data_file), terr_required=True)
                if not _mp_p["terr"]:
                    hc_map_error = "Choose the territory column."
                elif not _mp_p["metrics"]:
                    hc_map_error = "Choose at least one metric column."
                else:
                    hc_primary_df, _ = _mapped_frame(_raw_p, _mp_p, shapefile_path, state_shapefile_path,
                                                     ("hcp", _file_key(pi_data_file)))
            except Exception as e:
                hc_map_error = f"Could not read the file: {e}"
        if secondary_file is not None:
            st.sidebar.markdown(f'<div class="sb-hdr">Column Mapping: Secondary</div>', unsafe_allow_html=True)
            try:
                _raw_s = _read_upload(secondary_file)
                _mp_s = _column_mapping_ui(_raw_s, "hcs", _file_key(secondary_file), terr_required=True, want_metrics=False)
                if _mp_s["terr"]:
                    hc_secondary_df, _ = _mapped_frame(_raw_s, _mp_s, shapefile_path, state_shapefile_path,
                                                       ("hcs", _file_key(secondary_file)))
            except Exception as e:
                st.sidebar.warning(f"Secondary file not readable: {e}")

        st.sidebar.markdown(f'<div class="sb-hdr">Audit Configuration</div>', unsafe_allow_html=True)
        wi_min = st.sidebar.number_input("Workload Index Min", value=800.0, step=50.0, key="hc_wi_min")
        wi_max = st.sidebar.number_input("Workload Index Max", value=1200.0, step=50.0, key="hc_wi_max")
        _hc_metrics = [c for c in (hc_primary_df.columns if hc_primary_df is not None else []) if c not in RESERVED_COLUMNS]
        _wi_opts = _hc_metrics or ["Workload_Index", "Calculated_Workload_Index"]
        _wi_def = next((c for c in _wi_opts if "workload" in c.lower()), _wi_opts[0])
        wi_col = st.sidebar.selectbox("WI Column", _wi_opts, index=_wi_opts.index(_wi_def), key=f"hc_wi_col_{len(_wi_opts)}")
        run_state_audit = st.sidebar.toggle("State Boundary Audit", value=True, key="hc_state_t")
        run_contig_audit = st.sidebar.toggle("Contiguity Audit", value=True, key="hc_contig_t")

        st.sidebar.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
        hc_run_btn = st.sidebar.button("Run Health Check", use_container_width=True, key="hc_run", disabled=(hc_primary_df is None))
        if pi_data_file is None:
            st.sidebar.caption("Upload a CSV to enable.")
        elif hc_map_error:
            st.sidebar.caption(hc_map_error)
        st.sidebar.markdown("---")
        if st.sidebar.button("Back to Modules", key="hc_back", use_container_width=True):
            st.session_state["module"] = ""
            st.session_state["hc_data"] = {}
            st.rerun()

    elif module == "Alignment Optimizer":
        st.sidebar.markdown(f'<div class="sb-hdr" style="border-top:none;padding-top:0;">Data Source</div>', unsafe_allow_html=True)
        opt_data_file = st.sidebar.file_uploader("Upload ZIP-level CSV", type=UPLOAD_TYPES, key="opt_upload")
        opt_shapefile = _resolve_path(st.sidebar.text_input("ZCTA Shapefile", value=REL_ZCTA_SHP, key="opt_shp"))
        opt_state_shp = _resolve_path(st.sidebar.text_input("State Shapefile", value=REL_STATE_SHP, key="opt_st_shp"))

        # V0.14: users pick their own columns (any names, CSV or Excel)
        opt_df = opt_rep = None
        opt_map_error = None
        opt_fkey = _file_key(opt_data_file) if opt_data_file is not None else ""
        if opt_data_file is not None:
            st.sidebar.markdown(f'<div class="sb-hdr">Column Mapping</div>', unsafe_allow_html=True)
            try:
                _raw_o = _read_upload(opt_data_file)
                _mp_o = _column_mapping_ui(_raw_o, "opt", opt_fkey, terr_required=False)
                if not _mp_o["metrics"]:
                    opt_map_error = "Choose at least one metric column."
                else:
                    opt_df, opt_rep = _mapped_frame(_raw_o, _mp_o, opt_shapefile, opt_state_shp, ("opt", opt_fkey))
            except Exception as e:
                opt_map_error = f"Could not read the file: {e}"
        all_numeric = list(opt_rep["metric_names"].values()) if opt_rep else []
        data_metrics = [opt_rep["metric_names"][c] for c in _mp_o["metrics"] if c in opt_rep["metric_names"]] if opt_rep else []

        # WI Calculator
        st.sidebar.markdown(f'<div class="sb-hdr">Workload Index Calculator</div>', unsafe_allow_html=True)
        use_wi_calculator = st.sidebar.checkbox("Enable Calculator", value=False, key="wi_calc_en")
        if use_wi_calculator:
            target_nt = st.sidebar.number_input("Target # Territories", min_value=1, value=100, step=1, key="wi_tgt")
            st.sidebar.caption(f"Index Pool = **{target_nt * 1000:,}**")
            available_raw = list(all_numeric)         # every numeric column of the file (as in V0.11)
            if not available_raw:
                available_raw = ["Targets","PI_Calls","Calls_KL","Workload_Index"]
            selected_metrics = st.sidebar.multiselect("Raw metrics", available_raw,
                default=[m for m in ["Targets","PI_Calls"] if m in available_raw] or available_raw[:1], key=f"wi_met_{opt_fkey}")
            metric_weights = {}
            if selected_metrics:
                default_w = round(100.0 / len(selected_metrics), 1)
                for m in selected_metrics:
                    metric_weights[m] = st.sidebar.slider(f"Weight: {m} (%)", 0.0, 100.0, default_w, 1.0, key=f"wi_w_{m}")
                total_w = sum(metric_weights.values())
                st.sidebar.caption(f"Total weight: **{total_w:.0f}%**")
                if abs(total_w - 100) > 5:
                    st.sidebar.warning("Weights normalised automatically.")
            use_calc_as_primary = st.sidebar.checkbox("Use as Primary Metric", value=True, key="wi_use_prim")
        else:
            use_calc_as_primary = False
            metric_weights = {}
            target_nt = None

        # ── Constraint Configuration (multi-metric with Hard/Soft) ──
        st.sidebar.markdown(f'<div class="sb-hdr">Constraints</div>', unsafe_allow_html=True)

        _known_order = ["Calls_KL", "Targets", "Workload_Index", "PI_Calls"]
        _pm_options = ([m for m in _known_order if m in data_metrics] + [m for m in data_metrics if m not in _known_order]) \
            if data_metrics else ["Calls_KL","Targets","Workload_Index","PI_Calls"]
        if use_wi_calculator and use_calc_as_primary:
            primary_metric = "Calculated_Workload_Index"
            st.sidebar.info(f"Primary: **{primary_metric}**")
        else:
            if st.session_state.get("opt_pm") not in _pm_options:
                st.session_state["opt_pm"] = _pm_options[0]
            primary_metric = st.sidebar.selectbox("Primary Metric", _pm_options, key="opt_pm")

        _constraint_defaults = {
            "Calls_KL":           (200.0, 400.0),
            "Targets":            (200.0, 400.0),
            "Workload_Index":     (0.0, 200.0),
            "Calculated_Workload_Index": (800.0, 1200.0),
            "Num_Territories":    (50, 150),
            "Max_Drive_KM":       (0.0, 300.0),
        }
        _constraint_labels = {
            "Calls_KL":           "Calls KL",
            "Targets":            "Targets",
            "Workload_Index":     "Workload Index",
            "Calculated_Workload_Index": "Calculated WI",
            "Num_Territories":    "Number of Territories",
            "Max_Drive_KM":       "Max Driving Distance (km)",
        }
        # other uploaded metric columns: default band 80-120% of the average per territory
        _n_plan = int((opt_rep or {}).get("territories") or 0) or 30
        for _m in data_metrics:
            if _m not in _constraint_defaults and opt_df is not None:
                _constraint_defaults[_m] = _suggest_band(float(opt_df[_m].sum()), _n_plan)

        _constraint_keys = (_pm_options if data_metrics else ["Calls_KL", "Targets", "Workload_Index"]) + ["Num_Territories", "Max_Drive_KM"]
        if use_wi_calculator and use_calc_as_primary:
            if "Calculated_Workload_Index" not in _constraint_keys:
                _constraint_keys.insert(0, "Calculated_Workload_Index")

        # switching the primary metric moves "enabled + Hard" to the new primary
        # (otherwise the previous primary's band stays enabled as Hard)
        _prev_pm = st.session_state.get("_opt_prev_pm")
        for _ck in _constraint_keys:
            st.session_state.setdefault(f"cst_{_ck}_en", _ck == primary_metric)
            st.session_state.setdefault(f"cst_{_ck}_type", "Hard" if _ck == primary_metric else "Soft")
        if _prev_pm is not None and _prev_pm != primary_metric:
            if _prev_pm in _constraint_keys:
                st.session_state[f"cst_{_prev_pm}_en"] = False
            st.session_state[f"cst_{primary_metric}_en"] = True
            st.session_state[f"cst_{primary_metric}_type"] = "Hard"
        st.session_state["_opt_prev_pm"] = primary_metric

        constraints_cfg_ui = {}
        for _ck in _constraint_keys:
            _cl = _constraint_labels.get(_ck, _ck)
            with st.sidebar.expander(_cl, expanded=(_ck == primary_metric)):
                _en = st.checkbox(f"Enable {_cl}", key=f"cst_{_ck}_en")
                if not _en:
                    continue
                st.session_state.setdefault(f"cst_{_ck}_type", "Hard" if _ck == primary_metric else "Soft")
                _type = st.radio(
                    "Constraint type", ["Soft", "Hard"],
                    horizontal=True, key=f"cst_{_ck}_type",
                )
                _hard = _type == "Hard"
                _lo_def, _hi_def = _constraint_defaults.get(_ck, (0.0, 1000.0))
                if _ck == "Num_Territories":
                    _mn = st.number_input(f"Min {_cl}", value=int(_lo_def), min_value=1, step=1, key=f"cst_{_ck}_min")
                    _mx = st.number_input(f"Max {_cl}", value=int(_hi_def), min_value=1, step=1, key=f"cst_{_ck}_max")
                else:
                    _mn = st.number_input(f"Min {_cl}", value=float(_lo_def), min_value=0.0, step=1.0, key=f"cst_{_ck}_min")
                    _mx = st.number_input(f"Max {_cl}", value=float(_hi_def), min_value=0.0, step=1.0, key=f"cst_{_ck}_max")
                if _mx <= _mn:
                    st.warning(f"Max should be greater than Min for {_cl}.")
                if _ck == "Num_Territories":
                    constraints_cfg_ui[_ck] = {"min": int(_mn), "max": int(_mx), "hard": _hard}
                else:
                    constraints_cfg_ui[_ck] = {"min": float(_mn), "max": float(_mx), "hard": _hard}

        # Auto-add primary metric if user didn't enable it
        if primary_metric not in constraints_cfg_ui:
            _auto_lo, _auto_hi = _constraint_defaults.get(primary_metric, (200.0, 400.0))
            constraints_cfg_ui[primary_metric] = {"min": float(_auto_lo), "max": float(_auto_hi), "hard": False}
            st.sidebar.warning(f"Auto-added soft band for '{primary_metric}'.")

        # ── Geographic & State ──
        st.sidebar.markdown(f'<div class="sb-hdr">Geographic Settings</div>', unsafe_allow_html=True)
        enforce_state = st.sidebar.toggle("Enforce State Boundaries", value=True, key="opt_state_t",
                                          help="Territory lines follow state lines: big states are split inside, "
                                               "small states are kept whole (combined with neighbours when too small "
                                               "for a territory of their own)")
        allow_white = False
        if enforce_state:
            allow_white = st.sidebar.toggle("Allow White Space", value=False, key="opt_white_t",
                                            help="Off: every ZIP gets a territory and the territory count is kept. "
                                                 "On: when the territory count and the band cannot both hold with "
                                                 "every ZIP covered, the least-loaded states and remote ZIPs are left "
                                                 "as white space instead of breaking the band")

        # ── Algorithm ──
        st.sidebar.markdown(f'<div class="sb-hdr">Algorithm</div>', unsafe_allow_html=True)

        algo_options = {
            "Auto (Chained Pipeline)": "auto",
            "DBSCAN-seeded": "dbscan",
            "KMeans": "kmeans",
            "Hierarchical": "hierarchical",
            "MILP": "milp",
            "Graph Partitioning": "graph",
            "Voronoi Tessellation": "voronoi",
            "Legacy Auto (Best-of-3 Competition)": "auto_fallback",
        }
        algo_label = st.sidebar.selectbox("Algorithm", list(algo_options.keys()), index=0, key="opt_algo")
        algorithm = algo_options[algo_label]

        dbscan_kwargs = {}
        if algorithm == "dbscan":
            with st.sidebar.expander("DBSCAN Settings", expanded=True):
                auto_eps = st.checkbox("Auto-tune epsilon", value=True, key="db_auto")
                eps = None; eps_pct = 90.0
                if not auto_eps:
                    eps = st.slider("Epsilon", 0.05, 5.0, 0.5, 0.05, key="db_eps")
                else:
                    eps_pct = float(st.slider("Auto-epsilon percentile", 50, 99, 90, 5, key="db_pct"))
                mw = st.slider("Metric blend weight", 0.0, 1.0, 0.0, 0.1, key="db_mw")
                dbscan_kwargs = {"dbscan_eps": eps, "dbscan_eps_percentile": eps_pct, "dbscan_metric_weight": mw}

        st.sidebar.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
        opt_run_btn = st.sidebar.button("Run Optimization", use_container_width=True, key="opt_run", disabled=(opt_df is None))
        if opt_data_file is None:
            st.sidebar.caption("Upload a CSV to enable.")
        elif opt_map_error:
            st.sidebar.caption(opt_map_error)
        st.sidebar.markdown("---")
        if st.sidebar.button("Back to Modules", key="opt_back", use_container_width=True):
            st.session_state["module"] = ""
            st.session_state["opt_data"] = {}
            st.rerun()

    else:
        # Placeholders when no module selected
        pi_data_file = secondary_file = None
        shapefile_path, state_shapefile_path = DEFAULT_ZCTA_SHP, DEFAULT_STATE_SHP
        wi_min = 800.0; wi_max = 1200.0; wi_col = "Workload_Index"
        run_state_audit = run_contig_audit = True; hc_run_btn = False
        hc_primary_df = hc_secondary_df = None; hc_map_error = None
        opt_data_file = None; opt_shapefile, opt_state_shp = DEFAULT_ZCTA_SHP, DEFAULT_STATE_SHP
        opt_df = opt_rep = None; opt_map_error = None
        use_wi_calculator = use_calc_as_primary = False
        metric_weights = {}; target_nt = None; primary_metric = "Calls_KL"
        constraints_cfg_ui = {primary_metric: {"min": 200.0, "max": 400.0, "hard": True}}
        enforce_state = True; allow_white = False
        algo_label = "Auto"; algorithm = "auto"
        dbscan_kwargs = {}; opt_run_btn = False

    # ══════════════════════════════════════════════════════
    # HEADER
    # ══════════════════════════════════════════════════════
    _header()

    # ══════════════════════════════════════════════════════
    # LANDING PAGE
    # ══════════════════════════════════════════════════════
    if not module:
        _module_selector()
        return

    # Breadcrumb
    st.markdown(
        f'<div class="crumb"><b>Territory Alignment Accelerator</b> &rsaquo; {module}</div>',
        unsafe_allow_html=True,
    )

    # ══════════════════════════════════════════════════════
    # MODULE A: HEALTH CHECK  (linear single-page flow)
    # ══════════════════════════════════════════════════════
    if module == "Health Check":

        if not hc_run_btn and not st.session_state["hc_data"]:
            st.markdown(f"""
            <div style="background:{_C['card']};border:1px solid {_C['border']};border-left:4px solid {_C['accent']};
                        border-radius:10px;padding:20px 28px;margin-bottom:20px;">
              <div style="font-size:16px;font-weight:700;color:{_C['txt']};margin-bottom:4px;">Health Check</div>
              <div style="font-size:13px;color:{_C['txt2']};">
                Audit workload balance, state boundary compliance, contiguity,
                and disruption. Upload your CSV in the sidebar and click Run Health Check.</div>
            </div>
            """, unsafe_allow_html=True)
            if pi_data_file is not None:
                if hc_map_error:
                    st.warning(hc_map_error)
                elif hc_primary_df is not None:
                    df_prev = hc_primary_df
                    has_terr = "Terr" in df_prev.columns and df_prev["Terr"].notna().any()
                    if has_terr:
                        n_ex = len(build_baseline_df(df_prev)[1])
                        st.success(f"Dataset loaded: {len(df_prev):,} ZIPs, {n_ex} territories detected in Terr column.")
                    else:
                        st.warning("No Terr column found. Upload a dataset with a Terr column.")
            _footer()
            return

        # ── Run HC ───────────────────────────────────────
        if hc_run_btn and hc_primary_df is not None:
            prog = st.progress(0)
            stat = st.empty()
            stat.text("Loading primary dataset..."); prog.progress(10)
            df_primary = hc_primary_df.copy()
            if "Terr" not in df_primary.columns or df_primary["Terr"].isna().all():
                st.error("No valid Terr column found."); return

            stat.text("Building baseline..."); prog.progress(25)
            df_baseline, terr_label_map = build_baseline_df(df_primary)
            df_baseline["Terr_label"] = df_baseline["Terr"]          # real territory names on the map

            stat.text("Auditing Workload Index..."); prog.progress(40)
            wi_col_use = wi_col if wi_col in df_baseline.columns else "Workload_Index"
            wi_result = (audit_workload_index(df_baseline, terr_label_map, wi_min, wi_max, wi_col_use)
                         if wi_col_use in df_baseline.columns
                         else {"error": f"Column '{wi_col}' not in dataset."})

            state_result = None
            if run_state_audit:
                stat.text("Auditing state boundaries..."); prog.progress(55)
                state_result = audit_state_boundaries(df_baseline, shapefile_path, state_shapefile_path, terr_label_map)

            contig_result = None
            if run_contig_audit:
                stat.text("Auditing contiguity..."); prog.progress(70)
                contig_result = audit_contiguity(df_baseline, shapefile_path, terr_label_map,
                                                 state_shapefile_path=state_shapefile_path, wi_col=wi_col_use)

            disrupt_result = None
            df_secondary_prepared = None
            if hc_secondary_df is not None:
                stat.text("Computing disruption..."); prog.progress(83)
                try:
                    # the secondary file usually has ZIP + territory only: workload comes from the primary
                    df_secondary_prepared = hc_secondary_df[["zip", "latitude", "longitude", "Terr"]].merge(
                        df_primary[["zip", wi_col_use]], on="zip", how="left")
                    df_secondary_prepared[wi_col_use] = df_secondary_prepared[wi_col_use].fillna(0.0)
                    disrupt_result = compute_disruption(df_primary, df_secondary_prepared, wi_col=wi_col_use)
                except Exception as e:
                    st.warning(f"Disruption failed: {e}")
            elif secondary_file is not None:
                st.warning("Secondary file has no Terr column.")

            stat.text("Generating map..."); prog.progress(88)
            output_dir = new_output_dir("health_check")
            html_path = os.path.join(output_dir, "health_check_map.html")
            hc_constraints = {wi_col_use: {"min": wi_min, "max": wi_max, "hard": True}}
            try:
                create_territory_map(
                    df_baseline, shapefile_path,
                    constraint_text=f"PRIMARY SCENARIO | {wi_col_use} [{wi_min}  {wi_max}]",
                    output_html=html_path, show_zip_points=False,
                    constraints_cfg=hc_constraints, primary_metric=wi_col_use,
                )
            except Exception:
                html_path = None

            # Generate secondary scenario map if available
            html_path_secondary = None
            if df_secondary_prepared is not None and "Terr" in df_secondary_prepared.columns:
                stat.text("Generating secondary scenario map..."); prog.progress(93)
                try:
                    df_sec_baseline, sec_label_map = build_baseline_df(df_secondary_prepared)
                    df_sec_baseline["Terr_label"] = df_sec_baseline["Terr"]
                    html_path_secondary = os.path.join(output_dir, "health_check_map_secondary.html")
                    create_territory_map(
                        df_sec_baseline, shapefile_path,
                        constraint_text=f"SECONDARY SCENARIO | {wi_col_use} [{wi_min}  {wi_max}]",
                        output_html=html_path_secondary, show_zip_points=False,
                        constraints_cfg=hc_constraints, primary_metric=wi_col_use,
                    )
                except Exception:
                    html_path_secondary = None

            prog.progress(100); stat.empty()
            st.session_state["hc_data"] = {
                "df_baseline": df_baseline, "terr_label_map": terr_label_map,
                "wi_result": wi_result, "state_result": state_result,
                "contig_result": contig_result, "disrupt_result": disrupt_result,
                "html_path": html_path, "html_path_secondary": html_path_secondary,
                "output_dir": output_dir,
                "wi_col": wi_col_use, "wi_min": wi_min, "wi_max": wi_max,
            }

        # ── Render HC Results (LINEAR FLOW) ──────────────
        if st.session_state["hc_data"]:
            d = st.session_state["hc_data"]
            df_baseline    = d["df_baseline"]
            terr_label_map = d["terr_label_map"]
            wi_result      = d["wi_result"]
            state_result   = d["state_result"]
            contig_result  = d["contig_result"]
            disrupt_result = d["disrupt_result"]
            html_path_hc   = d["html_path"]
            wi_col_use     = d["wi_col"]
            wi_min_v       = d["wi_min"]
            wi_max_v       = d["wi_max"]
            n_terr         = df_baseline["final_territory"].nunique()

            # ── 1. BASELINE KPI CARDS ────────────────────
            _sec("Baseline KPI Summary", tip="Key performance indicators for the current territory alignment before any optimization")
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1: _kpi("Territories", str(n_terr), tip="Total number of unique territories in the current alignment")
            with c2: _kpi("Total ZIPs", f"{len(df_baseline):,}", tip="Number of ZIP codes included in the dataset")
            if "error" not in wi_result:
                with c3: _kpi("WI In Range", f'{wi_result["in_range"]} / {wi_result["total_territories"]}',
                              "ok" if wi_result["pct_violating"] == 0 else "warn",
                              tip="Territories with Workload Index within the target band")
                with c4: _kpi("Below Min", str(wi_result["below_min"]),
                              "warn" if wi_result["below_min"] > 0 else "accent",
                              tip="Territories with Workload Index below the minimum threshold")
                with c5: _kpi("Above Max", str(wi_result["above_max"]),
                              "warn" if wi_result["above_max"] > 0 else "accent",
                              tip="Territories with Workload Index above the maximum threshold")
            else:
                with c3: _kpi("WI Status", "N/A", tip="Workload Index audit could not be performed")
                with c4: _kpi("Below Min", "-", tip="Territories below the minimum WI band")
                with c5: _kpi("Above Max", "-", tip="Territories above the maximum WI band")

            # ── 2. ADDITIONAL AUDIT KPIs ─────────────────
            c6, c7, c8, c9 = st.columns(4)
            if state_result and "error" not in state_result:
                cross = state_result["cross_state_count"]
                with c6: _kpi("State Violations", str(cross),
                              "ok" if cross == 0 else "critical",
                              tip="HARD CONSTRAINT: Territories must not span multiple US states. Any violation indicates a pipeline integrity failure.")
                with c7: _kpi("State Compliant", str(state_result["compliant_count"]), "ok",
                              tip="Territories fully contained within a single US state")
            else:
                with c6: _kpi("State Boundary", "Skipped", tip="State boundary audit was not enabled")
                with c7: _kpi("", "")
            if contig_result and "error" not in contig_result:
                frags = contig_result["fragmented_count"]
                with c8: _kpi("Fragmented", str(frags), "ok" if frags == 0 else "warn",
                              tip="Territories with geographically disconnected ZIP code islands")
            else:
                with c8: _kpi("Contiguity", "Skipped", tip="Contiguity audit was not enabled")
            if disrupt_result and "error" not in disrupt_result:
                with c9: _kpi("Disruption", f'{disrupt_result["pct_disruption"]}%', "warn" if disrupt_result["pct_disruption"] > 15 else "accent",
                              tip="Percentage of ZIPs that changed territory between the two scenarios")
            else:
                with c9: _kpi("Disruption", "N/A", tip="Upload a secondary CSV to compare territory disruption")

            # ── 3. TERRITORY MAP(S) ───────────────────────
            html_path_sec = d.get("html_path_secondary")
            has_comparison = html_path_sec and os.path.exists(html_path_sec)

            if has_comparison:
                _sec("Scenario Comparison Maps", tip="Side-by-side territory maps comparing the primary and secondary alignment scenarios")
                map_l, map_r = st.columns(2)
                with map_l:
                    st.markdown(
                        f'<div style="font-size:13px;font-weight:600;color:{_C["txt"]};'
                        f'margin-bottom:8px;padding:8px 14px;background:{_C["card"]};'
                        f'border:1px solid {_C["border"]};border-left:3px solid {_C["accent"]};'
                        f'border-radius:6px;">Primary Scenario</div>',
                        unsafe_allow_html=True,
                    )
                    if html_path_hc and os.path.exists(html_path_hc):
                        _render_map_html(html_path_hc, height=500)
                    else:
                        st.info("Primary map unavailable.")
                with map_r:
                    st.markdown(
                        f'<div style="font-size:13px;font-weight:600;color:{_C["txt"]};'
                        f'margin-bottom:8px;padding:8px 14px;background:{_C["card"]};'
                        f'border:1px solid {_C["border"]};border-left:3px solid {_C["green"]};'
                        f'border-radius:6px;">Secondary Scenario</div>',
                        unsafe_allow_html=True,
                    )
                    _render_map_html(html_path_sec, height=500)
            else:
                _sec("Territory Map", tip="Interactive choropleth map showing territory boundaries and workload distribution")
                if html_path_hc and os.path.exists(html_path_hc):
                    _render_map_html(html_path_hc, height=650)
                else:
                    st.info("Map unavailable. Shapefile may not be accessible.")

            # ── 4. WORKLOAD AUDIT TABLE ──────────────────
            _sec("Workload Index Audit", tip="Per-territory breakdown of workload index values against the configured min/max band")
            if "error" not in wi_result:
                detail = wi_result["detail"]
                if not detail.empty:
                    _styled_table(detail, violation_col="Status",
                                  violation_vals=["Below Min", "Above Max"])
            else:
                st.warning(wi_result.get("error", "Audit unavailable."))

            # ── 5. STATE BOUNDARY TABLE ──────────────────
            if state_result and "error" not in state_result and not state_result["detail"].empty:
                _sec("State Boundary Violations", tip="Territories whose ZIP codes span more than one US state")
                _styled_table(state_result["detail"])

            # ── 6. CONTIGUITY TABLE ──────────────────────
            if contig_result and "error" not in contig_result and not contig_result["detail"].empty:
                _sec("Contiguity Issues", tip="Territories with geographically disconnected ZIP code clusters")
                _styled_table(contig_result["detail"])

            # ── 7. DISRUPTION TABLE ──────────────────────
            if disrupt_result and "error" not in disrupt_result:
                _sec("Disruption Detail", tip="ZIP-level comparison showing which codes changed territory between scenarios")
                st.markdown(f"""
                <div class="disrupt-row">
                  <div><div class="big">{disrupt_result['pct_disruption']}%</div><div class="lbl">Disruption Rate</div></div>
                  <div class="sep"></div>
                  <div><div class="big" style="font-size:22px;">{disrupt_result['changed_zips']:,}</div><div class="lbl">ZIPs Reassigned</div></div>
                  <div class="sep"></div>
                  <div><div class="big" style="font-size:22px;color:{_C['txt']};">{disrupt_result['total_zips']:,}</div><div class="lbl">Total Matching ZIPs</div></div>
                </div>
                """, unsafe_allow_html=True)
                if not disrupt_result["detail"].empty:
                    _styled_table(disrupt_result["detail"].head(100))

            # ── 8. WI DISTRIBUTION CHART ─────────────────
            if "error" not in wi_result and not wi_result["detail"].empty and wi_col_use in wi_result["detail"].columns:
                _sec("Workload Distribution", tip="Histogram of workload values per territory with constraint band overlay")
                fig, ax = plt.subplots(figsize=(8, 3))
                fig.patch.set_facecolor(_C["bg"])
                ax.set_facecolor(_C["bg"])
                ax.hist(wi_result["detail"][wi_col_use], bins=20, color=_C["accent"],
                        edgecolor="white", linewidth=0.5, alpha=0.85)
                ax.axvline(wi_min_v, color=_C["red"], linestyle="--", linewidth=1.2, label=f"Min: {wi_min_v:,.0f}")
                ax.axvline(wi_max_v, color=_C["green"], linestyle="--", linewidth=1.2, label=f"Max: {wi_max_v:,.0f}")
                ax.set_xlabel(wi_col_use, fontsize=11, color=_C["txt2"])
                ax.set_ylabel("Count", fontsize=11, color=_C["txt2"])
                ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
                ax.spines["left"].set_color(_C["border"]); ax.spines["bottom"].set_color(_C["border"])
                ax.tick_params(colors=_C["txt2"], labelsize=10)
                ax.grid(axis="y", alpha=0.15, color=_C["border"])
                ax.legend(fontsize=10, framealpha=0.9, edgecolor=_C["border"])
                fig.tight_layout(); st.pyplot(fig); plt.close(fig)

            # ── 9. DOWNLOADS ─────────────────────────────
            _sec("Download Results")
            dl1, dl2, dl3, _ = st.columns([1, 1, 1, 1])
            out_dir = d["output_dir"]
            df_export = df_baseline.copy()
            if terr_label_map:
                df_export["Territory_Name"] = df_export["final_territory"].map(terr_label_map)
            asgn_path = os.path.join(out_dir, "hc_zip_assignments.csv")
            df_export.to_csv(asgn_path, index=False)
            if os.path.exists(asgn_path):
                with open(asgn_path, "rb") as f:
                    dl1.download_button("ZIP Assignments CSV", f, "hc_zip_assignments.csv", use_container_width=True)
            if "error" not in wi_result:
                wi_path = os.path.join(out_dir, "hc_workload_audit.csv")
                wi_result["detail"].to_csv(wi_path, index=False)
                if os.path.exists(wi_path):
                    with open(wi_path, "rb") as f:
                        dl2.download_button("Workload Audit CSV", f, "hc_workload_audit.csv", use_container_width=True)
            if disrupt_result and "error" not in disrupt_result and not disrupt_result["detail"].empty:
                dis_path = os.path.join(out_dir, "hc_disruption.csv")
                disrupt_result["detail"].to_csv(dis_path, index=False)
                if os.path.exists(dis_path):
                    with open(dis_path, "rb") as f:
                        dl3.download_button("Disruption CSV", f, "hc_disruption.csv", use_container_width=True)

            _footer()

        return  # end Health Check

    # ══════════════════════════════════════════════════════
    # MODULE B: ALIGNMENT OPTIMIZER  (linear single-page)
    # ══════════════════════════════════════════════════════

    if not opt_run_btn and not st.session_state["opt_data"]:
        st.markdown(f"""
        <div style="background:{_C['card']};border:1px solid {_C['border']};border-left:4px solid {_C['accent']};
                    border-radius:10px;padding:20px 28px;margin-bottom:20px;">
          <div style="font-size:16px;font-weight:700;color:{_C['txt']};margin-bottom:4px;">Alignment Optimizer</div>
          <div style="font-size:13px;color:{_C['txt2']};">
            Upload your ZIP-level CSV, configure constraints, select an algorithm,
            then click Run Optimization.</div>
        </div>
        """, unsafe_allow_html=True)
        if opt_data_file is not None and opt_map_error:
            st.warning(opt_map_error)
        elif opt_df is not None:
            try:
                df_prev = opt_df
                try:
                    _ctx = load_zip_geo_context(opt_shapefile, opt_state_shp, verbose=False)
                    _n_states = pd.Series(_ctx["state"], index=_ctx["zips"]).reindex(df_prev["zip"]).dropna().nunique()
                except Exception:
                    _n_states = "N/A"
                st.success(f"Dataset loaded: {len(df_prev):,} ZIPs across {_n_states} states.")
                if use_wi_calculator and metric_weights:
                    try:
                        df_wi = calculate_workload_index(df_prev, int(target_nt), metric_weights)
                        st.caption(f"Workload Index ready | Pool: **{int(target_nt)*1000:,}** | Sum: **{df_wi['Calculated_Workload_Index'].sum():,.1f}** | Mean per ZIP: **{df_wi['Calculated_Workload_Index'].mean():.2f}**")
                    except Exception as e:
                        st.warning(f"Calculator error: {e}")
            except Exception as e:
                st.error(f"Data load failed: {e}")
        _footer()
        return

    # ── Run Optimization ─────────────────────────────────
    if opt_run_btn and opt_df is not None:
        prog = st.progress(0); stat = st.empty()
        stat.text("Loading data..."); prog.progress(8)
        df_prepared = opt_df.copy()

        if use_wi_calculator and metric_weights and target_nt:
            stat.text("Computing Workload Index..."); prog.progress(15)
            try:
                df_prepared = calculate_workload_index(df_prepared, int(target_nt), metric_weights)
            except Exception as e:
                st.warning(f"WI Calculator failed: {e}")

        if primary_metric not in df_prepared.columns:
            st.error(f"Metric '{primary_metric}' not found. Available: {list(df_prepared.columns)}")
            return

        constraints_cfg = constraints_cfg_ui
        stat.text(f"Running {algo_label}..."); prog.progress(25)
        try:
            df_final, territory_summary, metrics, output_dir, html_path = run_optimizer_pipeline(
                df_prepared=df_prepared, shapefile_path=opt_shapefile,
                constraints_cfg=constraints_cfg, primary_metric=primary_metric,
                algorithm=algorithm, enforce_state_boundary=enforce_state,
                state_shapefile_path=opt_state_shp, dbscan_kwargs=dbscan_kwargs, verbose=True,
                allow_white_space=allow_white,
            )
        except Exception as e:
            st.error(f"Optimization failed: {e}"); return

        prog.progress(95); stat.text("Building dashboard...")
        st.session_state["opt_data"] = {
            "df": df_final, "territory_summary": territory_summary,
            "metrics": metrics, "output_dir": output_dir, "html_path": html_path,
            "primary_metric": primary_metric, "constraints_cfg": constraints_cfg,
        }
        prog.progress(100); stat.empty()

    # ── Render Optimizer Results (LINEAR FLOW) ───────────
    if st.session_state["opt_data"]:
        d = st.session_state["opt_data"]
        df_final          = d["df"]
        territory_summary = d["territory_summary"]
        metrics           = d["metrics"]
        output_dir        = d["output_dir"]
        html_path         = d["html_path"]
        pm                = d["primary_metric"]
        c_cfg             = d["constraints_cfg"]
        n_terr            = df_final["final_territory"].nunique()
        per_m             = metrics.get("per_metric", {})
        pm_s              = per_m.get(pm, {})
        cv                = pm_s.get("cv_percent", 0.0)
        viol              = pm_s.get("num_violating_min", 0) + pm_s.get("num_violating_max", 0)
        score             = round(100 * (n_terr - viol) / max(n_terr, 1), 1)
        geo_ok            = metrics.get("hard_constraints_satisfied", True)

        # ── 1. OPTIMIZED KPI CARDS ───────────────────────
        _sec("Optimization Results", tip="Summary KPIs for the newly generated territory alignment")
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1: _kpi("Territories", str(n_terr), tip="Number of territories generated by the optimizer")
        with c2: _kpi("Total ZIPs", f"{len(df_final):,}", tip="Total ZIP codes assigned across all territories")
        with c3: _kpi("Alignment Score", f"{score}%", "ok" if score == 100 else "warn",
                       tip="Percentage of territories meeting all constraint bands")
        with c4: _kpi("Workload CV", f"{cv:.1f}%", "ok" if cv <= 15 else "warn",
                       tip="Coefficient of Variation across territory workloads. Below 15% is considered balanced")
        with c5: _kpi("Hard Constraints", "Pass" if geo_ok else "Fail", "ok" if geo_ok else "warn",
                       tip="Whether all hard constraint boundaries are satisfied across every territory")

        # V0.14/V0.16: white space left to keep the territory count and the band
        _ws = metrics.get("white_space") or {}
        if _ws.get("zips"):
            st.info(f"White space: {_ws['zips']:,} ZIPs ({_ws['workload_pct']:.1f}% of {pm}) have no territory, "
                    f"so that {n_terr} territories stay in band along state lines. Uncovered states: {_ws['states_text']}. "
                    f"They are listed in the ZIP Assignments CSV as WHITE SPACE.")

        # ── 2. DISRUPTION ────────────────────────────────
        if viol > 0:
            st.markdown(f"""
            <div class="disrupt-row" style="margin-top:12px;">
              <div><div class="big">{viol}</div><div class="lbl">Constraint Violations</div></div>
              <div class="sep"></div>
              <div><div class="big" style="font-size:22px;">{pm_s.get('num_violating_min',0)}</div><div class="lbl">Below Min</div></div>
              <div class="sep"></div>
              <div><div class="big" style="font-size:22px;">{pm_s.get('num_violating_max',0)}</div><div class="lbl">Above Max</div></div>
            </div>
            """, unsafe_allow_html=True)

        # ── 3. TERRITORY MAP ─────────────────────────────
        _sec("Territory Map", tip="Interactive choropleth map showing territory boundaries and workload distribution")
        _render_map_html(html_path, height=650)

        # ── 4. TERRITORY AUDIT TABLE ─────────────────────
        _sec("Territory Summary", tip="Per-territory table with workload totals, ZIP counts, and constraint compliance status")
        if pm in territory_summary.columns:
            lo = c_cfg[pm].get("min", 0)
            hi = c_cfg[pm].get("max", float("inf"))
            ts_d = territory_summary.copy()
            ts_d["Status"] = ts_d[pm].apply(
                lambda v: "In Range" if lo <= v <= hi else ("Below Min" if v < lo else "Above Max")
            )
            cols = [c for c in ["final_territory", "zip_count", pm, "Status"] if c in ts_d.columns]
            if "Workload_Index" in ts_d.columns and "Workload_Index" != pm:
                cols.append("Workload_Index")
            _styled_table(ts_d[cols], violation_col="Status",
                          violation_vals=["Below Min", "Above Max"])

        # ── 5. METRIC PERFORMANCE TABLE ──────────────────
        _sec("Metric Performance Report", tip="Achieved ranges vs. target bands for each constrained metric")
        rows = []
        for m, s in per_m.items():
            cfg_m = c_cfg.get(m, {})
            rows.append({
                "Metric": m,
                "Type": "HARD" if cfg_m.get("hard") else "SOFT",
                "Target Min": cfg_m.get("min", ""),
                "Target Max": cfg_m.get("max", ""),
                "Achieved Min": round(s["min"], 1),
                "Achieved Max": round(s["max"], 1),
                "Mean": round(s["mean"], 1),
                "CV %": round(s["cv_percent"], 1),
                "Violations": s["num_violating_min"] + s["num_violating_max"],
                "Status": "Pass" if (s["num_violating_min"] + s["num_violating_max"]) == 0 else "Fail",
            })
        rdf = pd.DataFrame(rows)
        _styled_table(rdf, violation_col="Status", violation_vals=["Fail"])

        # ── 6. WORKLOAD DISTRIBUTION CHART ───────────────
        _sec("Workload Distribution", tip="Histogram of workload values per territory with constraint band overlay")
        _distribution_chart(territory_summary, pm, c_cfg)

        # ── 7. DOWNLOADS ─────────────────────────────────
        _sec("Download Results")
        dl1, dl2, dl3, _ = st.columns([1, 1, 1, 1])
        for col, fn, lbl in [
            (dl1, "zip_territory_assignments.csv", "ZIP Assignments CSV"),
            (dl2, "territory_summary.csv",         "Territory Summary CSV"),
            (dl3, "territories.geojson",           "GeoJSON"),
        ]:
            fp = os.path.join(output_dir, fn)
            if os.path.exists(fp):
                with open(fp, "rb") as f:
                    col.download_button(lbl, f, file_name=fn, use_container_width=True)

        st.markdown(
            f'<div style="margin-top:16px;padding:12px 16px;background:{_C["card"]};'
            f'border:1px solid {_C["border"]};border-radius:8px;font-size:12px;color:{_C["txt2"]};">'
            f'Output: <code>{output_dir}</code> &nbsp;|&nbsp; '
            f'Territories: {n_terr} &nbsp;|&nbsp; '
            f'ZIPs: {len(df_final):,}</div>',
            unsafe_allow_html=True,
        )

        _footer()


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
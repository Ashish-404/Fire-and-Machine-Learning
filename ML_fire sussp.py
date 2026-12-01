# =============================================================================
#  FIRE SUSCEPTIBILITY MAPPING WITH MACHINE LEARNING (replaces MaxEnt)
# -----------------------------------------------------------------------------
#  Models compared:
#     GLM  = logistic regression (statistical baseline)
#     RF   = random forest
#     XGB  = XGBoost (gradient boosting)
#     FR   = frequency ratio (bivariate statistical benchmark)
#     ENS  = ensemble (mean of GLM, RF and XGB probabilities)
#
#  Inputs : 19 WorldClim bioclimatic variables, DEM (-> elevation, slope,
#           northness, eastness), national land-cover map 2023, roads and settlements
#           (HDX), population raster, FIRMS Terra MODIS active-fire points
#           (Collection 6.1, 1 November 2000 to 1 November 2026).
#  Outputs: cleaned fire / non-fire points, multicollinearity tables, spatial
#           cross-validation metrics, variable importance, probability maps
#           for every model, and the final 5-class fire susceptibility map.
#
#  HOW TO RUN
#   1. Install the packages once (Anaconda Prompt is easiest on Windows):
#        conda create -n fire -c conda-forge python=3.11 numpy pandas geopandas
#              rasterio scipy scikit-learn xgboost matplotlib statsmodels
#        conda activate fire
#      (or with pip only: pip install numpy pandas geopandas rasterio scipy
#       scikit-learn xgboost matplotlib statsmodels)
#   2. Run prepare_fire_points_csv.py first: it writes the fire points this
#      script reads (FIRE_FOLDER below).
#   3. Check the paths and fill in the land-cover classes (0.4) in STEP 0.
#   4. Run:  python fire_susceptibility_ml.py
#      or run it cell by cell (each "# %%" block) in Spyder / VS Code.
#   5. Read OUTPUT_DIR/run_log.txt first: it lists every check, every
#      removed point and every WARNING that needs your attention.
# =============================================================================


# %% ==========================================================================
# STEP 0. USER SETTINGS  (normally the only part you need to edit)
# =============================================================================
from pathlib import Path

# ---- Input files (paths on your computer) ------------------------------------
#   Every input is checked in STEP 1; a wrong path stops the run with a clear message.
BOUNDARY_FILE = Path(r"E:\Arc GIS\ArcMAP\Input\nepal")                 # .shp, or a folder holding exactly one .shp
BIOCLIM_FOLDER = Path(r"E:\world clim\wc2.1_30s_bio")                  # wc2.1_30s_bio_1.tif ... bio_19.tif (global files are fine)
DEM_FILE = Path(r"E:\Arc GIS\Q GIS\Input\Nepal_Copernicus_DEM_30m.tif")
LANDCOVER_FILES = Path(r"E:\Arc GIS\ArcMAP\Input\LULC FILES\LULC_2023\LULC\Landcover2023final1.tif")
                                                                        # one .tif, or a folder of tiles
ROADS_FILE = Path(r"E:\Nature\osgeonepal_npl_roads_osm_shp\roads_lines.shp")
SETTLEMENTS_FILES = [                                                   # HOT 'Populated Places' export (unzipped)
    Path(r"E:\Nature\hotosm_npl_populated_places_osm_shp\populated_places_points.shp"),
    Path(r"E:\Nature\hotosm_npl_populated_places_osm_shp\populated_places_polygons.shp"),
]
POPULATION_FILE = Path(r"E:\Nature\population density\npl_pd_2010_1km.tif")
                    # 2010 is used: the 2015 and 2020 files sum to far more people than the censuses
FIRE_FOLDER = Path(r"E:\Nature\Fire_Susceptibility\fire_points_csv\for_fire_susceptibility_ml")
                    # = the folder written by prepare_fire_points_csv.py (only that one CSV inside)
OUTPUT_DIR = Path(r"E:\Nature\Fire_Susceptibility\output")              # all results are written here

# ---- 0.1 Analysis grid ------------------------------------------------------
CELL_SIZE_M = 1000       # modelling cell size in metres (1 km = nominal MODIS fire pixel at nadir)
TARGET_EPSG = None       # None = automatic UTM zone from the study-area centre
                         # (Nepal: 32644 = UTM 44N west of 84 E, 32645 = UTM 45N east of 84 E)
DEM_WORK_RES_M = 30      # slope/aspect are computed at ~this resolution, then averaged
                         # to CELL_SIZE_M (use 90 if you run out of memory)

# ---- 0.2a Road classes (OpenStreetMap 'highway' tag) --------------------------------
#   Only motorable roads are used. Foot trails (path, footway, steps, ...) make up a large
#   share of mapped "roads" in Nepal; add "path" here to measure distance to trails as well.
ROAD_CLASS_FIELD = "highway"  # attribute that holds the road class; None = use every line
ROAD_CLASSES = ["motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
                "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
                "residential", "living_street", "service", "road", "track"]

# ---- 0.2 Population raster ----------------------------------------------------
POPULATION_TYPE = "density"   # "density" = persons per km2 (e.g. GPW density)
                              # "count"   = persons per pixel (e.g. WorldPop counts)

# ---- 0.3 Fire point curation -----------------------------------------------------
FIRE_START_DATE = "2000-11-01"   # first day of Terra MODIS fire locations in FIRMS (earlier
                                 # Terra data had calibration problems and are not distributed)
FIRE_END_DATE = "2026-11-01"     # last day kept (inclusive); None = keep all dates
FIRE_MONTHS = None            # e.g. [2, 3, 4, 5] to keep only the Feb-May fire season; None = all
KEEP_INSTRUMENT = "MODIS"     # rows from other instruments (e.g. VIIRS) are removed
KEEP_SATELLITES = ["Terra"]   # "Terra" and/or "Aqua" (FIRMS writes Terra/Aqua or T/A)
MODIS_MIN_CONFIDENCE = 30     # MODIS confidence is 0-100 %: < 30 low, 30-79 nominal, >= 80 high;
                              # 30 keeps nominal and high confidence detections
KEEP_FIRE_TYPES = [0]         # FIRMS 'type': 0 = presumed vegetation fire,
                              # 1 = volcano, 2 = other static land source, 3 = offshore
                              # ('type' exists only in standard-quality data; see STEP 4.4)

# ---- 0.4 Land cover classes of Landcover2023final1.tif (Esri 10 m Land Use/Land Cover legend) ----
#   If the map holds a code that is not listed here (e.g. a no-data value such as 255 written
#   when the tiles were mosaicked), the run STOPS after STEP 3 and lists every code it found
#   with its share of Nepal, so nothing is guessed.
LULC_CLASS_NAMES = {1: "water", 2: "trees", 4: "flooded_vegetation", 5: "crops",
                    7: "built_area", 8: "bare_ground", 9: "snow_ice", 10: "clouds",
                    11: "rangeland"}
LULC_NODATA = 0               # Esri tiles use 0 for "no data"
LULC_EXCLUDE = [1, 9, 10]     # cannot burn, removed from the modelling area: water, snow/ice, clouds
MODEL_DOMAIN_CLASSES = [2]    # land cover the models are fitted to and mapped on (1 km majority class).
                              # [2] = forest only: matches fire points kept in forest (prepare_fire_points_csv.py),
                              #   so non-fire points also come from forest and land cover is not a predictor.
                              # None = all burnable land cover: use only with fire points from all land cover
                              #   (FOREST_FILTER = False), otherwise land cover separates the two samples trivially.
MIN_SAMPLES_PER_LULC_CLASS = 10   # classes with fewer sample points get no own dummy (see STEP 8)

# ---- 0.5 Non-fire (pseudo-absence) points -------------------------------------------
ABSENCE_RATIO = 1             # non-fire points per fire point (1 = balanced 1:1)
ABSENCE_BUFFER_M = 2000       # non-fire cells must be MORE than this distance (centre to centre)
                              # from every fire cell; 2000 m leaves at least one empty 1 km cell,
                              # because MODIS pixels grow larger than 1 km away from nadir

# ---- 0.6 Multicollinearity ------------------------------------------------------------
CORRELATION_THRESHOLD = 0.70  # |Pearson r| at or above this -> one variable of the pair removed
VIF_THRESHOLD = 10            # VIF at or above this -> variable removed (stepwise); 5 is stricter
FORCE_KEEP = []               # variables that must never be removed, e.g. ["elevation"]

# ---- 0.7 Validation ----------------------------------------------------------------------
N_FOLDS = 5                   # number of cross-validation folds
BLOCK_SIZE_M = 10_000         # size of spatial blocks for spatial cross-validation (m)
PERMUTATION_REPEATS = 5       # repeats for permutation importance

# ---- 0.8 Models ------------------------------------------------------------------------------
TUNE_HYPERPARAMETERS = False  # True = random search for RF and XGB (slower; see STEP 10)
RF_PARAMS = dict(n_estimators=500, max_features="sqrt", min_samples_leaf=1)
XGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=1)
FINAL_MODEL = "best"          # "best" = highest mean spatial-CV AUC,
                              # or force one of: "glm", "rf", "xgb", "fr", "ensemble"
ENSEMBLE_MIN_AUC = 0.70       # GLM/RF/XGB enter the final ensemble only if spatial-CV AUC >= this

# ---- 0.9 Final classified map ---------------------------------------------------------------
N_CLASSES = 5
CLASS_METHOD = "natural_breaks"   # "natural_breaks" (Jenks), "quantile" or "equal_interval"
CLASS_LABELS = ["Very low", "Low", "Moderate", "High", "Very high"]
CLASS_COLORS = ["#1a9641", "#a6d96a", "#ffffbf", "#fdae61", "#d7191c"]

# ---- 0.10 Future climate projections (optional) ----------------------------------------------
#   WorldClim 2.1 CMIP6 'bioc' GeoTIFFs: one file per climate model, scenario and period, holding
#   bio1 ... bio19 as bands 1 ... 19. The final model is applied with the future climate; all other
#   predictors (terrain, roads, settlements, population, forest domain) stay at present values.
#   [] = no projections.
FUTURE_CLIMATE_FILES = [
    Path(r"E:\world clim\wc2.1_30s_bioc_BCC-CSM2-MR_ssp245_2021-2040.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_BCC-CSM2-MR_ssp245_2041-2060.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_BCC-CSM2-MR_ssp245_2061-2080.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_BCC-CSM2-MR_ssp245_2081-2100.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_BCC-CSM2-MR_ssp585_2021-2040.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_BCC-CSM2-MR_ssp585_2041-2060.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_BCC-CSM2-MR_ssp585_2061-2080.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_BCC-CSM2-MR_ssp585_2081-2100.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_ACCESS-CM2_ssp245_2021-2040.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_ACCESS-CM2_ssp245_2041-2060.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_ACCESS-CM2_ssp245_2061-2080.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_ACCESS-CM2_ssp245_2081-2100.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_ACCESS-CM2_ssp585_2021-2040.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_ACCESS-CM2_ssp585_2041-2060.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_ACCESS-CM2_ssp585_2061-2080.tif"),
    Path(r"E:\world clim\wc2.1_30s_bioc_ACCESS-CM2_ssp585_2081-2100.tif"),
]   # with two or more climate models per scenario and period, their mean and agreement are also written

RANDOM_SEED = 42              # makes every random step reproducible


# %% ==========================================================================
# STEP 1. IMPORTS, OUTPUT FOLDERS, LOG FILE AND HELPER FUNCTIONS
# =============================================================================
import datetime
import json
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import matplotlib
matplotlib.use("Agg")                     # figures are saved to files, no pop-up windows
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"], "mathtext.default": "regular"})
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

T_START = time.time()
RNG = np.random.default_rng(RANDOM_SEED)

# ---- 1.1 Output folders --------------------------------------------------------
DIRS = {
    "pred": OUTPUT_DIR / "01_predictor_layers",
    "fire": OUTPUT_DIR / "02_fire_and_nonfire_points",
    "mc":   OUTPUT_DIR / "03_multicollinearity",
    "eval": OUTPUT_DIR / "04_model_evaluation",
    "imp":  OUTPUT_DIR / "05_variable_importance",
    "maps": OUTPUT_DIR / "06_susceptibility_maps",
    "future": OUTPUT_DIR / "07_future_projections",
}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

# ---- 1.2 Log file: everything printed is also written to run_log.txt ---------------------
LOG_FILE = OUTPUT_DIR / "run_log.txt"
LOG_FILE.write_text("", encoding="utf-8")
WARNING_LIST = []


def log(msg=""):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def warn(msg):
    """A data issue you should look at. Collected and repeated at the end of the log."""
    WARNING_LIST.append(msg)
    log("WARNING: " + msg)


def step(title):
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


# ---- 1.3 Small helpers ----------------------------------------------------------------
RASTER_EXT = (".tif", ".tiff")


def list_files(folder, extensions):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in extensions)


def utm_epsg(lon, lat):
    """EPSG code of the WGS 84 / UTM zone that contains (lon, lat)."""
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def polygon_part(geom):
    """Keep only the polygon part of a geometry (make_valid can return lines too)."""
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    parts = [g for g in getattr(geom, "geoms", []) if g.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts)


def write_raster(path, array, dtype="float32", nodata=-9999, colormap=None):
    """Write a 2-D array on the analysis grid to a compressed GeoTIFF."""
    arr = np.asarray(array)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.where(np.isfinite(arr), arr, nodata)
    with rasterio.open(path, "w", driver="GTiff", height=GRID["height"], width=GRID["width"],
                       count=1, dtype=dtype, crs=GRID["crs"], transform=GRID["transform"],
                       nodata=nodata, compress="deflate") as dst:
        dst.write(arr.astype(dtype), 1)
        if colormap is not None:
            dst.write_colormap(1, colormap)


def cell_centres(rows, cols):
    """Projected x, y of the centre of grid cells."""
    x = GRID["x0"] + (np.asarray(cols) + 0.5) * CELL_SIZE_M
    y = GRID["y1"] - (np.asarray(rows) + 0.5) * CELL_SIZE_M
    return x, y


def xy_to_rowcol(x, y):
    """Grid row/col for projected coordinates (-1 if outside the grid)."""
    col = np.floor((np.asarray(x) - GRID["x0"]) / CELL_SIZE_M).astype(int)
    row = np.floor((GRID["y1"] - np.asarray(y)) / CELL_SIZE_M).astype(int)
    outside = (col < 0) | (col >= GRID["width"]) | (row < 0) | (row >= GRID["height"])
    col[outside] = -1
    row[outside] = -1
    return row, col


def save_points(path, x, y, attributes=None):
    """Save projected points (plus an attribute table) to a GeoPackage."""
    df = pd.DataFrame(attributes if attributes is not None else {})
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(x, y), crs=GRID["crs"])
    gdf.to_file(path, driver="GPKG")


# ---- 1.4 Check that every input exists before doing any work -----------------------------
step("STEP 1. Checking inputs")
problems = []
if BOUNDARY_FILE.is_dir():                      # a folder was given: use the single .shp inside
    shps = sorted(BOUNDARY_FILE.glob("*.shp"))
    if len(shps) != 1:
        problems.append(f"{BOUNDARY_FILE} must contain exactly one .shp (found: {[p.name for p in shps]}); "
                        "set BOUNDARY_FILE to the .shp itself")
    else:
        BOUNDARY_FILE = shps[0]
for p in [BOUNDARY_FILE, DEM_FILE, ROADS_FILE, *SETTLEMENTS_FILES, POPULATION_FILE, LANDCOVER_FILES]:
    if not p.exists():
        problems.append(f"Not found: {p}")
for p in FUTURE_CLIMATE_FILES:
    if not Path(p).is_file():
        problems.append(f"Future climate file not found: {p}")
for folder in [BIOCLIM_FOLDER, FIRE_FOLDER]:
    if not folder.is_dir():
        problems.append(f"Folder not found: {folder}")
if problems:
    raise FileNotFoundError("\n".join(problems))
log(f"Boundary     : {BOUNDARY_FILE}")
log(f"Output folder: {OUTPUT_DIR}")
log("All input files and folders found.")


# %% ==========================================================================
# STEP 2. STUDY AREA AND THE COMMON ANALYSIS GRID
#   Every layer is resampled to ONE grid (same projection, origin, cell size,
#   number of rows/columns). This replaces "Extract by mask" + "Raster to ASCII".
# =============================================================================
step("STEP 2. Study area and analysis grid")

boundary_gdf = gpd.read_file(BOUNDARY_FILE)
if boundary_gdf.crs is None:
    raise ValueError("The boundary file has no coordinate system (.prj missing). Define it in GIS first.")
boundary_gdf = boundary_gdf[boundary_gdf.geometry.notna() & ~boundary_gdf.geometry.is_empty]

# Centre of the study area in longitude/latitude -> UTM zone
geom_wgs84 = polygon_part(shapely.make_valid(shapely.union_all(boundary_gdf.to_crs(4326).geometry.values)))
centre = geom_wgs84.centroid
epsg = TARGET_EPSG if TARGET_EPSG else utm_epsg(centre.x, centre.y)
log(f"Study-area centre: {centre.x:.4f} E, {centre.y:.4f} N  ->  projected CRS EPSG:{epsg}")

BOUNDARY = polygon_part(shapely.make_valid(shapely.union_all(boundary_gdf.to_crs(epsg).geometry.values)))
shapely.prepare(BOUNDARY)

# Grid edges snapped outward to whole cells
xmin, ymin, xmax, ymax = BOUNDARY.bounds
x0 = np.floor(xmin / CELL_SIZE_M) * CELL_SIZE_M
y1 = np.ceil(ymax / CELL_SIZE_M) * CELL_SIZE_M
width = int(np.ceil((xmax - x0) / CELL_SIZE_M))
height = int(np.ceil((y1 - ymin) / CELL_SIZE_M))
GRID = dict(crs=CRS.from_epsg(epsg), transform=from_origin(x0, y1, CELL_SIZE_M, CELL_SIZE_M),
            width=width, height=height, x0=x0, y1=y1)
CELL_AREA_KM2 = CELL_SIZE_M ** 2 / 1e6

# Cells whose centre lies inside the boundary
BOUNDARY_MASK = geometry_mask([BOUNDARY], out_shape=(height, width),
                              transform=GRID["transform"], invert=True)
log(f"Grid: {width} columns x {height} rows, cell = {CELL_SIZE_M} m")
log(f"Study area: {BOUNDARY.area / 1e6:,.1f} km2 ({BOUNDARY_MASK.sum():,} cells inside the boundary)")


# %% ==========================================================================
# STEP 3. PREDICTOR LAYERS ON THE COMMON GRID
#   Resampling rules (chosen automatically per layer):
#     continuous, source finer than grid   -> average of all source pixels
#     continuous, source coarser than grid -> bilinear interpolation
#     categorical (land cover)             -> majority (mode) / nearest
# =============================================================================
step("STEP 3. Preparing predictor layers")
PRED = {}   # name -> 2-D float array on the grid (NaN = no data)


def source_pixel_size_m(path):
    with rasterio.open(path) as src:
        size = abs(src.res[1])
        return size * 111_320 if src.crs.is_geographic else size


def choose_resampling(path, kind):
    finer = source_pixel_size_m(path) < CELL_SIZE_M
    if kind == "continuous":
        return Resampling.average if finer else Resampling.bilinear
    return Resampling.mode if finer else Resampling.nearest


def warp_to_grid(path, resampling, categorical=False, default_nodata=None, band=1):
    """Reproject + resample one raster band onto the analysis grid.
    Only the part of the file covering the grid is read (works with global files)."""
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"{Path(path).name} has no coordinate system. Define it in GIS first.")
        src_nodata = src.nodata if src.nodata is not None else default_nodata
        if categorical:
            out_nodata = src_nodata if src_nodata is not None else 0
            dtype = src.dtypes[0]
        else:
            out_nodata, dtype = np.nan, "float32"
        with WarpedVRT(src, crs=GRID["crs"], transform=GRID["transform"],
                       width=GRID["width"], height=GRID["height"], resampling=resampling,
                       src_nodata=src_nodata, nodata=out_nodata, dtype=dtype) as vrt:
            arr = vrt.read(band)
    if categorical:
        return arr, out_nodata
    return arr.astype("float32")


# ---- 3.1 Nineteen bioclimatic variables (WorldClim) ----------------------------------
bio_files = {}
for p in list_files(BIOCLIM_FOLDER, RASTER_EXT):
    m = re.search(r"bio[_\-]?(\d{1,2})(?!\d)", p.stem, flags=re.IGNORECASE)
    if m and 1 <= int(m.group(1)) <= 19:
        n = int(m.group(1))
        if n in bio_files:
            raise ValueError(f"Two files for bio{n}: {bio_files[n].name} and {p.name}")
        bio_files[n] = p
missing_bio = sorted(set(range(1, 20)) - set(bio_files))
if missing_bio:
    raise ValueError(f"Bioclim variables missing in {BIOCLIM_FOLDER}: {missing_bio}")
for n in range(1, 20):
    method = choose_resampling(bio_files[n], "continuous")
    PRED[f"bio{n}"] = warp_to_grid(bio_files[n], method)
log(f"bio1-bio19 read from {BIOCLIM_FOLDER.name}/ ({method.name} resampling)")

# ---- 3.2 DEM -> elevation, slope, northness, eastness -------------------------------------
#  The DEM is projected to a fine grid nested inside the analysis grid
#  (fine cell = CELL_SIZE_M / f). Slope and aspect are computed on this fine
#  grid and then averaged over each analysis cell, so a 1 km cell gets the
#  mean slope of its ~30 m pixels (not the slope of a smoothed 1 km DEM).
#  Aspect is circular (359 deg is next to 1 deg), so it is converted into:
#     northness = cos(aspect)  (+1 = north-facing, -1 = south-facing)
#     eastness  = sin(aspect)  (+1 = east-facing,  -1 = west-facing)
#  Flat pixels get 0 for both.
f = max(1, int(round(CELL_SIZE_M / DEM_WORK_RES_M)))
fine_res = CELL_SIZE_M / f
fine_w, fine_h = GRID["width"] * f, GRID["height"] * f
fine_transform = from_origin(GRID["x0"], GRID["y1"], fine_res, fine_res)
elev = np.full((GRID["height"], GRID["width"]), np.nan, dtype="float32")
slope = elev.copy()
north = elev.copy()
east = elev.copy()
rows_per_strip = max(2, int(5e6 // (fine_w * f)))   # process in strips to save memory


def block_mean(a, nrows):
    """Average f x f fine pixels into one analysis cell (NaN ignored)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a.reshape(nrows, f, GRID["width"], f), axis=(1, 3))


with rasterio.open(DEM_FILE) as src:
    if src.crs is None:
        raise ValueError("The DEM has no coordinate system. Define it in GIS first.")
    with WarpedVRT(src, crs=GRID["crs"], transform=fine_transform, width=fine_w, height=fine_h,
                   resampling=Resampling.bilinear, src_nodata=src.nodata, nodata=np.nan,
                   dtype="float32") as vrt:
        for r0 in range(0, GRID["height"], rows_per_strip):
            r1 = min(GRID["height"], r0 + rows_per_strip)
            fr0, fr1 = r0 * f, r1 * f
            pad_top = 1 if fr0 > 0 else 0               # one extra row above/below so the
            pad_bot = 1 if fr1 < fine_h else 0           # gradient is correct at strip edges
            z = vrt.read(1, window=Window(0, fr0 - pad_top, fine_w,
                                          fr1 - fr0 + pad_top + pad_bot)).astype("float64")
            dz_drow, dz_dcol = np.gradient(z, fine_res)  # row axis points south, col axis east
            z = z[pad_top:z.shape[0] - pad_bot]
            dz_drow = dz_drow[pad_top:dz_drow.shape[0] - pad_bot]
            dz_dcol = dz_dcol[pad_top:dz_dcol.shape[0] - pad_bot]
            g = np.hypot(dz_drow, dz_dcol)               # steepness (rise / run)
            with np.errstate(invalid="ignore", divide="ignore"):
                nth = np.where(g > 0, dz_drow / g, 0.0)  # downslope towards north -> +1
                est = np.where(g > 0, -dz_dcol / g, 0.0) # downslope towards east  -> +1
            nodata_px = ~np.isfinite(z) | ~np.isfinite(g)
            slp = np.degrees(np.arctan(g))
            for a in (slp, nth, est):
                a[nodata_px] = np.nan
            nr = r1 - r0
            elev[r0:r1] = block_mean(z, nr)
            slope[r0:r1] = block_mean(slp, nr)
            north[r0:r1] = block_mean(nth, nr)
            east[r0:r1] = block_mean(est, nr)
PRED["elevation"] = elev
PRED["slope"] = slope
PRED["northness"] = north
PRED["eastness"] = east
aspect_deg = (np.degrees(np.arctan2(east, north)) + 360) % 360   # for reference maps only
aspect_deg[(np.abs(north) < 1e-6) & (np.abs(east) < 1e-6)] = -1  # -1 = flat
log(f"DEM processed at {fine_res:.1f} m and averaged to {CELL_SIZE_M} m "
    f"(elevation, slope, northness, eastness)")

# ---- 3.3 Land cover (one national map, or several tiles possibly in different projections) ----
lulc_tiles = [LANDCOVER_FILES] if LANDCOVER_FILES.is_file() else list_files(LANDCOVER_FILES, RASTER_EXT)
if not lulc_tiles:
    raise FileNotFoundError(f"No GeoTIFF found in {LANDCOVER_FILES}")
lulc = np.full((GRID["height"], GRID["width"]), np.nan, dtype="float32")
for tile in lulc_tiles:
    arr, nd = warp_to_grid(tile, choose_resampling(tile, "categorical"), categorical=True,
                           default_nodata=LULC_NODATA)
    arr = arr.astype("float32")
    arr[(arr == nd) | (arr == LULC_NODATA)] = np.nan
    fill = np.isnan(lulc) & ~np.isnan(arr)            # first tile wins where tiles overlap
    lulc[fill] = arr[fill]
PRED["lulc"] = lulc
log(f"Land cover: {len(lulc_tiles)} tile(s) merged with majority (mode) resampling")

# ---- 3.4 Population ---------------------------------------------------------------------------
if POPULATION_TYPE == "count":
    pop = warp_to_grid(POPULATION_FILE, Resampling.sum) / CELL_AREA_KM2   # persons per km2
    log("Population counts summed per cell and converted to persons/km2")
elif POPULATION_TYPE == "density":
    pop = warp_to_grid(POPULATION_FILE, choose_resampling(POPULATION_FILE, "continuous"))
    log("Population density resampled to the grid (persons/km2)")
else:
    raise ValueError('POPULATION_TYPE must be "density" or "count"')
PRED["pop_density"] = pop


# ---- 3.5 Distance to roads and settlements (exact distance from each cell centre) --------------
def distance_to_features(vector_files, label, class_field=None, keep_classes=None):
    """Exact distance (m) from every cell centre to the nearest feature of one or more files.
    Lines and polygons count from their nearest edge; a cell inside a polygon gets 0."""
    parts = []
    for vf in ([vector_files] if isinstance(vector_files, (str, Path)) else vector_files):
        g = gpd.read_file(vf)
        if g.crs is None:
            raise ValueError(f"{Path(vf).name} has no coordinate system.")
        n_read = len(g)
        if class_field and keep_classes is not None and class_field in g.columns:
            g = g[g[class_field].isin(keep_classes)]
            log(f"  {Path(vf).name}: {n_read:,} features, {len(g):,} kept "
                f"({class_field} in the {len(keep_classes)} classes of ROAD_CLASSES)")
        elif class_field and keep_classes is not None:
            warn(f"{Path(vf).name} has no '{class_field}' column; all {n_read:,} features used.")
        else:
            log(f"  {Path(vf).name}: {n_read:,} features")
        parts.append(g[["geometry"]].to_crs(GRID["crs"]))
    gdf = pd.concat(parts, ignore_index=True)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if len(gdf) == 0:
        raise ValueError(f"No {label} geometries left to measure distance to.")
    tree = shapely.STRtree(gdf.geometry.values)
    out = np.full((GRID["height"], GRID["width"]), np.nan, dtype="float32")
    rows, cols = np.nonzero(BOUNDARY_MASK)
    for s in range(0, len(rows), 500_000):                       # in chunks to save memory
        r, c = rows[s:s + 500_000], cols[s:s + 500_000]
        x, y = cell_centres(r, c)
        idx, dist = tree.query_nearest(shapely.points(x, y), return_distance=True, all_matches=False)
        d = np.full(len(r), np.nan)
        d[idx[0]] = dist
        out[r, c] = d
    log(f"Distance to {label}: {len(gdf):,} features, "
        f"{np.nanmin(out):,.0f} - {np.nanmax(out):,.0f} m inside the study area")
    return out


PRED["dist_road"] = distance_to_features(ROADS_FILE, "roads", ROAD_CLASS_FIELD, ROAD_CLASSES)
PRED["dist_settlement"] = distance_to_features(SETTLEMENTS_FILES, "settlements")

# ---- 3.6 Clip every layer to the boundary and run quality checks -----------------------------
for name in PRED:
    PRED[name][~BOUNDARY_MASK] = np.nan

summary_rows = []
for name, arr in PRED.items():
    inside = arr[BOUNDARY_MASK]
    pct_missing = 100 * np.isnan(inside).mean()
    valid = inside[~np.isnan(inside)]
    if valid.size == 0:
        raise ValueError(f"Layer '{name}' has no data inside the study area. Check its extent/CRS.")
    summary_rows.append(dict(layer=name, pct_missing_inside_boundary=round(pct_missing, 3),
                             min=float(valid.min()), max=float(valid.max()),
                             mean=float(valid.mean()), std=float(valid.std())))
    if pct_missing > 1:
        warn(f"Layer '{name}' has no data in {pct_missing:.1f}% of the study area "
             f"(those cells are excluded from the model). Check that the file covers the whole area.")
layer_summary = pd.DataFrame(summary_rows)
layer_summary.to_csv(DIRS["pred"] / "layer_summary.csv", index=False)

# Plausibility checks on units
if layer_summary.set_index("layer").loc["bio1", "max"] > 60:
    warn("bio1 (annual mean temperature) > 60: values look scaled x10 (WorldClim 1.4). "
         "Fine for the models, but divide by 10 when you report temperatures.")
e = layer_summary.set_index("layer").loc["elevation"]
if e["min"] < -100 or e["max"] > 9000:
    warn(f"Elevation range {e['min']:.0f} - {e['max']:.0f} m looks implausible; check the DEM nodata value.")
codes_found = sorted(int(c) for c in np.unique(lulc[BOUNDARY_MASK & ~np.isnan(lulc)]))
lulc_comp = pd.Series(lulc[BOUNDARY_MASK]).value_counts(normalize=True, dropna=False) * 100
lulc_comp = lulc_comp.rename(index=lambda c: "no data" if pd.isna(c) else f"{int(c)} {LULC_CLASS_NAMES.get(int(c), '?')}")
lulc_comp.rename("pct_of_study_area").to_csv(DIRS["pred"] / "landcover_composition.csv")
log("Land-cover composition (% of study area): " +
    ", ".join(f"{k}: {v:.1f}" for k, v in lulc_comp.items()))
unknown = [c for c in codes_found if c not in LULC_CLASS_NAMES]
if unknown:
    raise ValueError(f"Land-cover codes {unknown} have no name in LULC_CLASS_NAMES (STEP 0.4). "
                     f"Codes found (% of Nepal): {lulc_comp.round(2).to_dict()}. Fill in the names from "
                     "your legend, list the classes that cannot burn in LULC_EXCLUDE, and run again.")
not_in_map = [c for c in LULC_EXCLUDE if c not in codes_found]
if not_in_map:
    log(f"Note: LULC_EXCLUDE codes {not_in_map} do not occur in the land-cover map at {CELL_SIZE_M} m.")

# ---- 3.7 Modelling domain = inside boundary + all layers have data + burnable land cover ------
DOMAIN = BOUNDARY_MASK.copy()
for arr in PRED.values():
    DOMAIN &= np.isfinite(arr)
excluded_lc = np.isin(lulc, LULC_EXCLUDE)
if MODEL_DOMAIN_CLASSES:
    excluded_lc |= np.isfinite(lulc) & ~np.isin(lulc, MODEL_DOMAIN_CLASSES)
DOMAIN &= ~excluded_lc
N_DOMAIN = int(DOMAIN.sum())
removed_as = (f"outside {[LULC_CLASS_NAMES.get(c, str(c)) for c in MODEL_DOMAIN_CLASSES]}" if MODEL_DOMAIN_CLASSES
              else ", ".join(LULC_CLASS_NAMES.get(c, str(c)) for c in LULC_EXCLUDE))
log(f"Modelling domain: {N_DOMAIN:,} cells = {N_DOMAIN * CELL_AREA_KM2:,.1f} km2 "
    f"({100 * N_DOMAIN / BOUNDARY_MASK.sum():.1f}% of the study area; "
    f"{(excluded_lc & BOUNDARY_MASK).sum():,} cells removed as {removed_as})")
USE_LULC = len(np.unique(lulc[DOMAIN])) > 1          # land cover is a predictor only if it varies in the domain
if not USE_LULC:
    log("Land cover has one class in the modelling domain, so it is not used as a predictor.")

# ---- 3.8 Save the prepared layers (open them in ArcGIS/QGIS to check) ----------------------------
for name, arr in PRED.items():
    write_raster(DIRS["pred"] / f"{name}.tif", arr)
write_raster(DIRS["pred"] / "aspect_degrees_reference.tif", np.where(BOUNDARY_MASK, aspect_deg, np.nan))
write_raster(DIRS["pred"] / "modelling_domain.tif", DOMAIN.astype("uint8"), dtype="uint8", nodata=255)
log(f"{len(PRED)} predictor layers saved to {DIRS['pred'].name}/ (check layer_summary.csv)")


# %% ==========================================================================
# STEP 4. FIRE POINTS (FIRMS TERRA MODIS): CURATION
#   Every filter is logged in fire_curation_summary.csv so you can report
#   exactly how many detections were removed and why.
# =============================================================================
step("STEP 4. Curating Terra MODIS fire points")
curation = []


def record(stage, df_now, n_before, note=""):
    curation.append(dict(stage=stage, remaining=len(df_now), removed=n_before - len(df_now), note=note))
    log(f"  {stage:<45} remaining {len(df_now):>8,}  removed {n_before - len(df_now):>7,}  {note}")


frames = []
for p in sorted(FIRE_FOLDER.iterdir()):
    suffix = p.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(p, low_memory=False)
    elif suffix in (".shp", ".gpkg", ".geojson"):
        g = gpd.read_file(p)
        df = pd.DataFrame(g.drop(columns="geometry"))
        cols_lower = [c.lower() for c in df.columns]
        if "latitude" not in cols_lower or "longitude" not in cols_lower:
            g84 = g.to_crs(4326)
            df["latitude"], df["longitude"] = g84.geometry.y.values, g84.geometry.x.values
    else:
        continue
    df.columns = [str(c).strip().lower() for c in df.columns]
    df["source_file"] = p.name
    frames.append(df)
    log(f"  read {len(df):,} detections from {p.name}")
if not frames:
    raise FileNotFoundError(f"No .csv/.shp fire files found in {FIRE_FOLDER}")
fire = pd.concat(frames, ignore_index=True)
for col in ("latitude", "longitude"):
    if col not in fire.columns:
        raise ValueError(f"Fire files must contain a '{col}' column.")

n = len(fire)
record("raw detections (all files)", fire, n)

# 4.1 valid coordinates
n = len(fire)
fire["latitude"] = pd.to_numeric(fire["latitude"], errors="coerce")
fire["longitude"] = pd.to_numeric(fire["longitude"], errors="coerce")
fire = fire[fire["latitude"].between(-90, 90) & fire["longitude"].between(-180, 180)]
record("valid coordinates", fire, n)

# 4.2 date and season filters
if "acq_date" in fire.columns:
    fire["acq_date"] = pd.to_datetime(fire["acq_date"], errors="coerce")
    n = len(fire)
    keep = fire["acq_date"].notna()
    if FIRE_START_DATE:
        keep &= fire["acq_date"] >= pd.Timestamp(FIRE_START_DATE)
    if FIRE_END_DATE:
        keep &= fire["acq_date"] <= pd.Timestamp(FIRE_END_DATE)
    if FIRE_MONTHS:
        keep &= fire["acq_date"].dt.month.isin(FIRE_MONTHS)
    fire = fire[keep]
    record("date / season filter", fire, n,
           f"{FIRE_START_DATE or 'start'} to {FIRE_END_DATE or 'end'}, months={FIRE_MONTHS or 'all'}")
elif FIRE_START_DATE or FIRE_END_DATE or FIRE_MONTHS:
    warn("Date filters were set but the fire files have no 'acq_date' column; dates NOT filtered.")

# 4.3 instrument and satellite: keep Terra MODIS only
n = len(fire)
if "instrument" in fire.columns:
    fire = fire[fire["instrument"].astype(str).str.strip().str.upper() == KEEP_INSTRUMENT.upper()]
    record("instrument filter", fire, n, f"kept {KEEP_INSTRUMENT}")
else:
    warn("Fire files have no 'instrument' column; make sure they contain MODIS data only.")
n = len(fire)
if "satellite" in fire.columns:
    sat_names = {"t": "terra", "terra": "terra", "a": "aqua", "aqua": "aqua"}
    sat = fire["satellite"].astype(str).str.strip().str.lower().map(sat_names)
    fire = fire[sat.isin([k.lower() for k in KEEP_SATELLITES])]
    record("satellite filter", fire, n, f"kept {KEEP_SATELLITES}")
else:
    warn("Fire files have no 'satellite' column; Terra and Aqua detections could NOT be separated.")
if len(fire) == 0:
    raise ValueError(f"No {KEEP_INSTRUMENT} detections from {KEEP_SATELLITES} in the fire files.")
if "version" in fire.columns:
    log("  processing versions present: " +
        ", ".join(f"{v} = {c:,}" for v, c in fire["version"].astype(str).value_counts().items()))

# 4.4 fire type (static sources such as industry / volcano / offshore removed)
#   'type' is filled only in standard-quality (archive) data. Near-real-time (NRT)
#   rows, usually the most recent ~2 months, have no type; they are kept and counted.
n = len(fire)
if "type" in fire.columns:
    ftype = pd.to_numeric(fire["type"], errors="coerce")
    no_type = ftype.isna()
    fire = fire[ftype.isin(KEEP_FIRE_TYPES) | no_type]
    record("type filter", fire, n, f"kept type {KEEP_FIRE_TYPES} (0 = presumed vegetation fire)")
    n_no_type = int(no_type[fire.index].sum())
    if n_no_type:
        warn(f"{n_no_type:,} detections have no 'type' value (near-real-time data) and were kept "
             "unfiltered. Re-download once standard data cover the whole period to remove static sources.")
else:
    warn("Fire files have no 'type' column (typical of NRT downloads). Static non-vegetation "
         "sources could not be removed. Use the FIRMS 'Archive / Standard' download if possible.")

# 4.5 detection confidence (MODIS: numeric 0-100 %)
n = len(fire)
if "confidence" in fire.columns:
    conf_num = pd.to_numeric(fire["confidence"], errors="coerce")
    fire = fire[conf_num >= MODIS_MIN_CONFIDENCE].assign(confidence=conf_num)
    record("confidence filter", fire, n, f">= {MODIS_MIN_CONFIDENCE} % (nominal and high)")
else:
    warn("Fire files have no 'confidence' column; low-confidence detections NOT removed.")

# 4.6 exact duplicates (same place, date, time and satellite; e.g. overlapping downloads,
#     or the same download read once as .csv and once as .shp)
#   The .shp version stores acq_time as text ("0740") and the .csv as a number (740),
#   and satellite may be "Terra" or "T", so these are made uniform before comparing.
n = len(fire)
dup_key = pd.DataFrame({"lat": fire["latitude"].round(4), "lon": fire["longitude"].round(4)},
                       index=fire.index)
if "acq_date" in fire.columns:
    dup_key["date"] = fire["acq_date"]
if "acq_time" in fire.columns:
    dup_key["time"] = pd.to_numeric(fire["acq_time"], errors="coerce")
if "satellite" in fire.columns:
    dup_key["sat"] = fire["satellite"].astype(str).str.strip().str.lower().str[0]
fire = fire[~dup_key.duplicated()]
record("exact duplicate records removed", fire, n)

# 4.7 inside the study-area polygon
gfire = gpd.GeoDataFrame(fire, geometry=gpd.points_from_xy(fire["longitude"], fire["latitude"]),
                         crs=4326).to_crs(GRID["crs"])
fx, fy = gfire.geometry.x.to_numpy(), gfire.geometry.y.to_numpy()
inside = shapely.contains_xy(BOUNDARY, fx, fy)
n = len(gfire)
gfire, fx, fy = gfire[inside], fx[inside], fy[inside]
record("inside study-area boundary", gfire, n)

# 4.8 inside the modelling domain (cell has all predictors and burnable land cover)
frow, fcol = xy_to_rowcol(fx, fy)
in_domain = (frow >= 0) & DOMAIN[np.clip(frow, 0, None), np.clip(fcol, 0, None)]
n_lc = int(((frow >= 0) & excluded_lc[np.clip(frow, 0, None), np.clip(fcol, 0, None)]).sum())
n = len(gfire)
gfire, frow, fcol = gfire[in_domain], frow[in_domain], fcol[in_domain]
record("inside modelling domain", gfire, n,
       f"{n_lc} on excluded land cover, rest on cells with missing predictor data")
if len(gfire) == 0:
    raise ValueError("No fire detections left after curation. Check the filters in STEP 0.")
gfire = gfire.assign(row=frow, col=fcol)
for col in gfire.columns:                      # mixed text/number columns cannot be written to GPKG
    if col != "geometry" and gfire[col].dtype == object:
        gfire[col] = gfire[col].astype(str)
gfire.to_file(DIRS["fire"] / "fire_detections_clean.gpkg", driver="GPKG")

# 4.9 detections per year and month (check for gaps and trends before modelling)
#   Terra's orbit drifted from 2020 onwards (overpass earlier in the morning),
#   which can change detection rates in the last years; inspect this table.
if "acq_date" in gfire.columns:
    yr = pd.to_datetime(gfire["acq_date"], errors="coerce")
    per_year = (pd.crosstab(yr.dt.year.rename("year"), yr.dt.month.rename("month"))
                .reindex(columns=range(1, 13), fill_value=0))
    per_year["total"] = per_year.sum(axis=1)
    per_year.to_csv(DIRS["fire"] / "fire_detections_per_year_month.csv")
    log(f"  detections per year written ({int(yr.dt.year.min())}-{int(yr.dt.year.max())}); "
        f"months with most detections: {per_year.drop(columns='total').sum().nlargest(3).index.tolist()}")

# 4.10 thinning: one fire point per grid cell
#   Repeated detections of the same fire (several days or years) fall in
#   the same cell; keeping them all would over-weight those places and inflate
#   spatial autocorrelation. The number of detections per cell is kept as a column.
cell_id = frow * GRID["width"] + fcol
counts = pd.Series(cell_id).value_counts()
fire_cells = counts.index.to_numpy()
fire_rows, fire_cols = fire_cells // GRID["width"], fire_cells % GRID["width"]
curation.append(dict(stage="thinned: one point per grid cell (final fire points)",
                     remaining=len(fire_cells), removed=len(gfire) - len(fire_cells),
                     note=f"cell size {CELL_SIZE_M} m"))
log(f"  {'thinned: one point per grid cell':<45} remaining {len(fire_cells):>8,}  "
    f"removed {len(gfire) - len(fire_cells):>7,}")
pd.DataFrame(curation).to_csv(DIRS["fire"] / "fire_curation_summary.csv", index=False)

fx_c, fy_c = cell_centres(fire_rows, fire_cols)
save_points(DIRS["fire"] / "fire_points_thinned.gpkg", fx_c, fy_c,
            {"n_detections": counts.to_numpy(), "row": fire_rows, "col": fire_cols})
freq = np.zeros((GRID["height"], GRID["width"]), dtype="float32")
freq[fire_rows, fire_cols] = counts.to_numpy()
write_raster(DIRS["fire"] / "fire_detection_frequency.tif", np.where(DOMAIN, freq, np.nan))
N_FIRE = len(fire_cells)
if N_FIRE < 50:
    warn(f"Only {N_FIRE} fire cells. Models will be unstable; widen the date range or area if possible.")


# %% ==========================================================================
# STEP 5. NON-FIRE (PSEUDO-ABSENCE) POINTS
#   GLM, RF and XGBoost need two classes. Non-fire points are random cells of
#   the modelling domain that are farther than ABSENCE_BUFFER_M from any fire
#   cell. Note: "non-fire" means "no fire detected in the study period".
# =============================================================================
step("STEP 5. Generating non-fire (pseudo-absence) points")
fire_mask = np.zeros_like(DOMAIN)
fire_mask[fire_rows, fire_cols] = True
dist_to_fire = distance_transform_edt(~fire_mask, sampling=CELL_SIZE_M)
eligible = np.flatnonzero(DOMAIN & (dist_to_fire > ABSENCE_BUFFER_M))
n_abs = int(round(ABSENCE_RATIO * N_FIRE))
if len(eligible) < n_abs:
    warn(f"Only {len(eligible):,} eligible cells for {n_abs:,} non-fire points; using all of them. "
         f"Consider a smaller ABSENCE_BUFFER_M.")
    n_abs = len(eligible)
pick = RNG.choice(eligible, size=n_abs, replace=False)
abs_rows, abs_cols = np.unravel_index(pick, DOMAIN.shape)
ax_c, ay_c = cell_centres(abs_rows, abs_cols)
save_points(DIRS["fire"] / "nonfire_points.gpkg", ax_c, ay_c, {"row": abs_rows, "col": abs_cols})
log(f"{n_abs:,} non-fire points drawn from {len(eligible):,} eligible cells "
    f"(buffer {ABSENCE_BUFFER_M} m from fire cells, ratio {ABSENCE_RATIO}:1)")


# %% ==========================================================================
# STEP 6. SAMPLE TABLE: PREDICTOR VALUES AT FIRE AND NON-FIRE POINTS
#   (replaces the "Sample" tool)
# =============================================================================
step("STEP 6. Extracting predictor values at the points")
samples = pd.DataFrame({
    "fire": np.r_[np.ones(N_FIRE, int), np.zeros(n_abs, int)],
    "row": np.r_[fire_rows, abs_rows],
    "col": np.r_[fire_cols, abs_cols],
})
samples["x"], samples["y"] = cell_centres(samples["row"].to_numpy(), samples["col"].to_numpy())
for name, arr in PRED.items():
    samples[name] = arr[samples["row"].to_numpy(), samples["col"].to_numpy()]
if samples[list(PRED)].isna().any().any():          # should never happen (domain check)
    raise RuntimeError("Missing predictor values at sample points; please report this.")
y_all = samples["fire"].to_numpy()
log(f"Sample table: {N_FIRE:,} fire + {n_abs:,} non-fire points, {len(PRED)} variables")


# %% ==========================================================================
# STEP 7. MULTICOLLINEARITY
#   A. Pearson correlation: for every pair with |r| >= threshold, the variable
#      with the higher mean |r| to all other variables is removed (repeated
#      until no pair remains).
#   B. VIF: the variable with the largest VIF >= threshold is removed (repeated).
#   Land cover is categorical, so it is not part of this test and is always kept.
# =============================================================================
step("STEP 7. Multicollinearity test")
continuous_vars = [v for v in PRED if v != "lulc"]

constant = [v for v in continuous_vars if samples[v].std() == 0]
for v in constant:
    warn(f"Variable '{v}' is constant at the sample points and is removed.")
candidates = [v for v in continuous_vars if v not in constant]

corr_all = samples[candidates].corr(method="pearson")
corr_all.round(3).to_csv(DIRS["mc"] / "correlation_matrix_all_variables.csv")

# --- A. correlation filter
selected = list(candidates)
corr_steps = []
protected_pairs = set()
while True:
    cm = samples[selected].corr().abs().to_numpy(copy=True)
    np.fill_diagonal(cm, 0)
    for a, b in protected_pairs:
        if a in selected and b in selected:
            i, j = selected.index(a), selected.index(b)
            cm[i, j] = cm[j, i] = 0
    i, j = np.unravel_index(np.argmax(cm), cm.shape)
    if cm[i, j] < CORRELATION_THRESHOLD:
        break
    a, b = selected[i], selected[j]
    mean_a = cm[i].sum() / (len(selected) - 1)
    mean_b = cm[j].sum() / (len(selected) - 1)
    choices = [v for v in (a, b) if v not in FORCE_KEEP]
    if not choices:
        protected_pairs.add((a, b))
        warn(f"{a} and {b} are correlated (|r| = {cm[i, j]:.2f}) but both are in FORCE_KEEP.")
        continue
    drop = choices[0] if len(choices) == 1 else (a if mean_a >= mean_b else b)
    corr_steps.append(dict(variable_1=a, variable_2=b, abs_r=round(cm[i, j], 3),
                           mean_abs_r_1=round(mean_a, 3), mean_abs_r_2=round(mean_b, 3), removed=drop))
    selected.remove(drop)
pd.DataFrame(corr_steps).to_csv(DIRS["mc"] / "step_A_correlation_removals.csv", index=False)
log(f"A. Correlation filter (|r| >= {CORRELATION_THRESHOLD}): removed {len(corr_steps)}, kept {len(selected)}")


# --- B. VIF filter
def vif_values(df):
    """VIF_j = 1 / (1 - R2_j), R2_j from regressing variable j on all others."""
    X = df.to_numpy(float)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    out = []
    for j in range(X.shape[1]):
        yj = X[:, j]
        A = np.column_stack([np.ones(len(X)), np.delete(X, j, axis=1)])
        beta, *_ = np.linalg.lstsq(A, yj, rcond=None)
        r2 = 1 - np.sum((yj - A @ beta) ** 2) / np.sum((yj - yj.mean()) ** 2)
        out.append(np.inf if r2 >= 1 else 1 / (1 - r2))
    return pd.Series(out, index=df.columns)


vif_steps = []
while len(selected) > 1:
    vif = vif_values(samples[selected])
    removable = vif.drop([v for v in FORCE_KEEP if v in vif.index])
    if removable.empty or removable.max() < VIF_THRESHOLD:
        break
    drop = removable.idxmax()
    vif_steps.append(dict(removed=drop, vif=round(float(removable.max()), 2)))
    selected.remove(drop)
pd.DataFrame(vif_steps).to_csv(DIRS["mc"] / "step_B_vif_removals.csv", index=False)
final_vif = vif_values(samples[selected]) if len(selected) > 1 else pd.Series([1.0], index=selected)
final_vif.round(2).rename("VIF").to_csv(DIRS["mc"] / "final_variables_vif.csv", index_label="variable")
log(f"B. VIF filter (VIF >= {VIF_THRESHOLD}): removed {len(vif_steps)}, kept {len(selected)}")

SELECTED = selected
LULC_TXT = " + lulc" if USE_LULC else ""
(DIRS["mc"] / "selected_variables.txt").write_text(
    "\n".join(SELECTED + (["lulc (categorical, always kept)"] if USE_LULC else [])), encoding="utf-8")
log("Selected variables: " + ", ".join(SELECTED) + LULC_TXT)


def plot_corr(matrix, path, title):
    fig, ax = plt.subplots(figsize=(0.45 * len(matrix) + 3, 0.45 * len(matrix) + 2.5))
    im = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(matrix)), matrix.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(matrix)), matrix.index, fontsize=8)
    if len(matrix) <= 15:
        for (r, c), v in np.ndenumerate(matrix.to_numpy()):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Pearson r")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


plot_corr(corr_all, DIRS["mc"] / "correlation_all_variables.png", "All continuous variables")
plot_corr(samples[SELECTED].corr(), DIRS["mc"] / "correlation_selected_variables.png", "Selected variables")


# %% ==========================================================================
# STEP 8. MODEL INPUT TABLE (identical encoding for points and map cells)
#   Land cover enters GLM/RF/XGB as 0/1 dummy columns (one per class with at
#   least MIN_SAMPLES_PER_LULC_CLASS sample points). Rarer classes get all
#   zeros. In the GLM the most frequent class is the reference category.
#   FR uses the land-cover code directly.
# =============================================================================
step("STEP 8. Building the model input table")
lulc_counts = samples["lulc"].astype(int).value_counts()
if USE_LULC:
    LULC_KEEP = sorted(int(c) for c in lulc_counts[lulc_counts >= MIN_SAMPLES_PER_LULC_CLASS].index)
    if not LULC_KEEP:
        raise ValueError("No land-cover class has enough sample points; lower MIN_SAMPLES_PER_LULC_CLASS.")
    LULC_REF = int(lulc_counts.idxmax())
    rare = sorted(int(c) for c in lulc_counts.index if int(c) not in LULC_KEEP)
else:
    LULC_KEEP, LULC_REF, rare = [], None, []


def dummy_name(code):
    return f"lulc_{code}_{LULC_CLASS_NAMES.get(code, 'class')}"


DUMMIES = [dummy_name(c) for c in LULC_KEEP]
GLM_COLS = SELECTED + [dummy_name(c) for c in LULC_KEEP if c != LULC_REF]
TREE_COLS = SELECTED + DUMMIES
FR_COLS = SELECTED + (["lulc"] if USE_LULC else [])
if USE_LULC:
    log(f"Land-cover dummies: {DUMMIES}")
    log(f"GLM reference land-cover class: {dummy_name(LULC_REF)}")
if rare:
    warn(f"Land-cover classes {rare} have < {MIN_SAMPLES_PER_LULC_CLASS} sample points: no own dummy "
         f"(treated like the reference class in the GLM).")


def build_features(values, lulc_codes):
    """values: DataFrame with the selected continuous variables; lulc_codes: 1-D array."""
    X = values[SELECTED].astype("float64").reset_index(drop=True)
    codes = np.asarray(lulc_codes).astype(int)
    X["lulc"] = codes
    for c in LULC_KEEP:
        X[dummy_name(c)] = (codes == c).astype("float64")
    return X


X_all = build_features(samples, samples["lulc"].to_numpy())

# Permutation-importance groups: each continuous variable alone; all land-cover columns together
IMPORTANCE_GROUPS = {v: [v] for v in SELECTED}
if USE_LULC:
    IMPORTANCE_GROUPS["lulc"] = ["lulc"] + DUMMIES

# Frequency-ratio classes: deciles of each variable over the whole modelling domain
#   (computed from the map, not from the fire points, so no information leaks
#    from the test folds)
dom_r, dom_c = np.nonzero(DOMAIN)
FR_BREAKS, FR_DOMAIN_COUNTS = {}, {}
for v in SELECTED:
    vals = PRED[v][dom_r, dom_c]
    edges = np.unique(np.quantile(vals, np.linspace(0, 1, 11)))
    FR_BREAKS[v] = edges[1:-1]
    FR_DOMAIN_COUNTS[v] = np.bincount(np.digitize(vals, FR_BREAKS[v]), minlength=len(edges) - 1)
dom_lulc = PRED["lulc"][dom_r, dom_c].astype(int)
FR_LULC_CODES, FR_LULC_DOMAIN = np.unique(dom_lulc, return_counts=True)


# %% ==========================================================================
# STEP 9. CROSS-VALIDATION FOLDS
#   Spatial: points are grouped into square blocks (BLOCK_SIZE_M); whole blocks
#   are assigned to folds, so test points are spatially separated from most
#   training points. This is the main (honest) evaluation.
#   Random : ordinary stratified k-fold, reported only for comparison (it
#   usually looks better because neighbouring points are in train and test).
# =============================================================================
step("STEP 9. Cross-validation folds")
bx = np.floor((samples["x"].to_numpy() - GRID["x0"]) / BLOCK_SIZE_M).astype(int)
by = np.floor((GRID["y1"] - samples["y"].to_numpy()) / BLOCK_SIZE_M).astype(int)
block_id = bx * 100_000 + by
blocks, block_sizes = np.unique(block_id, return_counts=True)
order = RNG.permutation(len(blocks))
order = order[np.argsort(-block_sizes[order], kind="stable")]   # biggest blocks first, ties random
fold_load = np.zeros(N_FOLDS)
block_fold = {}
for b in order:                                                  # greedy: fill the emptiest fold
    k = int(np.argmin(fold_load))
    block_fold[blocks[b]] = k
    fold_load[k] += block_sizes[b]
spatial_fold = np.array([block_fold[b] for b in block_id])

fold_table = pd.crosstab(spatial_fold, samples["fire"]).rename(columns={0: "nonfire", 1: "fire"})
fold_table.index.name = "spatial_fold"
fold_table.columns.name = None
log(f"{len(blocks)} spatial blocks of {BLOCK_SIZE_M / 1000:g} km assigned to {N_FOLDS} folds:")
log(fold_table.to_string())
if len(fold_table) < N_FOLDS or (fold_table.reindex(columns=["nonfire", "fire"], fill_value=0) == 0).any().any():
    raise ValueError("A spatial fold has no fire or no non-fire points. Reduce BLOCK_SIZE_M or N_FOLDS.")
if fold_table["fire"].min() < 0.3 * fold_table["fire"].mean():
    warn("Fire points are very unevenly spread over the spatial folds; consider a smaller BLOCK_SIZE_M.")

random_fold = np.zeros(len(samples), int)
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
for k, (_, te) in enumerate(skf.split(X_all, y_all)):
    random_fold[te] = k
samples["spatial_block"] = block_id
samples["spatial_fold"] = spatial_fold
samples["random_fold"] = random_fold
samples.to_csv(DIRS["fire"] / "sample_table_with_predictors.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 7))
gpd.GeoSeries([BOUNDARY], crs=GRID["crs"]).boundary.plot(ax=ax, color="black", linewidth=0.8)
sc = ax.scatter(samples["x"], samples["y"], c=spatial_fold, cmap="tab10", s=4,
                vmin=-0.5, vmax=9.5)
ax.legend(handles=[Patch(color=plt.cm.tab10(k), label=f"Fold {k + 1}") for k in range(N_FOLDS)],
          loc="best", fontsize=8)
ax.set_title(f"Spatial cross-validation folds ({BLOCK_SIZE_M / 1000:g} km blocks)")
ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")
fig.tight_layout()
fig.savefig(DIRS["eval"] / "spatial_cv_folds_map.png", dpi=300)
plt.close(fig)


# %% ==========================================================================
# STEP 10. MODEL DEFINITIONS
#   Every model has .fit(X, y), .predict_score(X) and .train_score(X, y).
#   predict_score is a probability (GLM, RF, XGB, ENS) or the summed FR index.
# =============================================================================
step("STEP 10. Models")


class GLMModel:
    """Logistic regression. Continuous variables are standardised (mean 0, SD 1),
    so coefficients are comparable. C=1e4 means practically no penalty."""
    name = "glm"

    def fit(self, X, y):
        self.scaler = StandardScaler().fit(X[SELECTED].to_numpy())
        self.model = LogisticRegression(C=1e4, max_iter=5000).fit(self.design(X), y)
        return self

    def design(self, X):
        Z = X[GLM_COLS].to_numpy(float).copy()
        Z[:, :len(SELECTED)] = self.scaler.transform(X[SELECTED].to_numpy())
        return Z

    def predict_score(self, X):
        return self.model.predict_proba(self.design(X))[:, 1]

    def train_score(self, X, y):
        return self.predict_score(X)


class RFModel:
    name = "rf"

    def fit(self, X, y):
        self.model = RandomForestClassifier(**RF_PARAMS, oob_score=True, n_jobs=-1,
                                            random_state=RANDOM_SEED)
        self.model.fit(X[TREE_COLS].to_numpy(float), y)
        return self

    def predict_score(self, X):
        return self.model.predict_proba(X[TREE_COLS].to_numpy(float))[:, 1]

    def train_score(self, X, y):
        """Out-of-bag predictions: honest training scores for choosing the threshold."""
        oob = self.model.oob_decision_function_[:, 1]
        return np.where(np.isfinite(oob), oob, self.predict_score(X))


class XGBModel:
    name = "xgb"

    def fit(self, X, y):
        self.model = XGBClassifier(**XGB_PARAMS, objective="binary:logistic", eval_metric="logloss",
                                   tree_method="hist", n_jobs=-1, random_state=RANDOM_SEED)
        self.model.fit(X[TREE_COLS].to_numpy(float), y)
        return self

    def predict_score(self, X):
        return self.model.predict_proba(X[TREE_COLS].to_numpy(float))[:, 1]

    def train_score(self, X, y):
        return self.predict_score(X)


class FRModel:
    """Frequency ratio: for each class of each variable
         FR = (% of training fire points in the class) / (% of domain area in the class).
       Fire susceptibility index = sum of the FR values of all variables."""
    name = "fr"

    def fit(self, X, y):
        fire_pts = X[np.asarray(y) == 1]
        n_fire = len(fire_pts)
        self.fr = {}
        for v in SELECTED:
            cls = np.digitize(fire_pts[v].to_numpy(), FR_BREAKS[v])
            pf = np.bincount(cls, minlength=len(FR_DOMAIN_COUNTS[v])) / n_fire
            pa = FR_DOMAIN_COUNTS[v] / N_DOMAIN
            self.fr[v] = np.where(pa > 0, pf / np.where(pa > 0, pa, 1), 0.0)
        self.fr_lulc = {}
        if USE_LULC:
            fire_codes = fire_pts["lulc"].to_numpy().astype(int)
            pf = np.array([(fire_codes == c).sum() for c in FR_LULC_CODES]) / n_fire
            pa = FR_LULC_DOMAIN / N_DOMAIN
            self.fr_lulc = dict(zip(FR_LULC_CODES.tolist(), (pf / pa).tolist()))
        return self

    def predict_score(self, X):
        s = np.zeros(len(X))
        for v in SELECTED:
            s += self.fr[v][np.digitize(X[v].to_numpy(), FR_BREAKS[v])]
        if USE_LULC:
            s += np.array([self.fr_lulc.get(int(c), 0.0) for c in X["lulc"].to_numpy()])
        return s

    def train_score(self, X, y):
        return self.predict_score(X)

    def table(self):
        rows = []
        for v in SELECTED:
            edges = np.r_[-np.inf, FR_BREAKS[v], np.inf]
            for k, fr_val in enumerate(self.fr[v]):
                rows.append(dict(variable=v, class_no=k + 1, lower=edges[k], upper=edges[k + 1],
                                 pct_area=100 * FR_DOMAIN_COUNTS[v][k] / N_DOMAIN, FR=fr_val))
        for c, a in (zip(FR_LULC_CODES, FR_LULC_DOMAIN) if USE_LULC else []):
            rows.append(dict(variable="lulc", class_no=int(c), lower=np.nan, upper=np.nan,
                             class_name=LULC_CLASS_NAMES.get(int(c), "?"),
                             pct_area=100 * a / N_DOMAIN, FR=self.fr_lulc[int(c)]))
        t = pd.DataFrame(rows)
        t["pct_fire"] = t["FR"] * t["pct_area"]
        return t


class EnsembleModel:
    """Equal-weight mean of the probabilities of the member models."""
    name = "ensemble"

    def __init__(self, members):
        self.members = members

    def predict_score(self, X):
        return np.mean([m.predict_score(X) for m in self.members], axis=0)

    def train_score(self, X, y):
        return np.mean([m.train_score(X, y) for m in self.members], axis=0)


MODEL_CLASSES = {"glm": GLMModel, "rf": RFModel, "xgb": XGBModel, "fr": FRModel}
MODEL_LABELS = {"glm": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost",
                "fr": "Frequency ratio", "ensemble": "Ensemble (GLM+RF+XGB)"}

# ---- Optional hyperparameter tuning (random search, spatial-block CV, AUC) ----------------------
#   The same blocks are used later for evaluation, so tuned scores are slightly
#   optimistic; report that in the methods if you use it.
if TUNE_HYPERPARAMETERS:
    log("Tuning RF and XGB hyperparameters (random search, 20 candidates each)...")
    gkf = GroupKFold(n_splits=N_FOLDS)
    rf_space = {"n_estimators": [300, 500, 800], "max_features": ["sqrt", "log2", 0.3, 0.5],
                "min_samples_leaf": [1, 2, 5, 10]}
    xgb_space = {"n_estimators": [100, 200, 300, 500, 800], "learning_rate": [0.01, 0.03, 0.05, 0.1],
                 "max_depth": [2, 3, 4, 6], "subsample": [0.6, 0.8, 1.0],
                 "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5]}
    Xt = X_all[TREE_COLS].to_numpy(float)
    rs = RandomizedSearchCV(RandomForestClassifier(n_jobs=-1, random_state=RANDOM_SEED), rf_space,
                            n_iter=20, scoring="roc_auc", cv=gkf, random_state=RANDOM_SEED)
    rs.fit(Xt, y_all, groups=block_id)
    RF_PARAMS = rs.best_params_
    rs = RandomizedSearchCV(XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                          tree_method="hist", n_jobs=-1, random_state=RANDOM_SEED),
                            xgb_space, n_iter=20, scoring="roc_auc", cv=gkf, random_state=RANDOM_SEED)
    rs.fit(Xt, y_all, groups=block_id)
    XGB_PARAMS = rs.best_params_
    log(f"Tuned RF parameters : {RF_PARAMS}")
    log(f"Tuned XGB parameters: {XGB_PARAMS}")
(DIRS["eval"] / "model_parameters.json").write_text(
    json.dumps({"RF": RF_PARAMS, "XGB": XGB_PARAMS, "GLM": "LogisticRegression(C=1e4)",
                "tuned": TUNE_HYPERPARAMETERS}, indent=2, default=str), encoding="utf-8")


# %% ==========================================================================
# STEP 11. MODEL EVALUATION BY CROSS-VALIDATION
#   For each fold: fit on training points, predict the test points.
#   Threshold for the 0/1 metrics = the value that maximises TSS on the
#   TRAINING points (so the test points are never used to choose it).
#   Metrics: AUC, accuracy, sensitivity, specificity, precision, F1, TSS, Kappa.
#   Permutation importance (drop in test AUC when a variable is shuffled) is
#   computed on the spatial test folds.
# =============================================================================
step("STEP 11. Cross-validation")


def best_threshold(y, s):
    candidates = np.unique(np.quantile(s, np.linspace(0, 1, 201)))
    pos, neg = y == 1, y == 0
    tss = [(s[pos] >= t).mean() + (s[neg] < t).mean() - 1 for t in candidates]
    return float(candidates[int(np.argmax(tss))])


def evaluate(y, s, threshold):
    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    return dict(AUC=roc_auc_score(y, s), accuracy=(tp + tn) / len(y), sensitivity=sens,
                specificity=spec, precision=prec,
                F1=2 * prec * sens / (prec + sens) if prec and sens else 0.0,
                TSS=sens + spec - 1, kappa=cohen_kappa_score(y, pred), threshold=threshold,
                TP=tp, TN=tn, FP=fp, FN=fn)


def permutation_importance_auc(model, X, y):
    base = roc_auc_score(y, model.predict_score(X))
    result = {}
    for group, cols in IMPORTANCE_GROUPS.items():
        drops = []
        for _ in range(PERMUTATION_REPEATS):
            Xp = X.copy()
            Xp[cols] = X[cols].to_numpy()[RNG.permutation(len(X))]   # shuffle the whole group together
            drops.append(base - roc_auc_score(y, model.predict_score(Xp)))
        result[group] = float(np.mean(drops))
    return result


ALL_MODELS = ["glm", "rf", "xgb", "fr", "ensemble"]
cv_records, perm_records = [], []
oof = {}
for scheme, folds in [("spatial", spatial_fold), ("random", random_fold)]:
    oof[scheme] = pd.DataFrame({"fire": y_all, "fold": folds})
    for m in ALL_MODELS:
        oof[scheme][m] = np.nan
    for k in range(N_FOLDS):
        tr, te = folds != k, folds == k
        X_tr, X_te = X_all[tr].reset_index(drop=True), X_all[te].reset_index(drop=True)
        y_tr, y_te = y_all[tr], y_all[te]
        fitted = {m: MODEL_CLASSES[m]().fit(X_tr, y_tr) for m in MODEL_CLASSES}
        fitted["ensemble"] = EnsembleModel([fitted["glm"], fitted["rf"], fitted["xgb"]])
        for m, model in fitted.items():
            thr = best_threshold(y_tr, model.train_score(X_tr, y_tr))
            s_te = model.predict_score(X_te)
            oof[scheme].loc[te, m] = s_te
            rec = evaluate(y_te, s_te, thr)
            rec.update(scheme=scheme, fold=k + 1, model=m, n_train=int(tr.sum()), n_test=int(te.sum()))
            cv_records.append(rec)
            if scheme == "spatial" and m != "ensemble":
                for g, d in permutation_importance_auc(model, X_te, y_te).items():
                    perm_records.append(dict(model=m, fold=k + 1, variable=g, auc_drop=d))
        log(f"  {scheme:<7} fold {k + 1}/{N_FOLDS}: " +
            ", ".join(f"{r['model']} AUC={r['AUC']:.3f}" for r in cv_records[-len(fitted):]))

cv = pd.DataFrame(cv_records)
metric_cols = ["AUC", "accuracy", "sensitivity", "specificity", "precision", "F1", "TSS", "kappa"]
cv[["scheme", "fold", "model", "n_train", "n_test"] + metric_cols + ["threshold", "TP", "TN", "FP", "FN"]] \
    .to_csv(DIRS["eval"] / "cv_metrics_by_fold.csv", index=False)
cv_summary = cv.groupby(["scheme", "model"])[metric_cols].agg(["mean", "std"]).round(3)
cv_summary.columns = [f"{a}_{b}" for a, b in cv_summary.columns]
cv_summary = cv_summary.reset_index()
cv_summary["model_name"] = cv_summary["model"].map(MODEL_LABELS)
cv_summary.to_csv(DIRS["eval"] / "cv_metrics_summary.csv", index=False)
for scheme in ("spatial", "random"):
    oof[scheme].to_csv(DIRS["eval"] / f"out_of_fold_predictions_{scheme}.csv", index=False)

spatial_auc = cv_summary[cv_summary["scheme"] == "spatial"].set_index("model")["AUC_mean"]
log("Spatial-CV mean AUC: " + ", ".join(f"{m}={spatial_auc[m]:.3f}" for m in ALL_MODELS))
log("Random-CV  mean AUC: " + ", ".join(
    f"{m}={a:.3f}" for m, a in cv_summary[cv_summary['scheme'] == 'random'].set_index('model')['AUC_mean'].items()))

# ROC curves from the pooled out-of-fold predictions (spatial CV)
fig, ax = plt.subplots(figsize=(6, 6))
for m in ALL_MODELS:
    fpr, tpr, _ = roc_curve(y_all, oof["spatial"][m])
    ax.plot(fpr, tpr, label=f"{MODEL_LABELS[m]} (AUC = {roc_auc_score(y_all, oof['spatial'][m]):.3f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("True positive rate (sensitivity)")
ax.set_title("ROC curves, spatial cross-validation (pooled test folds)")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(DIRS["eval"] / "roc_curves_spatial_cv.png", dpi=300)
plt.close(fig)


# %% ==========================================================================
# STEP 12. FINAL MODELS (fitted on ALL points) AND MODEL CHOICE
# =============================================================================
step("STEP 12. Final models")
FINAL = {m: MODEL_CLASSES[m]().fit(X_all, y_all) for m in MODEL_CLASSES}
members = [m for m in ("glm", "rf", "xgb") if spatial_auc[m] >= ENSEMBLE_MIN_AUC]
if not members:
    warn(f"No model reached spatial-CV AUC >= {ENSEMBLE_MIN_AUC}; ensemble uses GLM, RF and XGB anyway.")
    members = ["glm", "rf", "xgb"]
FINAL["ensemble"] = EnsembleModel([FINAL[m] for m in members])
log(f"Ensemble members: {members}")
if members != ["glm", "rf", "xgb"]:
    warn("The final ensemble has fewer members than the ensemble evaluated in cross-validation "
         "(which always used GLM+RF+XGB); its CV metrics are therefore approximate.")

if FINAL_MODEL == "best":
    final_name = spatial_auc.idxmax()
    log(f"Final model = highest spatial-CV AUC: {MODEL_LABELS[final_name]} (AUC {spatial_auc.max():.3f})")
elif FINAL_MODEL in FINAL:
    final_name = FINAL_MODEL
    log(f"Final model chosen in settings: {MODEL_LABELS[final_name]}")
else:
    raise ValueError(f"FINAL_MODEL must be 'best' or one of {list(FINAL)}")
if FINAL["rf"].model.oob_score_:
    log(f"Random forest out-of-bag accuracy (all points): {FINAL['rf'].model.oob_score_:.3f}")


# %% ==========================================================================
# STEP 13. VARIABLE IMPORTANCE, COEFFICIENTS, FR TABLE, RESPONSE CURVES
# =============================================================================
step("STEP 13. Variable importance and response curves")
perm = pd.DataFrame(perm_records)
imp = perm.groupby(["model", "variable"])["auc_drop"].agg(["mean", "std"]).reset_index()
imp = imp.sort_values(["model", "mean"], ascending=[True, False])
imp.to_csv(DIRS["imp"] / "permutation_importance_spatial_cv.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for ax, m in zip(axes.ravel(), ["glm", "rf", "xgb", "fr"]):
    d = imp[imp["model"] == m].sort_values("mean")
    ax.barh(d["variable"], d["mean"], xerr=d["std"], color="#d95f02", alpha=0.85)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_title(MODEL_LABELS[m])
    ax.set_xlabel("Drop in test AUC when shuffled")
fig.suptitle("Permutation importance (spatial cross-validation test folds)")
fig.tight_layout()
fig.savefig(DIRS["imp"] / "permutation_importance.png", dpi=300)
plt.close(fig)

# GLM coefficients with standard errors and p-values (statsmodels)
glm_final = FINAL["glm"]
coef = pd.DataFrame({"variable": ["intercept"] + GLM_COLS,
                     "coefficient": np.r_[glm_final.model.intercept_, glm_final.model.coef_[0]]})
try:
    import statsmodels.api as sm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.Logit(y_all, sm.add_constant(glm_final.design(X_all), has_constant="add")).fit(
            disp=0, maxiter=500)
    coef = pd.DataFrame({"variable": ["intercept"] + GLM_COLS, "coefficient": res.params,
                         "std_error": res.bse, "z": res.tvalues, "p_value": res.pvalues})
except Exception as err:                       # statsmodels missing or perfect separation
    warn(f"GLM p-values not computed ({err}); coefficients from scikit-learn are reported.")
coef["odds_ratio"] = np.exp(coef["coefficient"])
coef["note"] = ["" if v == "intercept" else ("per 1 SD increase" if v in SELECTED
                else f"vs {dummy_name(LULC_REF)}") for v in coef["variable"]]
coef.round(4).to_csv(DIRS["imp"] / "glm_coefficients.csv", index=False)

# Frequency-ratio table (FR > 1 = class more fire-prone than average)
FINAL["fr"].table().round(4).to_csv(DIRS["imp"] / "frequency_ratio_table.csv", index=False)

# Response curves (partial dependence) of the final model for its 6 most important variables
if final_name == "ensemble":
    order_imp = imp[imp["model"].isin(members)].groupby("variable")["mean"].mean()
else:
    order_imp = imp[imp["model"] == final_name].set_index("variable")["mean"]
top_vars = order_imp.sort_values(ascending=False).index[:6].tolist()
final_model = FINAL[final_name]
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, v in zip(axes.ravel(), top_vars):
    if v == "lulc":
        codes = sorted(set(LULC_KEEP) | set(rare))
        means = []
        for c in codes:
            Xp = X_all.copy()
            Xp["lulc"] = c
            for kc in LULC_KEEP:
                Xp[dummy_name(kc)] = float(c == kc)
            means.append(final_model.predict_score(Xp).mean())
        ax.bar([LULC_CLASS_NAMES.get(c, str(c)) for c in codes], means, color="#7570b3")
        ax.tick_params(axis="x", rotation=45)
    else:
        grid_vals = np.quantile(X_all[v], np.linspace(0.02, 0.98, 25))
        means = []
        for gv in grid_vals:
            Xp = X_all.copy()
            Xp[v] = gv
            means.append(final_model.predict_score(Xp).mean())
        ax.plot(grid_vals, means, color="#1b9e77", linewidth=2)
        ax.plot(X_all.loc[y_all == 1, v], np.full((y_all == 1).sum(), min(means)), "|",
                color="red", alpha=0.3, markersize=8)   # rug = fire points
    ax.set_title(v)
    ax.set_ylabel("Mean predicted susceptibility")
for ax in axes.ravel()[len(top_vars):]:
    ax.set_visible(False)
fig.suptitle(f"Response curves (partial dependence): {MODEL_LABELS[final_name]}")
fig.tight_layout()
fig.savefig(DIRS["imp"] / "response_curves_final_model.png", dpi=300)
plt.close(fig)
log(f"Most important variables ({MODEL_LABELS[final_name]}): {', '.join(top_vars)}")


# %% ==========================================================================
# STEP 14. SUSCEPTIBILITY MAPS FOR EVERY MODEL
# =============================================================================
step("STEP 14. Predicting the maps")
n_dom = len(dom_r)
map_scores = {m: np.empty(n_dom, dtype="float32") for m in FINAL}
CHUNK = 250_000
for s in range(0, n_dom, CHUNK):
    r, c = dom_r[s:s + CHUNK], dom_c[s:s + CHUNK]
    values = pd.DataFrame({v: PRED[v][r, c] for v in SELECTED})
    X_cells = build_features(values, PRED["lulc"][r, c])
    for m, model in FINAL.items():
        map_scores[m][s:s + CHUNK] = model.predict_score(X_cells)
    log(f"  predicted {min(s + CHUNK, n_dom):,} / {n_dom:,} cells")

file_names = {"glm": "probability_glm.tif", "rf": "probability_rf.tif", "xgb": "probability_xgb.tif",
              "fr": "fr_index.tif", "ensemble": "probability_ensemble.tif"}
for m, fname in file_names.items():
    out = np.full(DOMAIN.shape, np.nan, dtype="float32")
    out[dom_r, dom_c] = map_scores[m]
    write_raster(DIRS["maps"] / fname, out)
log("Continuous maps saved (probability 0-1; FR = summed frequency-ratio index)")

extent = [GRID["x0"], GRID["x0"] + GRID["width"] * CELL_SIZE_M,
          GRID["y1"] - GRID["height"] * CELL_SIZE_M, GRID["y1"]]
boundary_line = gpd.GeoSeries([BOUNDARY], crs=GRID["crs"]).boundary
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, m in zip(axes.ravel(), ALL_MODELS):
    out = np.full(DOMAIN.shape, np.nan, dtype="float32")
    out[dom_r, dom_c] = map_scores[m]
    im = ax.imshow(out, extent=extent, cmap="YlOrRd")
    boundary_line.plot(ax=ax, color="black", linewidth=0.5)
    ax.set_title(f"{MODEL_LABELS[m]}\nspatial-CV AUC = {spatial_auc[m]:.3f}", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.7)
axes.ravel()[-1].set_visible(False)
fig.tight_layout()
fig.savefig(DIRS["maps"] / "all_models_comparison.png", dpi=300)
plt.close(fig)


# %% ==========================================================================
# STEP 15. FINAL 5-CLASS FIRE SUSCEPTIBILITY MAP AND CLASS STATISTICS
# =============================================================================
step("STEP 15. Final classified map")


def jenks_breaks(values, n_classes):
    """Exact Jenks natural breaks (Fisher's optimal grouping): split the sorted values into
    n_classes groups with the smallest total within-group sum of squared deviations.
    Returns [min, upper bound of class 1, ..., upper bound of class n-1, max], like jenkspy."""
    x = np.sort(np.asarray(values, dtype="float64"))
    n = len(x)
    if n_classes < 2 or n < n_classes:
        raise ValueError("Need at least as many values as classes, and 2 or more classes.")
    s1 = np.concatenate([[0.0], np.cumsum(x)])
    s2 = np.concatenate([[0.0], np.cumsum(x * x)])

    def ssd(i, j):                       # sum of squared deviations of x[i..j] (inclusive); i may be an array
        cnt = j - i + 1
        return (s2[j + 1] - s2[i]) - (s1[j + 1] - s1[i]) ** 2 / cnt

    cost = ssd(np.zeros(n, dtype=int), np.arange(n))         # 1 class covering x[0..j]
    start = np.zeros((n_classes, n), dtype=int)               # first index of the last class
    for k in range(1, n_classes):
        new = np.full(n, np.inf)
        for j in range(k, n):
            i = np.arange(k, j + 1)                           # last class = x[i..j]
            c = cost[i - 1] + ssd(i, j)
            best = int(np.argmin(c))
            new[j], start[k, j] = c[best], i[best]
        cost = new
    breaks, j = [x[-1]], n - 1
    for k in range(n_classes - 1, 0, -1):
        i = start[k, j]
        breaks.append(x[i - 1])
        j = i - 1
    breaks.append(x[0])
    return breaks[::-1]


vals = map_scores[final_name].astype("float64")
if CLASS_METHOD == "natural_breaks":
    sample_vals = RNG.choice(vals, size=min(5000, len(vals)), replace=False)   # Jenks on a sample (speed)
    breaks = jenks_breaks(sample_vals, N_CLASSES)        # built in (no extra package needed); gives the
    inner = np.array(breaks[1:-1])                       # same breaks as the jenkspy package
elif CLASS_METHOD == "quantile":
    inner = np.quantile(vals, np.linspace(0, 1, N_CLASSES + 1)[1:-1])
elif CLASS_METHOD == "equal_interval":
    inner = np.linspace(vals.min(), vals.max(), N_CLASSES + 1)[1:-1]
else:
    raise ValueError("CLASS_METHOD must be 'natural_breaks', 'quantile' or 'equal_interval'")
inner = np.unique(inner)
if len(inner) != N_CLASSES - 1:
    warn(f"Only {len(inner) + 1} distinct classes could be formed (many identical values).")
cls = (np.digitize(vals, inner, right=True) + 1).astype("uint8")   # 1 = very low ... 5 = very high
                                                     # (a value equal to a break stays in the lower class)

class_map = np.zeros(DOMAIN.shape, dtype="uint8")           # 0 = outside modelling domain
class_map[dom_r, dom_c] = cls
colormap = {0: (255, 255, 255, 0)}
for k, hexcol in enumerate(CLASS_COLORS, start=1):
    colormap[k] = tuple(int(hexcol[i:i + 2], 16) for i in (1, 3, 5)) + (255,)
write_raster(DIRS["maps"] / "FINAL_fire_susceptibility_5class.tif", class_map, dtype="uint8",
             nodata=0, colormap=colormap)

# Class statistics: area, fire points and detections per class
edges = np.r_[vals.min(), inner, vals.max()]
fire_cls = class_map[fire_rows, fire_cols]
det_per_cell = counts.to_numpy()
rows = []
for k in range(1, len(inner) + 2):
    n_cells = int((cls == k).sum())
    n_firecells = int((fire_cls == k).sum())
    n_det = int(det_per_cell[fire_cls == k].sum())
    rows.append(dict(class_value=k, class_name=CLASS_LABELS[k - 1] if k <= len(CLASS_LABELS) else str(k),
                     score_from=edges[k - 1], score_to=edges[k], cells=n_cells,
                     area_km2=n_cells * CELL_AREA_KM2, pct_area=100 * n_cells / n_dom,
                     fire_cells=n_firecells, pct_fire_cells=100 * n_firecells / N_FIRE,
                     fire_detections=n_det, pct_detections=100 * n_det / det_per_cell.sum(),
                     detections_per_100km2=100 * n_det / (n_cells * CELL_AREA_KM2) if n_cells else np.nan))
class_table = pd.DataFrame(rows)
class_table["frequency_ratio"] = class_table["pct_fire_cells"] / class_table["pct_area"]
class_table.round(4).to_csv(DIRS["maps"] / "FINAL_class_statistics.csv", index=False)
log(f"Class method: {CLASS_METHOD}; class limits: {np.round(edges, 4).tolist()}")
log("\n" + class_table[["class_name", "area_km2", "pct_area", "pct_fire_cells", "frequency_ratio"]]
    .round(2).to_string(index=False))
hv = class_table["pct_fire_cells"].iloc[-2:].sum()
log(f"High + very high classes cover {class_table['pct_area'].iloc[-2:].sum():.1f}% of the area "
    f"and contain {hv:.1f}% of the fire points (in-sample check; see CV metrics for validation).")
if not class_table["frequency_ratio"].is_monotonic_increasing:
    warn("Frequency ratio does not increase steadily from 'Very low' to 'Very high'; check the class map.")

# Final map figure
fig, ax = plt.subplots(figsize=(11, 8))
show = np.where(class_map > 0, class_map, np.nan)
ax.imshow(show, extent=extent, cmap=ListedColormap(CLASS_COLORS[:len(inner) + 1]),
          vmin=0.5, vmax=len(inner) + 1.5, interpolation="nearest")
boundary_line.plot(ax=ax, color="black", linewidth=0.8)
handles = [Patch(color=CLASS_COLORS[k], label=f"{CLASS_LABELS[k]} ({class_table['pct_area'].iloc[k]:.1f}%)")
           for k in range(len(inner) + 1)]
handles.append(Patch(facecolor="white", edgecolor="grey",
                     label="Not modelled (non-forest, water, snow, no data)" if MODEL_DOMAIN_CLASSES
                     else "Not modelled (water, snow, no data)"))
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8,
          title="Fire susceptibility", frameon=False)
ax.set_title(f"Fire susceptibility ({MODEL_LABELS[final_name]})")
ax.set_xlabel(f"Easting (m), EPSG:{epsg}")
ax.set_ylabel("Northing (m)")
ax.ticklabel_format(style="plain")
fig.tight_layout()
fig.savefig(DIRS["maps"] / "FINAL_fire_susceptibility_map.png", dpi=300, bbox_inches="tight")
plt.close(fig)


# %% ==========================================================================
# STEP 15b. FUTURE CLIMATE PROJECTIONS
#   The final model is applied to each future climate file. Only the selected
#   bioclimatic variables change; every other predictor keeps its present value.
#   Future maps use the SAME class limits as the present map, so class areas
#   can be compared directly. Cells where a future climate value lies outside
#   the range seen at the training points are flagged (extrapolation): tree
#   models hold their prediction constant there, the GLM extends its trend.
# =============================================================================
FUTURE_ROWS = []
FUTURE_SCORES = {}                                       # (ssp, period) -> {gcm: scores}
bio_selected = [v for v in SELECTED if re.fullmatch(r"bio\d{1,2}", v)]
if FUTURE_CLIMATE_FILES:
    step("STEP 15b. Future climate projections")
    if not bio_selected:
        warn("No bioclimatic variable was selected, so future climate cannot change the predictions.")
    train_min = samples[bio_selected].min()
    train_max = samples[bio_selected].max()
    present_vals = map_scores[final_name].astype("float64")
    pat = re.compile(r"bioc_(?P<gcm>.+?)_(?P<ssp>ssp\d{3})_(?P<period>\d{4}-\d{4})", re.IGNORECASE)
    outside_now = np.zeros(n_dom, dtype=bool)
    for v in bio_selected:
        pv = PRED[v][dom_r, dom_c]
        outside_now |= (pv < train_min[v]) | (pv > train_max[v])
    FUTURE_ROWS.append(dict(label="present", gcm="", ssp="present", period="1970-2000",
                            mean_value=present_vals.mean(), mean_change=0.0,
                            pct_cells_extrapolated=100 * outside_now.mean(),
                            **{f"pct_{lab.lower().replace(' ', '_')}": 100 * np.mean(cls == k + 1)
                               for k, lab in enumerate(CLASS_LABELS[:len(inner) + 1])}))
    for fpath in FUTURE_CLIMATE_FILES:
        fpath = Path(fpath)
        m = pat.search(fpath.stem)
        gcm, ssp, period = (m["gcm"], m["ssp"].lower(), m["period"]) if m else (fpath.stem, "", "")
        label = f"{gcm}_{ssp}_{period}" if m else fpath.stem
        with rasterio.open(fpath) as src:
            n_bands = src.count
            desc = list(src.descriptions)
        if n_bands != 19:
            raise ValueError(f"{fpath.name} has {n_bands} bands; a WorldClim 'bioc' file has 19 (bio1 ... bio19).")
        band_of = {}                                             # bio number -> band, from band names if present
        for b, d in enumerate(desc, start=1):
            mm = re.search(r"bio_?0*(\d{1,2})$", str(d or ""), re.IGNORECASE)
            if mm:
                band_of[int(mm.group(1))] = b
        if len(band_of) != 19:
            band_of = {k: k for k in range(1, 20)}               # no usable names: band k = bio k
        fut = {}
        for v in bio_selected:
            arr = warp_to_grid(fpath, choose_resampling(fpath, "continuous"), band=band_of[int(v[3:])])
            fut[v] = arr[dom_r, dom_c].astype("float64")
            if np.isnan(fut[v]).any():
                raise ValueError(f"{fpath.name}: {v} has no data in {np.isnan(fut[v]).sum()} domain cells.")
            pres = PRED[v][dom_r, dom_c].astype("float64")
            if abs(pres.mean()) > 1 and not (0.2 < fut[v].mean() / pres.mean() < 5):
                warn(f"{fpath.name}: {v} mean {fut[v].mean():.1f} vs present {pres.mean():.1f}; "
                     "check that both use the same units (WorldClim 1.4 used x10 temperatures).")
        outside = np.zeros(n_dom, dtype="int16")
        for v in bio_selected:
            outside += ((fut[v] < train_min[v]) | (fut[v] > train_max[v])).astype("int16")
        scores = np.empty(n_dom, dtype="float64")
        for s0 in range(0, n_dom, CHUNK):
            r, c = dom_r[s0:s0 + CHUNK], dom_c[s0:s0 + CHUNK]
            values = pd.DataFrame({v: (fut[v][s0:s0 + CHUNK] if v in fut else PRED[v][r, c]) for v in SELECTED})
            scores[s0:s0 + CHUNK] = final_model.predict_score(build_features(values, PRED["lulc"][r, c]))
        FUTURE_SCORES.setdefault((ssp, period), {})[gcm] = scores
        fcls = (np.digitize(scores, inner, right=True) + 1).astype("uint8")
        for name, arr, dt, nd, cm in (
                (f"probability_{label}.tif", scores, "float32", -9999, None),
                (f"change_{label}.tif", scores - present_vals, "float32", -9999, None),
                (f"class_{label}.tif", fcls, "uint8", 0, colormap),
                (f"extrapolated_variables_{label}.tif", outside, "int16", -1, None)):
            out = np.full(DOMAIN.shape, nd, dtype=dt)
            out[dom_r, dom_c] = arr
            write_raster(DIRS["future"] / name, out, dtype=dt, nodata=nd, colormap=cm)
        row = dict(label=label, gcm=gcm, ssp=ssp, period=period, mean_value=scores.mean(),
                   mean_change=(scores - present_vals).mean(),
                   pct_cells_extrapolated=100 * np.mean(outside > 0),
                   **{f"pct_{lab.lower().replace(' ', '_')}": 100 * np.mean(fcls == k + 1)
                      for k, lab in enumerate(CLASS_LABELS[:len(inner) + 1])})
        FUTURE_ROWS.append(row)
        top2 = sum(100 * np.mean(fcls == k) for k in (len(inner), len(inner) + 1))
        log(f"  {label}: mean {scores.mean():.3f} (change {row['mean_change']:+.3f}), "
            f"two highest classes {top2:.1f}% of the domain, "
            f"{row['pct_cells_extrapolated']:.1f}% of cells outside the training range")
    # ---- mean of the climate models (and their agreement) for each scenario and period ----
    for (ssp, period), by_gcm in FUTURE_SCORES.items():
        if len(by_gcm) < 2 or not ssp:
            continue
        stack = np.vstack(list(by_gcm.values()))
        mean_scores = stack.mean(axis=0)
        n_up = ((stack - present_vals) > 0).sum(axis=0).astype("int16")   # models projecting an increase
        fcls = (np.digitize(mean_scores, inner, right=True) + 1).astype("uint8")
        label = f"GCM-mean_{ssp}_{period}"
        for name, arr, dt, nd, cm in (
                (f"probability_{label}.tif", mean_scores, "float32", -9999, None),
                (f"change_{label}.tif", mean_scores - present_vals, "float32", -9999, None),
                (f"class_{label}.tif", fcls, "uint8", 0, colormap),
                (f"models_projecting_increase_{ssp}_{period}.tif", n_up, "int16", -1, None)):
            out = np.full(DOMAIN.shape, nd, dtype=dt)
            out[dom_r, dom_c] = arr
            write_raster(DIRS["future"] / name, out, dtype=dt, nodata=nd, colormap=cm)
        FUTURE_ROWS.append(dict(label=label, gcm=f"mean of {len(by_gcm)} GCMs", ssp=ssp, period=period,
                                mean_value=mean_scores.mean(), mean_change=(mean_scores - present_vals).mean(),
                                pct_cells_extrapolated=np.nan,
                                pct_models_agree_on_direction=100 * np.mean((n_up == 0) | (n_up == len(by_gcm))),
                                **{f"pct_{lab.lower().replace(' ', '_')}": 100 * np.mean(fcls == k + 1)
                                   for k, lab in enumerate(CLASS_LABELS[:len(inner) + 1])}))
        log(f"  {label}: mean {mean_scores.mean():.3f} (change {(mean_scores - present_vals).mean():+.3f}); "
            f"the {len(by_gcm)} climate models agree on the direction of change in "
            f"{FUTURE_ROWS[-1]['pct_models_agree_on_direction']:.1f}% of cells")
    fut_table = pd.DataFrame(FUTURE_ROWS)
    fut_table.round(4).to_csv(DIRS["future"] / "future_projection_summary.csv", index=False)
    log(f"Future projections written to {DIRS['future']} (final model: {MODEL_LABELS[final_name]}; "
        f"climate variables changed: {', '.join(bio_selected)})")
    n_gcm = len({g for v in FUTURE_SCORES.values() for g in v})
    if n_gcm == 1:
        warn("Projections use a single climate model; results depend on that model. "
             "Add files from several GCMs to report an ensemble and model agreement.")
    elif n_gcm < 5:
        log(f"Note: {n_gcm} climate models were used; the GCM mean and agreement maps describe only these "
            "models, not the full CMIP6 spread.")


# %% ==========================================================================
# STEP 16. RUN SUMMARY
# =============================================================================
step("STEP 16. Summary")
import sklearn, xgboost, scipy
settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in globals().items()
            if k.isupper() and isinstance(v, (int, float, str, list, dict, type(None), Path))
            and k not in ("PRED", "GRID", "DIRS", "FR_BREAKS", "FR_DOMAIN_COUNTS", "IMPORTANCE_GROUPS",
                          "FINAL", "MODEL_CLASSES", "FUTURE_ROWS", "FUTURE_SCORES")}
settings["projected_crs"] = f"EPSG:{epsg}"
settings["selected_variables"] = SELECTED
settings["final_model"] = final_name
settings["package_versions"] = {"python": sys.version.split()[0], "numpy": np.__version__,
                                "pandas": pd.__version__, "geopandas": gpd.__version__,
                                "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__,
                                "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                                "scipy": scipy.__version__}
(OUTPUT_DIR / "run_settings.json").write_text(json.dumps(settings, indent=2, default=str), encoding="utf-8")

log(f"Fire points (thinned): {N_FIRE:,} | non-fire points: {n_abs:,}")
log(f"Variables used: {', '.join(SELECTED)}{LULC_TXT}")
log("Spatial-CV performance (mean of folds):")
log("\n" + cv_summary[cv_summary["scheme"] == "spatial"]
    .set_index("model_name")[["AUC_mean", "AUC_std", "TSS_mean", "kappa_mean", "accuracy_mean"]]
    .round(3).to_string())
log(f"Final map: {MODEL_LABELS[final_name]} -> {DIRS['maps'] / 'FINAL_fire_susceptibility_5class.tif'}")
if WARNING_LIST:
    log("")
    log(f"{len(WARNING_LIST)} WARNING(S) TO REVIEW:")
    for w in WARNING_LIST:
        log("  - " + w)
else:
    log("No warnings.")
log(f"Finished in {(time.time() - T_START) / 60:.1f} minutes.")

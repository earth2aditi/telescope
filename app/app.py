"""
UR Medicine - CMS Overall Star Rating forecast dashboard
=======================================================
Reruns the capstone pipeline end to end:

  1. Rebuild CMS's star calculation from the combined measure table
     (z-scores -> group scores -> weighted summary score -> k-means stars).
  2. Link each data year to the published star in force and at the next refresh.
  3. Overall tab: multinomial logistic regression (or gradient boosting) for the
     star at the next refresh, validated with a walk-forward (time-split) backtest,
     plus what-if sliders.
  4. One tab per group (Mortality, Safety, Readmission, Patient experience,
     Timely & effective care): next-year group score and measure-level forecasts,
     validated against a persistence ("no change") baseline. A hospital filter at
     the top of each group tab controls the whole page.

Page layout: Hospital snapshot | Overall star forecast | 5 group tabs | Methods & data checks.
The sidebar holds only the model choice; backtest gap, minimum measures and data paths are
under Settings. Long explanations sit in "How to read this" expanders below each chart.

Folder layout this file expects (paths are resolved from this file, so it works
no matter which folder you launch it from):

    telescope/
    ├── data/raw/hospitals_annual_YYYY.zip                 CMS zips (only needed if the caches are missing)
    ├── data/processed/all_groups_long_with_hwm.parquet    combined measure table (notebooks/overall_star.ipynb)
    ├── data/processed/published_stars.parquet             published stars (written on first run if missing)
    ├── data/interim/hybrid_hwm.parquet                    scratch cache (only if Hybrid_HWM is missing)
    └── app/app.py                                         this file

Run (from the repo root):

    pip install -r app/requirements.txt
    streamlit run app/app.py

If the measure table has no Hybrid_HWM rows, the app adds them from the zips itself, the same
way notebooks/overall_star.ipynb does, so St. James stays eligible in 2026.
All paths can also be changed in the sidebar under Settings → Data locations.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # silences the KMeans/MKL warning on Windows

import io
import re
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message="Skipping features without any observed values")

# ----------------------------------------------------------------------------------
# Settings shared with the notebooks
# ----------------------------------------------------------------------------------
# ---- folder layout: telescope/app/app.py ----
APP_DIR = Path(__file__).resolve().parent          # telescope/app
PROJECT = APP_DIR.parent                           # telescope (repo root)
DATA_DIR = PROJECT / "data" / "raw"                # CMS annual zips (not in git)
PROCESSED = PROJECT / "data" / "processed"         # measure table, published stars (in git)
CACHE_DIR = PROJECT / "data" / "interim"           # app's scratch cache (not in git)
REFRESH_DIR = PROJECT / "data" / "refresh_data"     # quarterly CMS refresh files (in git)
MEASURE_FILES = ["all_groups_long_with_hwm.parquet", "all_groups_long.parquet"]


def find_measure_table():
    """Prefer the Hybrid_HWM table in data/processed.
    (If only the plain table is found, the app adds Hybrid_HWM itself; see add_hybrid_hwm.)"""
    for f in MEASURE_FILES:
        if (PROCESSED / f).exists():
            return PROCESSED / f
    return PROCESSED / MEASURE_FILES[0]


def find_pub_cache():
    """Published stars live in data/processed (committed, so the app works without the zips)."""
    return PROCESSED / "published_stars.parquet"


UR = {"330285": "Strong", "330164": "Highland", "330074": "F.F. Thompson",
      "330238": "Noyes", "330096": "Jones", "330151": "St. James"}

TE = "Timely & effective care"
PE = "Patient experience"
GROUPS = ["Mortality", "Safety", "Readmission", PE, TE]
WEIGHTS = {"Mortality": 0.22, "Safety": 0.22, "Readmission": 0.22, PE: 0.22, TE: 0.12}
GSHORT = {"Mortality": "mort", "Safety": "safe", "Readmission": "readm", PE: "pe", TE: "te"}
GROUP_F = [f"g_{s}" for s in GSHORT.values()]
DELTA_F = [f"d_{s}" for s in GSHORT.values()]

TE_STAR = ["ED_2B", "IMM_3", "OP_2", "OP_3B", "OP_8", "OP_10", "OP_13", "OP_18B",
           "OP_22", "OP_23", "OP_29", "OP_33", "PC_01", "SEP_1"]
# Direction of each measure. Every Patient experience (HCAHPS) measure is higher-is-better, plus the
# measures listed here. Everything else (death, readmission and infection rates, ED times, overuse
# of imaging, early elective delivery) is lower-is-better.
HIGHER_BETTER = {"IMM_3", "OP_2", "OP_23", "OP_29", "OP_33", "SEP_1"}  # plus all of PE


def better_change(change, higher_better):
    """Re-sign a change so + always means better: mortality down = +, satisfaction up = +."""
    change = np.asarray(change, float)
    return np.where(np.asarray(higher_better, bool), change, -change)


def forecast_outlook(current, forecast, higher_better, noise=0.0):
    """'improving' / 'worsening' only when the better-direction change beats the backtest error."""
    if pd.isna(current) or pd.isna(forecast):
        return None
    gain = float(better_change(forecast - current, higher_better))
    if gain > noise:
        return "improving"
    if gain < -noise:
        return "worsening"
    return "holding steady"


OUTLOOK_STYLE = {"improving": "#2166ac", "worsening": "#d6604d", "holding steady": "#888"}

# data release used for each year, and the releases where CMS refreshed the stars
REL = {2019: "2019-10-31", 2020: "2020-10-16", 2021: "2021-10-27", 2022: "2022-10-06",
       2023: "2023-11-06", 2024: "2024-10-30", 2025: "2025-11-26", 2026: "2026-08-13"}
REFRESH = pd.to_datetime(["2020-01-04", "2021-04-28", "2022-07-06", "2023-07-06",
                          "2024-07-31", "2025-08-14", "2026-05-13"])
LAST_YEAR = max(REL)
FC_YEAR = LAST_YEAR + 1
# Quarterly refresh files can stand in for LAST_YEAR's data until CMS next updates the stars. CMS has done that as
# early as late April, so later files are ignored. After the update, add the new year to REL and REFRESH instead.
REFRESH_CUTOFF = pd.Timestamp(FC_YEAR, 4, 15)
USE_REFRESH_BY_DEFAULT = False   # True = open the dashboard on the newest refresh file
STAR_TEST_YEARS = [2022, 2023, 2024, 2025]
DOMAIN_TEST_YEARS = [2022, 2023, 2024, 2025, 2026]  # target years for the group/measure backtests

FSETS = {
    "Summary score + current star": ["summary", "cur_star"],
    "5 group scores + current star": GROUP_F + ["cur_star"],
    "5 group scores + 1-yr change + current star": GROUP_F + DELTA_F + ["cur_star"],
}
KINDS = {"Multinomial logistic regression": "logit", "Gradient-boosted trees": "gbm"}

STAR_COLORS = {1: "#b2182b", 2: "#ef8a62", 3: "#d9d9d9", 4: "#67a9cf", 5: "#2166ac"}
UR_COLORS = dict(zip(UR.values(), px.colors.qualitative.Safe))

st.set_page_config(page_title="UR Medicine Star Forecast", page_icon="⭐", layout="wide")

# full-width argument that works on old and new Streamlit versions
_V = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
WIDE = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}


# ----------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------
def zscore(x):
    """Standardize to mean 0, SD 1. Returns zeros when every value is the same."""
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * 0.0


def assign_stars(scores):
    """CMS-style k-means: trim 0.125% tails, 5 clusters seeded at quintile medians."""
    if len(scores) < 10:
        return pd.Series(pd.qcut(scores.rank(method="first"), min(5, len(scores)),
                                 labels=False) + 1, index=scores.index)
    x = scores.clip(*scores.quantile([0.00125, 0.99875]))
    v = x.to_numpy().reshape(-1, 1)
    init = np.array([np.median(q) for q in np.array_split(np.sort(v.ravel()), 5)]).reshape(-1, 1)
    km = KMeans(n_clusters=5, init=init, n_init=1, max_iter=1000).fit(v)
    order = np.argsort(km.cluster_centers_.ravel())
    rank = np.empty(5, int)
    rank[order] = np.arange(1, 6)
    return pd.Series(rank[km.labels_], index=scores.index)


def make_star_model(kind):
    """Return an unfitted star classifier: 'logit' or 'gbm' (gradient-boosted trees)."""
    if kind == "logit":
        # missing group -> 0 (national average) plus a missing-indicator column
        return make_pipeline(SimpleImputer(strategy="constant", fill_value=0, add_indicator=True),
                             StandardScaler(), LogisticRegression(max_iter=3000))
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                          l2_regularization=1.0, min_samples_leaf=50, random_state=0)


def usable_cols(tr, cols):
    """Drop a group (and its change) if it's present in < 50% of training rows (Safety, in practice)."""
    return [c for c in cols if not c.startswith(("g_", "d_")) or tr[c].notna().mean() >= 0.5]


def fit_star_model(tr, cols, kind):
    """Fit on rows with a known next_star. Returns (model, the columns it actually used)."""
    cols = usable_cols(tr, cols)
    model = make_star_model(kind).fit(tr[cols], tr.next_star.astype(int))
    return model, cols


def star_score(p, y):
    """Accuracy of predicted stars p against published stars y: exact %, within one star %, and MAE."""
    d = np.abs(np.asarray(p, float) - np.asarray(y, float))
    return {"exact_%": 100 * (d == 0).mean(), "within1_%": 100 * (d <= 1).mean(), "mae": d.mean()}


def recompute_summary(Z):
    """Weighted average of the group scores present (weights rescaled), as in cell 3."""
    w = pd.Series({f"g_{GSHORT[g]}": wt for g, wt in WEIGHTS.items()})
    gs = Z[w.index]
    return (gs * w).sum(axis=1, min_count=1) / gs.notna().mul(w).sum(axis=1)


def shift_groups(rows, shifts):
    """What-if: add `shifts[short]` SD to each group score (and to its 1-yr change)."""
    Z = rows.copy()
    for s, delta in shifts.items():
        if not delta:
            continue
        g, d = f"g_{s}", f"d_{s}"
        has = Z[g].notna()
        Z.loc[has, g] += delta
        Z.loc[has & Z[d].notna(), d] += delta
    Z["summary"] = recompute_summary(Z)
    return Z


def ur_name(fid):
    """Short name for a UR hospital; any other facility ID is returned unchanged."""
    return UR.get(fid, fid)


# ----------------------------------------------------------------------------------
# Data loading (cached)
# ----------------------------------------------------------------------------------
def _walk_csvs(zf, prefix=""):
    """Yield (path, bytes) for every CSV in a zip, including zips nested inside it."""
    for n in zf.namelist():
        if "__MACOSX" in n:
            continue
        if n.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(zf.read(n))) as inner:
                yield from _walk_csvs(inner, prefix + n + "/")
        elif n.lower().endswith(".csv"):
            yield prefix + n, zf.read(n)


def _norm_cols(df):
    """Trim and lowercase column names so headers match across CMS releases."""
    df.columns = [c.replace("﻿", "").strip().lower() for c in df.columns]
    return df


@st.cache_resource(show_spinner="Adding Hybrid_HWM from the CMS zips (first run only)…")
def add_hybrid_hwm(data_root, cache_path):
    """notebooks/overall_star.ipynb cell 1: Hybrid_HWM rows for every year where CMS's Mortality group has 8 measures.
    Returns (rows, years added). Cached to cache_path after the first read."""
    cache = Path(cache_path)
    if cache.exists():
        HWM = pd.read_parquet(cache)
        return HWM, sorted(HWM.archive_year.unique().tolist())
    add, counts = [], {}
    for y, d in REL.items():
        zp = Path(data_root) / f"hospitals_annual_{y}.zip"
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            for path, raw in _walk_csvs(z):
                p = path.lower()
                if d not in path or "pch_" in p:
                    continue
                if "complications_and_deaths-hospital" in p:
                    df = _norm_cols(pd.read_csv(io.BytesIO(raw), dtype=str))
                    h = df[df["measure id"].eq("Hybrid_HWM")]
                    add.append(pd.DataFrame({"archive_year": y,
                                             "facility_id": h["facility id"].str.strip().str.zfill(6),
                                             "group": "Mortality", "measure": "Hybrid_HWM",
                                             "score": h["score"]}))
                elif "hospital_general_information" in p:
                    df = _norm_cols(pd.read_csv(io.BytesIO(raw), dtype=str))
                    if "mort group measure count" in df:
                        counts[y] = pd.to_numeric(df["mort group measure count"], errors="coerce").max()
    if not add:
        return None, []
    HWM = pd.concat(add, ignore_index=True)
    use_years = [y for y, c in counts.items() if c == 8]   # only where CMS's Mortality group includes it
    HWM = HWM[HWM.archive_year.isin(use_years)].copy()
    HWM["score"] = pd.to_numeric(HWM.score, errors="coerce")
    cache.parent.mkdir(parents=True, exist_ok=True)
    HWM.to_parquet(cache, index=False)
    return HWM, sorted(use_years)


def latest_refresh():
    """Newest usable quarterly refresh file as (path, run date), or None.
    Only dashboard_refresh_* files count; the older cleaned_refresh_* files are in a different format."""
    found = []
    for p in REFRESH_DIR.glob("dashboard_refresh_*.parquet"):
        d = pd.to_datetime(p.stem.removeprefix("dashboard_refresh_"), format="%Y_%m_%d", errors="coerce")
        if pd.notna(d) and pd.Timestamp(REL[LAST_YEAR]) < d < REFRESH_CUTOFF:
            found.append((d, p))
    if not found:
        return None
    d, p = max(found)
    return p, d


@st.cache_resource(show_spinner="Applying the latest CMS refresh…")
def apply_refresh(base_path, refresh_path, base_mtime, refresh_mtime):
    """Swap LAST_YEAR's rows for the refresh file's and save the result in data/interim. Returns its path.
    Every later step is cached by file path, so a separate file keeps the two versions apart.
    The mtimes are only there to redo this when either input changes."""
    base, new = pd.read_parquet(base_path), pd.read_parquet(refresh_path)
    base["archive_year"] = base.archive_year.astype(int)
    out = pd.concat([base[base.archive_year.ne(LAST_YEAR)].assign(score=lambda d: pd.to_numeric(d.score, errors="coerce")),
                     new.assign(archive_year=LAST_YEAR)[list(base.columns)]], ignore_index=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"measures_with_{Path(refresh_path).stem}.parquet"
    out.to_parquet(path, index=False)
    return str(path)


@st.cache_resource(show_spinner=False)
def cleanliness_history():
    """Cleanliness on its own for past years, as rows like the measure table's.

    Refresh files have 'Cleanliness' where earlier years have 'Cleanliness & quietness', because CMS dropped the
    Quietness score. Comparing the two would show a false jump, so measure-level trends use this history instead.
    Past group scores and stars still use the pair, as CMS did."""
    p = PROCESSED / "pe_long.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    d = d[d.hcahps_measure_id.eq("H_CLEAN_LINEAR_SCORE") & d.archive_year.lt(LAST_YEAR) & d.linear_score.notna()]
    return pd.DataFrame({"group": PE, "facility_id": d.facility_id, "facility_name": d.facility_name, "state": d.state,
                         "archive_year": d.archive_year.astype(int), "measure": "Cleanliness", "score": d.linear_score,
                         "volume": d.n_surveys, "end_date": d.end_date, "higher_better": True})


def like_for_like(S):
    """Measure rows with past Cleanliness added when LAST_YEAR reports Cleanliness alone (see cleanliness_history)."""
    if not (S.archive_year.eq(LAST_YEAR) & S.measure.eq("Cleanliness")).any():
        return S
    hist = cleanliness_history()
    return S if hist is None else pd.concat([S, hist], ignore_index=True)


@st.cache_resource(show_spinner="Loading the combined measure table…")
def load_measures(path, data_root):
    """Load the combined measure table (columns in data/README.md), adding Hybrid_HWM if it is missing.
    What happened with Hybrid_HWM is recorded in ALL.attrs["hwm_note"]."""
    ALL = pd.read_parquet(path)
    ALL["facility_id"] = ALL.facility_id.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    ALL["archive_year"] = ALL.archive_year.astype(int)
    note = "Hybrid_HWM already in the measure table"
    if not ALL.measure.eq("Hybrid_HWM").any():
        HWM, years = add_hybrid_hwm(data_root, str(CACHE_DIR / "hybrid_hwm.parquet"))
        if HWM is not None and len(HWM):
            names = ALL.drop_duplicates("facility_id").set_index("facility_id")[["facility_name", "state"]]
            HWM = HWM.join(names, on="facility_id")
            ALL = pd.concat([ALL, HWM.reindex(columns=ALL.columns)], ignore_index=True)
            note = f"Hybrid_HWM added from the CMS zips for {', '.join(map(str, years))}"
        else:
            note = "⚠ Hybrid_HWM not found (St. James may be ineligible in 2026)"
    ALL.attrs["hwm_note"] = note
    return ALL


@st.cache_resource(show_spinner="Reading published stars from the CMS zips (first run only, a few minutes)…")
def load_published(data_root, cache_path):
    """Published overall star per hospital and CMS release: release, facility_id, pub_star.
    Reads cache_path if it exists; otherwise reads the CMS zips and writes it. None if neither is available."""
    cache = Path(cache_path)
    if cache.exists():
        PUB = pd.read_parquet(cache)
        PUB["release"] = pd.to_datetime(PUB.release)
        return PUB

    hgi_pat = re.compile(r"general_information|general information|xubh-q36u", re.I)

    def find_hgi(zf, path=""):
        for name in zf.namelist():
            if "__MACOSX" in name:
                continue
            if name.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(zf.read(name))) as inner:
                    yield from find_hgi(inner, f"{path}/{name}")
            elif name.lower().endswith(".csv") and hgi_pat.search(name):
                yield path, name, zf.read(name)

    recs = []
    for y in range(2019, LAST_YEAR + 1):
        zp = Path(data_root) / f"hospitals_annual_{y}.zip"
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            for src, name, raw in find_hgi(z):
                d = pd.read_csv(io.BytesIO(raw), dtype=str, encoding="latin-1")
                id_col = next(c for c in d.columns if re.search(r"facility id|provider id", c, re.I))
                rt_col = next((c for c in d.columns if c.strip().lower() == "hospital overall rating"), None)
                if rt_col is None:
                    continue
                recs.append(pd.DataFrame({
                    "src": src, "file": name,
                    "facility_id": d[id_col].str.strip().str.zfill(6),
                    "pub_star": pd.to_numeric(d[rt_col], errors="coerce")}))
    if not recs:
        return None
    PUB = pd.concat(recs, ignore_index=True)
    date = PUB.src.str.extract(r"(\d{4}-\d{2}-\d{2})")[0].fillna(PUB.file.str.extract(r"(\d{4}-\d{2}-\d{2})")[0])
    PUB["release"] = pd.to_datetime(date)
    PUB = (PUB.dropna(subset=["release"])
              .drop_duplicates(["release", "facility_id"])[["release", "facility_id", "pub_star"]])
    cache.parent.mkdir(parents=True, exist_ok=True)
    PUB.to_parquet(cache, index=False)
    return PUB


# ----------------------------------------------------------------------------------
# Step 1: rebuild the CMS star (notebook cells 2-4)
# ----------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Rebuilding the CMS star calculation…")
def reconstruct(measures_path, data_root, min_meas):
    """Rebuild the CMS star for every hospital and year.

    min_meas is the number of measures a group needs to count. Returns:
      S      measure scores with z-scores (+ = better)
      G      group scores
      H      summary score and eligibility for every hospital-year
      E      eligible hospital-years with their reconstructed star
      names  latest facility_name and state per facility_id
    """
    ALL = load_measures(measures_path, data_root).copy()
    ALL.loc[ALL.measure.eq("PSI_04"), "group"] = "Mortality"

    keep = ALL.group.ne(TE) | ALL.measure.isin(TE_STAR)
    S = ALL[keep].copy()
    S["score"] = pd.to_numeric(S.score, errors="coerce")
    S = S.dropna(subset=["score"])
    S["higher_better"] = S.group.eq(PE) | S.measure.isin(HIGHER_BETTER)
    S["z"] = S.groupby(["archive_year", "measure"]).score.transform(zscore)
    S.loc[~S.higher_better, "z"] *= -1

    G = (S.groupby(["archive_year", "facility_id", "group"]).z
           .agg(n_meas="size", raw="mean").reset_index())
    G = G[G.n_meas >= min_meas].copy()
    G["gscore"] = G.groupby(["archive_year", "group"]).raw.transform(zscore)

    G["w"] = G.group.map(WEIGHTS)
    G["wg"] = G.gscore * G.w
    G["ms"] = G.group.isin(["Mortality", "Safety"])
    H = (G.groupby(["archive_year", "facility_id"])
           .agg(n_groups=("group", "size"), wsum=("wg", "sum"), wtot=("w", "sum"), has_ms=("ms", "any"))
           .reset_index())
    H["summary"] = H.wsum / H.wtot
    H["eligible"] = (H.n_groups >= 3) & H.has_ms
    H["peer_group"] = H.n_groups.where(H.eligible)

    E = H[H.eligible].copy()
    E["star"] = E.groupby(["archive_year", "peer_group"]).summary.transform(assign_stars)

    # latest non-blank name and state per hospital (some rows, e.g. Hybrid_HWM added from the zips, have none)
    names = (ALL.sort_values("archive_year")
                .groupby("facility_id")[["facility_name", "state"]].last())
    return S, G, H, E, names


# ----------------------------------------------------------------------------------
# Step 2: link to published stars (cells 6-7, 10)
# ----------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Linking reconstructed and published stars…")
def model_table(measures_path, min_meas, data_root, pub_cache):
    """Build the star model's data: one row per eligible hospital and data year, 2020 onward.

    cur_star is the star in force at the data release; next_star (the target) is the star at the next refresh.
    Returns (table, reconstruction accuracy by year, expected releases that were not found),
    or None when there are no published stars.
    """
    S, G, H, E, names = reconstruct(measures_path, data_root, min_meas)
    PUB = load_published(data_root, pub_cache)
    if PUB is None:
        return None
    links, val = [], []
    for y, d in REL.items():
        d = pd.Timestamp(d)
        cur = (PUB.loc[PUB.release.eq(d), ["facility_id", "pub_star"]]
                  .rename(columns={"pub_star": "cur_star"}).assign(archive_year=y))
        nxt = REFRESH[REFRESH > d]
        if len(nxt):
            nx = (PUB.loc[PUB.release.eq(nxt[0]), ["facility_id", "pub_star"]]
                     .rename(columns={"pub_star": "next_star"}))
            cur = cur.merge(nx, on="facility_id", how="outer").assign(archive_year=y)
            m = E[E.archive_year.eq(y)].merge(nx, on="facility_id").dropna(subset=["next_star"])
            if len(m):
                diff = (m.star - m.next_star).abs()
                val.append({"data year": y, "next refresh": nxt[0].date(), "hospitals": len(m),
                            "exact match %": round(100 * (diff == 0).mean(), 1),
                            "within 1 star %": round(100 * (diff <= 1).mean(), 1),
                            "Spearman": round(m.summary.corr(m.next_star, method="spearman"), 3)})
        else:
            cur["next_star"] = np.nan
        links.append(cur)
    LINK = pd.concat(links, ignore_index=True)

    M = (E[["archive_year", "facility_id", "summary", "peer_group", "n_groups", "star"]]
           .merge(LINK, on=["archive_year", "facility_id"], how="left"))
    M = M[M.archive_year >= 2020]  # targets from Apr 2021 on use the current CMS method

    GW = (G.assign(g=G.group.map(GSHORT))
            .pivot_table(index=["archive_year", "facility_id"], columns="g", values="gscore"))
    GW.columns = [f"g_{c}" for c in GW.columns]
    GW = GW.reindex(columns=GROUP_F)
    prev = (GW.reset_index().assign(archive_year=lambda d: d.archive_year + 1)
              .set_index(["archive_year", "facility_id"]))
    DW = GW - prev.reindex(GW.index)
    DW.columns = DELTA_F

    X = (M.merge(GW.reset_index(), on=["archive_year", "facility_id"], how="left")
          .merge(DW.reset_index(), on=["archive_year", "facility_id"], how="left"))

    found = sorted(PUB.release.dt.date.unique())
    missing = [str(pd.Timestamp(d).date()) for d in list(REL.values()) + list(REFRESH)
               if pd.Timestamp(d).date() not in found]
    return X, pd.DataFrame(val), missing


@st.cache_data(show_spinner="Backtesting the star model…")
def star_backtest(measures_path, min_meas, data_root, pub_cache, fset, kind, gap):
    """Walk-forward accuracy of the model and two baselines for each year in STAR_TEST_YEARS.
    gap = data years skipped between the last training year and the test year."""
    X = model_table(measures_path, min_meas, data_root, pub_cache)[0]
    LAB = X.dropna(subset=["next_star", "cur_star"])
    res = []
    for ty in STAR_TEST_YEARS:
        tr = LAB[LAB.archive_year <= ty - 1 - gap]
        te = LAB[LAB.archive_year.eq(ty)]
        if len(tr) < 100 or te.empty or tr.next_star.nunique() < 2:
            continue
        model, used = fit_star_model(tr, FSETS[fset], kind)
        preds = {"No change (persistence baseline)": te.cur_star,
                 "Reconstructed star (rule-based)": te.star,
                 "Model": model.predict(te[used])}
        for name, p in preds.items():
            res.append({"test year": ty, "method": name, "hospitals": len(te), **star_score(p, te.next_star)})
    return pd.DataFrame(res)


@st.cache_resource(show_spinner="Fitting the forecast model…")
def star_forecast(measures_path, min_meas, data_root, pub_cache, fset, kind):
    """Fit on every labeled year and forecast the next refresh from LAST_YEAR data.
    Returns (model, columns used, star classes, forecasts with p1..p5, pred_star and exp_star)."""
    X = model_table(measures_path, min_meas, data_root, pub_cache)[0]
    LAB = X.dropna(subset=["next_star", "cur_star"])
    model, used = fit_star_model(LAB, FSETS[fset], kind)
    F = X[X.archive_year.eq(LAST_YEAR)].dropna(subset=["cur_star"]).copy()
    classes = np.asarray(model.classes_)
    P = model.predict_proba(F[used])
    for k, c in enumerate(classes):
        F[f"p{int(c)}"] = P[:, k]
    F["pred_star"] = classes[P.argmax(axis=1)]
    F["exp_star"] = (P * classes).sum(axis=1)
    return model, used, classes, F


def predict_probs(model, used, classes, rows):
    """Star probabilities for the given rows, one column per star."""
    P = model.predict_proba(rows[used])
    return pd.DataFrame(P, index=rows.index, columns=[int(c) for c in classes])


# ----------------------------------------------------------------------------------
# Step 3: group-level forecasts
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner="Forecasting group scores…")
def group_score_forecast(measures_path, data_root, min_meas, group):
    """Next-year group score (z vs national) from this year's score and its 1-yr change."""
    G = reconstruct(measures_path, data_root, min_meas)[1]
    g = G.loc[G.group.eq(group), ["archive_year", "facility_id", "gscore"]]
    prev = g.assign(archive_year=g.archive_year + 1).rename(columns={"gscore": "g_prev"})
    nxt = g.assign(archive_year=g.archive_year - 1).rename(columns={"gscore": "g_next"})
    D = g.merge(prev, on=["archive_year", "facility_id"], how="left").merge(
        nxt, on=["archive_year", "facility_id"], how="left")
    D["delta"] = D.gscore - D.g_prev
    feats = ["gscore", "delta"]
    P = D.dropna(subset=["g_next"])

    def mk():
        return make_pipeline(SimpleImputer(strategy="constant", fill_value=0, add_indicator=True),
                             LinearRegression())

    val = []
    for ty in DOMAIN_TEST_YEARS:
        tr, te = P[P.archive_year <= ty - 2], P[P.archive_year.eq(ty - 1)]
        if len(tr) < 200 or len(te) < 30:
            continue
        p = mk().fit(tr[feats], tr.g_next).predict(te[feats])
        val.append({"target year": ty, "hospitals": len(te),
                    "model MAE": np.abs(te.g_next - p).mean(),
                    "no-change MAE": np.abs(te.g_next - te.gscore).mean()})
    hist = D[["archive_year", "facility_id", "gscore"]]
    if len(P) < 200:
        return hist, pd.DataFrame(val), pd.DataFrame(columns=["facility_id", "current", "forecast"])
    model = mk().fit(P[feats], P.g_next)
    cur = D[D.archive_year.eq(LAST_YEAR)].copy()
    cur["forecast"] = model.predict(cur[feats])
    fc = cur.rename(columns={"gscore": "current"})[["facility_id", "current", "forecast"]]
    return hist, pd.DataFrame(val), fc


@st.cache_data(show_spinner="Forecasting each measure…")
def measure_forecast(measures_path, data_root, min_meas, group):
    """Per measure: next-year score = national mean now + predicted deviation (the PE notebook method)."""
    S = like_for_like(reconstruct(measures_path, data_root, min_meas)[0])
    d = S[S.group.eq(group)]
    W = d.pivot_table(index=["archive_year", "facility_id"], columns="measure", values="score", aggfunc="first")
    if LAST_YEAR not in W.index.get_level_values(0):
        return None
    nat = W.groupby(level="archive_year").mean()
    DEV = W - nat.loc[W.index.get_level_values("archive_year")].to_numpy()
    now = [m for m in W.columns if W.xs(LAST_YEAR)[m].notna().any()]
    hb = d.drop_duplicates("measure").set_index("measure").higher_better

    cur = DEV[now].add_prefix("dev_")
    if "volume" in d and d.volume.notna().any():
        vol = d.groupby(["archive_year", "facility_id"]).volume.mean()
        cur["log_vol"] = np.log(vol.where(vol > 0)).reindex(cur.index)
    cur = cur.join(W[now].add_prefix("score_"))
    nxt = W[now].add_prefix("next_").reset_index()
    nxt["archive_year"] -= 1
    PAIRS = cur.reset_index().merge(nxt, on=["archive_year", "facility_id"], how="inner")
    PAIRS["target_year"] = PAIRS.archive_year + 1

    def mk():
        return make_pipeline(SimpleImputer(strategy="median"), LinearRegression())

    val, fcs = [], []
    cur_now = cur.xs(LAST_YEAR, level="archive_year")
    for m in now:
        rows = PAIRS.dropna(subset=[f"next_{m}", f"dev_{m}"])
        if len(rows) < 200:
            continue
        feats = [c for c in cur.columns if c.startswith("dev_") or c == "log_vol"]
        feats = [c for c in feats if rows[c].notna().mean() >= 0.5 or c == f"dev_{m}"]
        for ty in DOMAIN_TEST_YEARS:
            tr, te = rows[rows.target_year < ty], rows[rows.target_year.eq(ty)]
            if len(tr) < 200 or len(te) < 30:
                continue
            target = tr[f"next_{m}"] - tr.target_year.map(nat[m])  # deviation next year
            p = nat.loc[ty - 1, m] + mk().fit(tr[feats], target).predict(te[feats])
            err = te[f"next_{m}"] - p
            val.append({"measure": m, "target year": ty, "hospitals": len(te),
                        "model MAE": err.abs().mean(), "bias": err.mean(),
                        "no-change MAE": (te[f"next_{m}"] - te[f"score_{m}"]).abs().mean()})
        target = rows[f"next_{m}"] - rows.target_year.map(nat[m])
        model = mk().fit(rows[feats], target)
        X = cur_now[cur_now[f"dev_{m}"].notna()]
        fcs.append(pd.DataFrame({"facility_id": X.index, "measure": m,
                                 "current": X[f"score_{m}"].to_numpy(),
                                 "forecast": nat.loc[LAST_YEAR, m] + model.predict(X[feats])}))
    hist = (W[now].stack().rename("score").reset_index())
    FC = pd.concat(fcs, ignore_index=True) if fcs else pd.DataFrame(
        columns=["facility_id", "measure", "current", "forecast"])
    return {"hist": hist, "val": pd.DataFrame(val), "fc": FC,
            "nat": nat[now], "higher_better": hb.reindex(now)}


# ----------------------------------------------------------------------------------
# Hospital snapshot (current state, by measure)
# ----------------------------------------------------------------------------------
MEASURE_NAMES = {
    "MORT_30_AMI": "Death rate for heart attack patients",
    "MORT_30_CABG": "Death rate for CABG surgery patients",
    "MORT_30_COPD": "Death rate for COPD patients",
    "MORT_30_HF": "Death rate for heart failure patients",
    "MORT_30_PN": "Death rate for pneumonia patients",
    "MORT_30_STK": "Death rate for stroke patients",
    "PSI_04": "Deaths among surgical patients with serious treatable complications",
    "Hybrid_HWM": "Hybrid hospital-wide all-cause mortality",
    "HAI_1": "Central line-associated bloodstream infections (CLABSI)",
    "HAI_2": "Catheter-associated urinary tract infections (CAUTI)",
    "HAI_3": "Surgical site infections, colon surgery",
    "HAI_4": "Surgical site infections, abdominal hysterectomy",
    "HAI_5": "MRSA bacteremia",
    "HAI_6": "Clostridium difficile (C. diff) infections",
    "COMP_HIP_KNEE": "Complications after hip/knee replacement",
    "PSI_90": "Serious complications (PSI 90 composite)",
    "EDAC_30_AMI": "Excess days in acute care after heart attack",
    "EDAC_30_HF": "Excess days in acute care after heart failure",
    "EDAC_30_PN": "Excess days in acute care after pneumonia",
    "READM_30_CABG": "Readmission rate after CABG surgery",
    "READM_30_COPD": "Readmission rate for COPD patients",
    "READM_30_HIP_KNEE": "Readmission rate after hip/knee replacement",
    "READM_30_HOSP_WIDE": "Hospital-wide all-cause readmission",
    "Hybrid_HWR": "Hybrid hospital-wide readmission",
    "READM_30_AMI": "Readmission rate for heart attack patients",
    "READM_30_HF": "Readmission rate for heart failure patients",
    "READM_30_PN": "Readmission rate for pneumonia patients",
    "OP_32": "Unplanned visits after outpatient colonoscopy",
    "OP_35_ADM": "Admissions after outpatient chemotherapy",
    "OP_35_ED": "ED visits after outpatient chemotherapy",
    "OP_36": "Hospital visits after outpatient surgery",
    "ED_2B": "Admit decision to ED departure time (minutes)",
    "IMM_3": "Healthcare workers given influenza vaccination",
    "OP_2": "Fibrinolytic therapy within 30 min of ED arrival",
    "OP_3B": "Median time to transfer for acute coronary intervention",
    "OP_8": "MRI lumbar spine for low back pain",
    "OP_10": "Abdomen CT use of contrast material",
    "OP_13": "Cardiac imaging for preoperative risk assessment",
    "OP_18B": "Median time in ED, arrival to departure (minutes)",
    "OP_22": "Left before being seen",
    "OP_23": "Head CT results for stroke within 45 minutes",
    "OP_29": "Appropriate follow-up interval after colonoscopy",
    "OP_33": "External beam radiotherapy for bone metastases",
    "PC_01": "Elective delivery before 39 weeks",
    "SEP_1": "Appropriate care for severe sepsis and septic shock",
}
STATUS_COLORS = {"Better": "#2166ac", "Same": "#80cdc1", "Worse": "#d6604d"}


def mname(m):
    """Plain-English measure name, or '' when a measure code has none."""
    return (MEASURE_NAMES.get(m) or MEASURE_NAMES.get(re.sub(r"_SIR$", "", m))
            or (m if " " in m else ""))


@st.cache_data(show_spinner="Building the hospital snapshot…")
def snapshot_table(measures_path, data_root, min_meas, fid, year):
    """One row per measure for one hospital-year: score, national mean, NY median, z (+ = better),
    change since the previous year, and the measure's effective weight in the summary score."""
    S = reconstruct(measures_path, data_root, min_meas)[0]
    yr = S[S.archive_year.eq(year)]
    nat = yr.groupby("measure").score.mean().rename("national")
    ny = yr[yr.state.eq("NY")].groupby("measure").score.median().rename("NY median") \
        if "state" in yr else pd.Series(dtype=float, name="NY median")
    h = yr[yr.facility_id.eq(fid)][["group", "measure", "score", "z", "higher_better"]].set_index("measure")
    if h.empty:
        return h
    prev = like_for_like(S) if year == LAST_YEAR else S
    p = prev[prev.archive_year.eq(year - 1) & prev.facility_id.eq(fid)].set_index("measure").score.rename("prev score")
    T = h.join(nat).join(ny).join(p)
    chg = T.score - T["prev score"]
    better_dir = better_change(chg, T.higher_better.astype(bool))  # + = better, whichever way the measure runs
    T["trend"] = np.select([better_dir > 0, better_dir < 0], ["Improved", "Declined"],
                           np.where(T["prev score"].isna(), "New", "Unchanged"))
    # effective weight: group weight split evenly over the hospital's measures in that group,
    # rescaled over the groups that count (>= min_meas measures), as in the summary score
    n = T.groupby("group").size()
    counted = n[n >= min_meas]
    wtot = sum(WEIGHTS[g] for g in counted.index)
    T["weight"] = [WEIGHTS[g] / wtot / counted[g] if g in counted.index and wtot else 0.0 for g in T.group]
    return T.reset_index()


def card_html(r, fc):
    """fc = None, or {"value": forecast, "mae": backtest error for this measure}."""
    color = STATUS_COLORS[r.status]
    arrow = {"Improved": "▲", "Declined": "▼", "Unchanged": "＝", "New": "•"}[r.trend]
    tcol = {"Improved": "#2166ac", "Declined": "#d6604d"}.get(r.trend, "#888")
    fmt = (lambda v: "–" if pd.isna(v) else (f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}"))
    fc_cell, fc_foot = "", ""
    if fc is not None:
        out = forecast_outlook(r.score, fc["value"], r.higher_better, fc.get("mae", 0.0))
        ocol = OUTLOOK_STYLE.get(out, "#888")
        fc_cell = (f'<div><div class="lab">Forecast {FC_YEAR}</div>'
                   f'<div class="val" style="color:{ocol}">{fmt(fc["value"])}</div>'
                   f'<div class="lab" style="color:{ocol};opacity:1">{out or ""}</div></div>')
        if out:
            fc_foot = f' · <span style="color:{ocol}">forecast {out}</span>'
    html = f"""
<div class="mcard">
  <div class="top"><span class="mid">{r.measure}</span>
    <span class="badge" style="background:{color}22;color:{color};border:1px solid {color}">{r.status.upper()}</span></div>
  <div class="name">{mname(r.measure)}</div>
  <div class="row">
    <div><div class="lab">Hospital</div><div class="val">{fmt(r.score)}</div></div>
    <div><div class="lab">National</div><div class="val">{fmt(r.national)}</div></div>
    <div><div class="lab">Weight</div><div class="val">{r.weight:.3f}</div></div>
    {fc_cell}
  </div>
  <div class="foot"><span style="color:{tcol}">{arrow} {r.trend}</span> since last year{fc_foot} ·
    {'higher' if r.higher_better else 'lower'} is better · z {r.z:+.2f}</div>
</div>"""
    return " ".join(line.strip() for line in html.splitlines())  # no indents: markdown would show them as code


CARD_CSS = """
<style>
.mcard{border:1px solid rgba(128,128,128,.35);border-radius:10px;padding:10px 14px;margin-bottom:12px;min-height:150px}
.mcard .top{display:flex;justify-content:space-between;align-items:center}
.mcard .mid{font-weight:700;font-size:.9rem}
.mcard .badge{font-size:.7rem;font-weight:700;padding:2px 9px;border-radius:12px}
.mcard .name{font-size:.78rem;opacity:.75;min-height:2.2em;margin:2px 0 6px}
.mcard .row{display:flex;justify-content:space-between;text-align:center}
.mcard .lab{font-size:.7rem;opacity:.7}
.mcard .val{font-size:1.05rem;font-weight:600}
.mcard .foot{font-size:.7rem;opacity:.8;margin-top:6px}
</style>"""


# ----------------------------------------------------------------------------------
# Layout helpers
# ----------------------------------------------------------------------------------
CHART_H = 340  # default chart height, so every chart lines up


# one fixed color per group, matched to the square on its toggle chip (not red/blue, which mean worse/better)
GROUP_COLORS = {"Mortality": "#55acee", "Safety": "#f4900c", "Readmission": "#aa8ed6",
                PE: "#78b159", TE: "#c1694f"}
GROUP_CHIP = {"Mortality": "🟦", "Safety": "🟧", "Readmission": "🟪", PE: "🟩", TE: "🟫"}


def group_toggle(label, key):
    """One row of on/off chips, one per group, each showing its chart color. Returns the groups switched on."""
    fmt = lambda g: f"{GROUP_CHIP[g]} {g}"
    if hasattr(st, "pills"):
        on = st.pills(label, GROUPS, selection_mode="multi", default=GROUPS, format_func=fmt, key=key)
    else:  # older Streamlit
        on = st.multiselect(label, GROUPS, default=GROUPS, format_func=fmt, key=key)
    return list(on or [])


def show_chart(fig, height=CHART_H, toolbar=True, **layout):
    """Plot with the dashboard's standard margins and height. toolbar=False hides Plotly's hover toolbar."""
    base = dict(height=height, margin=dict(l=0, r=0, t=10, b=0))
    base.update(layout)
    fig.update_layout(**base)
    st.plotly_chart(fig, config={"displayModeBar": toolbar, "displaylogo": False}, **WIDE)


def box():
    """Bordered box (plain container on Streamlit versions without borders)."""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def how_to_read(text, label="How to read this"):
    """Collapsed expander holding a chart's explanation."""
    with st.expander(label):
        st.markdown(text)


def mlabel(m, width=None):
    """'MORT_30_HF · Death rate for heart failure patients' (names that are already words stay as they are)."""
    n = mname(m)
    lab = m if not n or n == m else f"{m} · {n}"
    return lab if width is None or len(lab) <= width else lab[:width - 1] + "…"


# ----------------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------------
with st.sidebar:
    st.title("Star forecast")
    st.caption(f"Data year {LAST_YEAR}; next Center for Medicaid Services refresh: mid-{FC_YEAR})")

    st.markdown("**Star model**")
    fset = st.selectbox("Features (model inputs)", list(FSETS), index=0,
                        help="The slides use 'Summary score + current star'.")
    kind = KINDS[st.radio("Model", list(KINDS), index=0)]

    RF, use_refresh = latest_refresh(), False
    if RF:
        use_refresh = st.radio(
            f"{LAST_YEAR} data", [False, True], index=int(USE_REFRESH_BY_DEFAULT),
            format_func=lambda v: f"CMS refresh, {RF[1]:%Y-%m-%d}" if v else f"Release {REL[LAST_YEAR]}",
            help=f"The refresh replaces {LAST_YEAR}'s measures with newer CMS data. Earlier years, the published "
                 "stars and the star model's training data stay the same.")

    with st.expander("Settings"):
        gap = st.radio("Backtest gap / embargo (years skipped before test year)", [0, 1], index=0,
                       horizontal=True, help="Gap 1 checks for temporal leakage from overlapping measure windows.")
        min_meas = st.number_input("Measures needed for a group to count", 1, 5, 3)
        st.markdown("**Data locations**")
        measures_path = st.text_input("Combined measure table", str(find_measure_table()))
        data_root = st.text_input("CMS zips folder (published stars)", str(DATA_DIR))
        pub_cache = st.text_input("Published-star cache", str(find_pub_cache()))
        st.caption("Defaults point to `data/processed/` and `data/raw/` in the repo. Published stars are "
                   "read from the zips once and saved to the cache file. Delete it to re-read the zips.")

if not Path(measures_path).exists():
    st.error(f"Can't find `{measures_path}`. Expected it in `data/processed/`. Run "
             "`notebooks/overall_star.ipynb` to create it, or fix the path under **Settings → Data locations** "
             "in the sidebar.")
    st.stop()

if use_refresh:
    measures_path = apply_refresh(measures_path, str(RF[0]), Path(measures_path).stat().st_mtime, RF[0].stat().st_mtime)
DATA_LABEL = f"CMS refresh {RF[1]:%Y-%m-%d}" if use_refresh else f"release {REL[LAST_YEAR]}"

S, G, H, E, NAMES = reconstruct(measures_path, data_root, int(min_meas))
_hwm_note = load_measures(measures_path, data_root).attrs.get("hwm_note", "")
if _hwm_note.startswith("⚠"):  # only speak up when Hybrid_HWM is missing
    st.sidebar.warning(_hwm_note)
MT = model_table(measures_path, int(min_meas), data_root, pub_cache)
if MT is None:
    st.sidebar.warning("No published stars found, so the Overall tab is off. "
                       "Check the CMS zips folder under Settings. The group tabs still work.")

# ----------------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------------
st.title("UR Medicine: CMS Overall Star Rating forecast")
st.caption(f"Data year {LAST_YEAR} ({DATA_LABEL}) → forecast for the next CMS refresh "
           f"(expected mid-{FC_YEAR}). All U.S. hospitals train the models; the six UR Medicine "
           "hospitals are the cases shown.")
if use_refresh:
    st.info(f"Showing refreshed {LAST_YEAR} data. Patient experience uses Cleanliness alone, because CMS no longer "
            "publishes the Quietness score. Infection scores may not be comparable with earlier years. "
            f"Switch back to release {REL[LAST_YEAR]} in the sidebar.")

tabs = st.tabs(["Hospital snapshot", "Star forecast"] + GROUPS + ["Methods & data checks"])


# ---------------------------------- Snapshot -------------------------------------
with tabs[0]:
    # hospital picker: UR hospitals first, then every other hospital in the data
    others = (NAMES[~NAMES.index.isin(list(UR))]
              .assign(label=lambda d: d.facility_name.fillna("").str.title() + ", "
                      + d.state.fillna("") + " (" + d.index + ")")
              .sort_values("label"))
    opts = list(UR) + list(others.index)
    labels = {**{k: f"{v} ({k})" for k, v in UR.items()}, **others.label.to_dict()}
    years = sorted(S.archive_year.unique())
    with box():
        c1, c2, c3 = st.columns([3, 1, 2])
        fid = c1.selectbox("Hospital", opts, format_func=lambda k: labels.get(k, k), key="snap_h",
                           help="Type to search any hospital by name, state or CCN.")
        year = c2.selectbox("Data year", years[::-1], key="snap_y")
        thr = c3.slider("Better / worse threshold (SD from national mean)", 0.25, 2.0, 1.0, 0.25, key="snap_thr",
                        help="A measure is 'Better' or 'Worse' than national when the hospital is at least this "
                             "many standard deviations from the national mean, in the better or worse direction. "
                             "Everything in between counts as 'Same'.")
    hname = labels.get(fid, fid).rsplit(" (", 1)[0]

    T = snapshot_table(measures_path, data_root, int(min_meas), fid, int(year))
    if T.empty:
        st.info(f"{hname} has no star-rating measures in {year}.")
    else:
        T["status"] = np.select([T.z >= thr, T.z <= -thr], ["Better", "Worse"], "Same")
        N = len(T)

        # 1. key performance indicators
        st.subheader(f"{year} key performance indicators: {hname}")
        with box():
            k = st.columns(4)
            nb, nw = (T.status == "Better").sum(), (T.status == "Worse").sum()
            ni, nd = (T.trend == "Improved").sum(), (T.trend == "Declined").sum()
            k[0].metric("Better than national", f"{nb} of {N}", f"{nb / N:.1%} of measures", delta_color="off")
            k[1].metric("Worse than national", f"{nw} of {N}", f"{nw / N:.1%} of measures", delta_color="off")
            if year == min(years):
                k[2].metric("Improved since previous year", "–", "no earlier year in the data", delta_color="off")
                k[3].metric("Declined since previous year", "–", "no earlier year in the data", delta_color="off")
            else:
                k[2].metric(f"Improved since {year - 1}", f"{ni}", f"{(T.trend == 'Unchanged').sum()} unchanged",
                            delta_color="off")
                k[3].metric(f"Declined since {year - 1}", f"{nd}", f"{(T.trend == 'New').sum()} new this year",
                            delta_color="off")

        # 2. measure group performance
        st.divider()
        st.subheader(f"{year} measure group performance")
        Gy = G[G.archive_year.eq(year)].merge(NAMES[["state"]], left_on="facility_id", right_index=True, how="left")
        gp = pd.DataFrame({
            hname: Gy[Gy.facility_id.eq(fid)].set_index("group").gscore,
            "NY median": Gy[Gy.state.eq("NY")].groupby("group").gscore.median(),
        }).reindex(GROUPS)
        gl = gp.reset_index(names="group").melt(id_vars="group", var_name="series", value_name="score")
        fig = px.bar(gl, x="group", y="score", color="series", barmode="group",
                     color_discrete_sequence=["#2166ac", "#bdbdbd"],
                     labels={"score": "group score (SD vs national, + = better)", "group": ""})
        fig.add_hline(y=0, line_dash="dash", line_color="grey", annotation_text="national mean")
        show_chart(fig, legend_title_text="")
        missing = [g for g in GROUPS if pd.isna(gp.loc[g, hname])]
        if missing:
            st.caption(f"No group score (fewer than {min_meas} measures): {', '.join(missing)}.")
        how_to_read("Group scores are z-scores standardized within the year, so the national mean is always 0. "
                    "Bars above 0 are better than the national average, bars below are worse.")

        st.divider()
        # one row of group toggles that controls both panels below
        with box():
            ug = group_toggle("Measure groups (click to switch each on or off; controls both panels below)",
                              key="snap_ug")
        left, right = st.columns(2)
        # 3. underperforming measures ranking
        with left:
            st.subheader(f"{year} underperforming measures")
            top_n = st.slider("Show", 5, 25, 10, key="snap_n")
            U = T[(T.z < 0) & T.group.isin(ug)].nsmallest(top_n, "z")
            # short code on the axis, full name on hover and in the table on the right
            U = U.sort_values("z", ascending=False).assign(name=lambda d: d.measure.map(lambda m: mname(m) or m))
            if not ug:
                st.info("Switch on at least one group.")
            elif U.empty:
                st.success("Every measure in the selected groups is at or above the national mean.")
            else:
                fig = px.bar(U, x="z", y="measure", color="group", orientation="h",
                             color_discrete_map=GROUP_COLORS,
                             hover_name="name",
                             hover_data={"score": ":.2f", "national": ":.2f", "z": ":+.2f",
                                         "measure": False, "group": False},
                             labels={"z": "SD below national mean (+ = better)", "measure": ""},
                             category_orders={"group": GROUPS})
                show_chart(fig, height=80 + 30 * len(U), toolbar=False, bargap=0.25, showlegend=False,
                           margin=dict(l=0, r=10, t=10, b=0),
                           yaxis=dict(categoryorder="array", categoryarray=list(U.measure)))
                how_to_read("Ranked by how far below the national mean the hospital is, in standard deviations, "
                            "flipped so lower = worse for every measure. Bar colors match the group toggles above. "
                            "Hover a bar for the measure's full name; the table on the right lists them too.")

        # 4. distribution vs national with domain drilldown
        with right:
            st.subheader(f"{year} performance vs national benchmarks")
            D = T[T.group.isin(ug)]
            cnt = D.status.value_counts().reindex(["Worse", "Same", "Better"], fill_value=0)
            dd = pd.DataFrame({"status": [f"{s} than national ({n})" if s != "Same" else f"Same as national ({n})"
                                          for s, n in cnt.items()], "n": cnt.values, "key": cnt.index})
            fig = px.bar(dd, x="n", y="status", color="key", orientation="h",
                         color_discrete_map=STATUS_COLORS, labels={"n": "measures", "status": ""})
            show_chart(fig, height=200, toolbar=False, showlegend=False, bargap=0.35)
            if len(D):
                DT = D.sort_values("z").assign(measure=lambda d: d.measure.map(mlabel),
                                                group=lambda d: d.group.map(lambda g: f"{GROUP_CHIP[g]} {g}"))
                st.dataframe(DT[["measure", "status", "z", "score", "national", "group"]],
                             hide_index=True, height=300, **WIDE,
                             column_config={
                                 "measure": st.column_config.TextColumn("Measure", width="medium"),
                                 "status": st.column_config.TextColumn("Status", width="small"),
                                 "z": st.column_config.NumberColumn("z", format="%+.2f", width="small",
                                                                   help="SD from the national mean, + = better"),
                                 "score": st.column_config.NumberColumn("Score", format="%.2f", width="small"),
                                 "national": st.column_config.NumberColumn("National", format="%.2f", width="small"),
                                 "group": st.column_config.TextColumn("Group", width="medium")})

        # 5. individual metric cards
        st.divider()
        st.subheader(f"{year} individual metric analysis")
        with box():
            f1, f2, f3 = st.columns([2, 2, 1])
            cg = f1.multiselect("Domains", GROUPS, default=GROUPS, key="snap_cg")
            cs = f2.multiselect("Status", ["Worse", "Same", "Better"], default=["Worse", "Same", "Better"],
                                key="snap_cs")
            sort = f3.selectbox("Sort by", ["Worst first", "Best first", "Weight", "Domain"], key="snap_sort")
        C = T[T.group.isin(cg) & T.status.isin(cs)]
        C = {"Worst first": C.sort_values("z"), "Best first": C.sort_values("z", ascending=False),
             "Weight": C.sort_values("weight", ascending=False),
             "Domain": C.assign(o=C.group.map(GROUPS.index)).sort_values(["o", "measure"])}[sort]

        fcs = {}
        if year == LAST_YEAR:  # attach the next-year forecast (and its backtest error) to each card
            for g in C.group.unique():
                MF = measure_forecast(measures_path, data_root, int(min_meas), g)
                if MF is None or MF["fc"].empty:
                    continue
                mae = (MF["val"].groupby("measure")["model MAE"].mean()
                       if not MF["val"].empty else pd.Series(dtype=float))
                f = MF["fc"][MF["fc"].facility_id.eq(fid)]
                for m, v in zip(f.measure, f.forecast):
                    fcs[m] = {"value": v, "mae": float(mae.get(m, 0.0))}
        st.markdown(CARD_CSS, unsafe_allow_html=True)
        if fcs:
            outs = pd.Series([forecast_outlook(r.score, fcs[r.measure]["value"], r.higher_better,
                                               fcs[r.measure]["mae"])
                              for r in C.itertuples() if r.measure in fcs], dtype=object).value_counts()
            st.markdown(f"**{FC_YEAR} forecast:** "
                        f"<span style='color:#2166ac'>{outs.get('improving', 0)} improving</span> · "
                        f"<span style='color:#d6604d'>{outs.get('worsening', 0)} worsening</span> · "
                        f"{outs.get('holding steady', 0)} holding steady", unsafe_allow_html=True)
        cols = st.columns(3)
        for i, r in enumerate(C.itertuples()):
            cols[i % 3].markdown(card_html(r, fcs.get(r.measure)), unsafe_allow_html=True)
        how_to_read("- **Weight** is the measure's share of the summary score: its group's CMS weight, split evenly "
                    "across the hospital's measures in that group and rescaled over the groups that count.\n"
                    "- **Better / Same / Worse** uses the threshold at the top of this page. CMS's own 'compared "
                    "to national' flag is based on confidence intervals, so its counts can differ.\n"
                    "- **Improved / declined** and the **forecast outlook** follow each measure's direction: a "
                    "lower death or readmission rate counts as better, a higher patient satisfaction score counts "
                    "as better.\n"
                    "- The forecast only counts as improving or worsening when the change is bigger than the "
                    "measure's backtest error (MAE).")
        st.download_button("Download this hospital's measures (CSV)", T.to_csv(index=False).encode(),
                           f"{fid}_{year}_measures.csv", "text/csv")


# ---------------------------------- Overall --------------------------------------
with tabs[1]:
    if MT is None:
        st.info("Published stars are needed for this tab. Set the CMS zips folder under "
                "**Settings → Data locations** in the sidebar.")
    else:
        X, VAL, missing_rel = MT
        if missing_rel:
            st.warning("These releases weren't found among the published-star files, so rows tied to "
                       f"them have no star: {', '.join(missing_rel)}")
        model, used, classes, F = star_forecast(measures_path, int(min_meas), data_root, pub_cache, fset, kind)
        dropped = [c for c in FSETS[fset] if c not in used]
        if dropped:
            st.caption(f"Left out (present in < 50% of training rows): {', '.join(dropped)}")

        FU = F[F.facility_id.isin(UR)].copy()
        FU["hospital"] = FU.facility_id.map(UR)
        FU = FU.set_index("hospital").reindex([h for h in UR.values() if h in set(FU.hospital)])
        not_fc = [h for h in UR.values() if h not in FU.index]

        # 1. headline: gain / keep / lose
        st.subheader(f"Forecast star at the next refresh: {FC_YEAR}")
        move = np.sign(FU.pred_star - FU.cur_star)
        with box():
            k = st.columns(3)
            for c, (lab, v) in zip(k, [("Forecast to gain a star", 1), ("Forecast to keep their star", 0),
                                       ("Forecast to lose a star", -1)]):
                who = list(FU.index[move.eq(v)])
                c.metric(lab, f"{len(who)} of {len(FU)}")
                c.caption(", ".join(who) if who else "none")

        # 2. one card per hospital, three per row
        for i in range(0, len(FU), 3):
            cols = st.columns(3)
            for c, (h, r) in zip(cols, FU.iloc[i:i + 3].iterrows()):
                top2 = sorted(((r[f"p{int(k)}"], int(k)) for k in classes), reverse=True)[:2]
                with c, box():
                    st.metric(h, f"{int(r.pred_star)} ★",
                              delta=f"{int(r.pred_star - r.cur_star):+d} vs now ({int(r.cur_star)} ★)"
                              if r.pred_star != r.cur_star else f"same as now ({int(r.cur_star)} ★)",
                              delta_color="normal" if r.pred_star != r.cur_star else "off")
                    st.caption(f"{top2[0][0]:.0%} {top2[0][1]}★ · {top2[1][0]:.0%} {top2[1][1]}★ · "
                               f"expected {r.exp_star:.2f}")
        if not_fc:
            st.caption(f"Not forecast (not eligible in the {LAST_YEAR} rebuild or no current star): "
                       + ", ".join(not_fc))

        long = (FU[[f"p{int(k)}" for k in classes]].rename(columns=lambda c: int(c[1:]))
                  .reset_index().melt(id_vars="hospital", var_name="star", value_name="p"))
        fig = px.bar(long, y="hospital", x="p", color=long.star.astype(str), orientation="h",
                     color_discrete_map={str(k): v for k, v in STAR_COLORS.items()},
                     category_orders={"star": [str(k) for k in range(1, 6)],
                                      "hospital": list(FU.index)},
                     labels={"p": "probability", "color": "star"},
                     text=long.p.map(lambda v: f"{v:.0%}" if v >= .08 else ""))
        show_chart(fig, height=60 + 55 * len(FU), barmode="stack", xaxis_tickformat=".0%",
                   legend_title_text="star")
        how_to_read("Each bar splits a hospital's forecast across the five stars (predicted class probabilities). "
                    "Several hospitals split their probability between two adjacent stars. Report those as close "
                    "calls, not a single star.")

        # 3. backtest
        st.divider()
        st.subheader("Accuracy: Time-split backtest (walk-forward validation)")
        how_to_read(f"""
A backtest replays the past to see how well the forecast would have worked. **Time-split** means the model never
sees the future: for each test year, it is trained only on data years before it, then asked to predict that
year's outcome, and the prediction is checked against the star CMS actually published. This is
**walk-forward validation** (expanding-window time-series cross-validation): the training window grows by one year
each round. Unlike a random train/test split, it can't leak future information into training.

The task is framed as **classification**: the target is the published star (1–5) at the next CMS refresh.

| Test year | Trained on data years | Predicts | Checked against |
|---|---|---|---|
""" + "\n".join(f"| {ty} | 2020–{ty - 1 - gap} | star at the next refresh after the {ty} release | "
                f"published star at that refresh |" for ty in STAR_TEST_YEARS) + f"""

**Three methods are compared** on the same hospitals each year:
- **Model**: the forecast model chosen in the sidebar ({[k for k, v in KINDS.items() if v == kind][0].lower()}; features: {fset.lower()}).
- **No change (persistence baseline)**: a naive forecast that assumes every hospital keeps the star it has now.
  This is the baseline to beat, since most hospitals don't move between refreshes.
- **Reconstructed star (rule-based)**: our replication of CMS's own calculation from the measure data
  (z-scores → weighted summary score → k-means clustering), with no learned model on top.

**How to read the scores (evaluation metrics):**
- **Exact % (accuracy)**: share of hospitals whose predicted star matched the published star exactly.
- **Within 1 % (±1 accuracy)**: share that were off by at most one star. Common for ordinal targets like ratings.
- **MAE (mean absolute error, in stars)**: average number of stars the prediction was off by (lower is better).

**Backtest gap / embargo** (sidebar → Settings): consecutive CMS releases share some of the same discharge data, so
a model trained on the year right before the test year could benefit from **temporal leakage** and look better
than it really is. Setting the gap to 1 leaves that year out of training. If accuracy barely drops, the overlap
isn't inflating the results.
""", label="ℹ️ What is a time-split backtest?")
        BT = star_backtest(measures_path, int(min_meas), data_root, pub_cache, fset, kind, gap)
        if BT.empty:
            st.info("Not enough labeled years to backtest with these settings.")
        else:
            c1, c2 = st.columns([3, 2])
            fig = px.line(BT, x="test year", y="exact_%", color="method", markers=True,
                          labels={"exact_%": "accuracy, exact match (%)"})
            with c1:
                show_chart(fig, height=320, xaxis_dtick=1, legend_title_text="")
            summ = (BT.groupby("method")[["exact_%", "within1_%", "mae"]].mean().round(2)
                      .rename(columns={"exact_%": "Exact % (accuracy)", "within1_%": "Within 1 % (±1 accuracy)",
                                       "mae": "MAE (stars)"})
                      .sort_values("Exact % (accuracy)", ascending=False))
            c2.dataframe(summ, **WIDE)
            c2.caption(f"Mean over test years {', '.join(map(str, sorted(BT['test year'].unique())))}. "
                       "Walk-forward: each year is predicted by a model trained only on earlier years"
                       + (f", skipping {gap} year." if gap else "."))

        # 4. what-if
        st.divider()
        st.subheader("Targeting domains to improve star scores")
        if FU.empty:
            st.info("No UR hospital is forecast with these settings.")
        else:
            cl, cr = st.columns([2, 3])
            with cl, box():
                h = st.selectbox("Hospital", list(FU.index), key="wi_h")
                base_row = F[F.facility_id.eq(FU.loc[h, "facility_id"])]
                avail = [g for g in GROUPS if pd.notna(base_row[f"g_{GSHORT[g]}"].iloc[0])]
                st.caption("Move a group's score in national SDs (+0.5 SD ≈ +20 percentile points).")
                shifts = {GSHORT[g]: st.slider(g, -1.0, 1.0, 0.0, 0.1, key=f"wi_{g}") for g in avail}

            base_p = predict_probs(model, used, classes, shift_groups(base_row, {})).iloc[0]
            new_p = predict_probs(model, used, classes, shift_groups(base_row, shifts)).iloc[0]
            cmp = pd.DataFrame({"now": base_p, "what-if": new_p}).rename_axis("star").reset_index()
            with cr:
                e0 = float((base_p * base_p.index).sum())
                e1 = float((new_p * new_p.index).sum())
                m1, m2 = st.columns(2)
                m1.metric("Expected star", f"{e1:.2f}", f"{e1 - e0:+.2f}")
                m2.metric("Most likely star", f"{int(new_p.idxmax())} ★",
                          f"{int(new_p.idxmax() - base_p.idxmax()):+d}" if new_p.idxmax() != base_p.idxmax() else None)
                fig = px.bar(cmp.melt(id_vars="star", var_name="scenario", value_name="p"),
                             x="star", y="p", color="scenario", barmode="group",
                             labels={"p": "probability"}, color_discrete_sequence=["#bdbdbd", "#2166ac"])
                show_chart(fig, height=280, yaxis_tickformat=".0%", legend_title_text="")
                if "summary" in used:
                    st.caption(f"Summary score {base_row.summary.iloc[0]:+.2f} → "
                               f"{shift_groups(base_row, shifts).summary.iloc[0]:+.2f} "
                               "(recomputed with CMS's group weights)")

            # lever heat map for every UR hospital
            lev = {}
            for hh, r in FU.iterrows():
                row = F[F.facility_id.eq(r.facility_id)]
                e_base = (predict_probs(model, used, classes, shift_groups(row, {})).iloc[0] *
                          np.array([int(c) for c in classes])).sum()
                lev[hh] = {}
                for g in GROUPS:
                    s = GSHORT[g]
                    if pd.isna(row[f"g_{s}"].iloc[0]):
                        lev[hh][g] = np.nan
                        continue
                    e = (predict_probs(model, used, classes, shift_groups(row, {s: 0.5})).iloc[0] *
                         np.array([int(c) for c in classes])).sum()
                    lev[hh][g] = e - e_base
            LEV = pd.DataFrame(lev).T
            LEV["biggest lever"] = LEV.idxmax(axis=1)
            st.markdown("**Change in expected star if one group improves by 0.5 SD** (blank = group missing)")
            st.dataframe(LEV.style.format("{:+.2f}", subset=GROUPS, na_rep="")
                            .background_gradient(cmap="Blues", subset=GROUPS, vmin=0),
                         **WIDE)

        # 5. current standing and safety flag
        st.divider()
        st.subheader(f"Where each UR hospital stands in {LAST_YEAR}")
        stand = FU[GROUP_F].rename(columns={f"g_{v}": k for k, v in GSHORT.items()})
        stand.insert(0, "summary", FU.summary)
        stand.insert(0, "reconstructed ★", FU.star.astype(int))
        stand.insert(0, "published ★ now", FU.cur_star.astype(int))
        safe_all = G[G.group.eq("Safety") & G.archive_year.eq(LAST_YEAR)]
        if len(safe_all):
            q25 = safe_all.gscore.quantile(0.25)
            stand["Safety bottom 25%?"] = (FU.g_safe.lt(q25).map({True: "⚠ yes", False: "no"})
                                           .where(FU.g_safe.notna(), "n/a"))
        st.dataframe(stand.style.format("{:+.2f}", subset=["summary"] + GROUPS, na_rep="–")
                        .background_gradient(cmap="RdBu", subset=GROUPS, vmin=-2, vmax=2),
                     **WIDE)
        how_to_read("Group scores are z-scores within the year (0 = national average, + = better). "
                    "The Safety flag marks hospitals in the bottom quarter nationally, which the proposed "
                    f"{FC_YEAR} Safety penalty would cost one star. The penalty itself isn't applied.")

        with st.expander("All forecast hospitals (search and download)"):
            out = F.merge(NAMES, left_on="facility_id", right_index=True, how="left")
            out["facility_name"] = out.facility_name.str.title()
            show = ["facility_name", "state", "facility_id", "cur_star", "star", "pred_star", "exp_star"] + \
                   [f"p{int(k)}" for k in classes]
            out = out[show].rename(columns={
                "facility_name": "Facility name", "state": "State", "facility_id": "Facility ID",
                "cur_star": "published ★ now", "star": "reconstructed ★", "pred_star": "forecast ★",
                "exp_star": "expected ★", **{f"p{int(k)}": f"P({int(k)}★)" for k in classes}})
            f1, f2 = st.columns([1, 2])
            states = f1.multiselect("State", sorted(out.State.dropna().unique()), key="all_state")
            q = f2.text_input("Search by facility name or ID", key="all_q")
            if states:
                out = out[out.State.isin(states)]
            if q:
                out = out[out["Facility name"].str.contains(q, case=False, na=False, regex=False)
                          | out["Facility ID"].str.contains(q, regex=False)]
            st.dataframe(out.style.format({"expected ★": "{:.2f}", "published ★ now": "{:.0f}",
                                           "reconstructed ★": "{:.0f}", "forecast ★": "{:.0f}",
                                           **{f"P({int(k)}★)": "{:.0%}" for k in classes}}, na_rep="–"),
                         **WIDE, hide_index=True)
            st.caption(f"{len(out):,} hospital{'' if len(out) == 1 else 's'} shown.")
            st.download_button("Download CSV", out.to_csv(index=False).encode(),
                               f"star_forecast_{FC_YEAR}.csv", "text/csv")


# ---------------------------------- Groups ---------------------------------------
ALL_UR = "All UR hospitals"
for tab, group in zip(tabs[2:7], GROUPS):
    with tab:
        # page-level filter: controls every chart and table on this page
        with box():
            fc1, fc2 = st.columns([4, 1])
            hosp = fc1.radio("Hospital", [ALL_UR] + list(UR.values()),
                             horizontal=True, key=f"h_{group}")
            fc2.metric("Weight in summary score", f"{WEIGHTS[group]:.0%}")
        sel = list(UR) if hosp == ALL_UR else [k for k, v in UR.items() if v == hosp]
        who = "UR hospitals" if hosp == ALL_UR else hosp
        hist, gval, gfc = group_score_forecast(measures_path, data_root, int(min_meas), group)

        # 1. group score trend + forecast
        st.subheader(f"{group} group score: {who} vs national")
        hu = hist[hist.facility_id.isin(sel)].assign(hospital=lambda d: d.facility_id.map(UR))
        if hu.empty:
            st.info(f"{'No UR hospital has' if hosp == ALL_UR else hosp + ' has no'} {group} group score "
                    f"(needs {min_meas}+ measures).")
        else:
            fig = px.line(hu, x="archive_year", y="gscore", color="hospital", markers=True,
                          color_discrete_map=UR_COLORS,
                          labels={"gscore": "group score (z, + = better)", "archive_year": "data year"})
            fu = gfc[gfc.facility_id.isin(sel)].assign(hospital=lambda d: d.facility_id.map(UR))
            for _, r in fu.iterrows():
                fig.add_trace(go.Scatter(x=[LAST_YEAR, FC_YEAR], y=[r.current, r.forecast], mode="lines+markers",
                                         line=dict(dash="dot", color=UR_COLORS[r.hospital]),
                                         marker=dict(symbol="circle-open", size=9), showlegend=False,
                                         hovertemplate=f"{r.hospital} {FC_YEAR} forecast: %{{y:.2f}}<extra></extra>"))
            fig.add_hline(y=0, line_dash="dash", line_color="grey", annotation_text="national average")
            show_chart(fig, height=360, xaxis_dtick=1, legend_title_text="")
            if not gval.empty:
                a, b = gval["model MAE"].mean(), gval["no-change MAE"].mean()
                st.caption(f"Dotted = {FC_YEAR} forecast. Backtest MAE: model {a:.2f} SD vs "
                           f"no change (persistence baseline) {b:.2f} SD.")
            else:
                st.caption(f"Dotted = {FC_YEAR} forecast. Too few year-to-year pairs to backtest this group.")
            how_to_read("The group score is a z-score within each year: 0 = national average, + = better. "
                        "The dotted segment is next year's forecast, from this year's score and its 1-year change "
                        "(linear regression). Backtest MAE (mean absolute error) is averaged over target years "
                        + (", ".join(map(str, gval["target year"])) if not gval.empty else "–")
                        + ", each predicted by a model trained only on earlier years (walk-forward validation).")

        # 2. measure-level forecasts
        MF = measure_forecast(measures_path, data_root, int(min_meas), group)
        if MF is None or MF["fc"].empty:
            st.info(f"No {group} measures with {LAST_YEAR} data and enough history to forecast.")
            continue
        fc, val, nat, hb = MF["fc"], MF["val"], MF["nat"], MF["higher_better"]
        meas = sorted(fc.measure.unique())

        st.divider()
        st.subheader(f"Measure forecasts, {LAST_YEAR} → {FC_YEAR}: "
                     + ("UR hospitals (average)" if hosp == ALL_UR else hosp))
        perf = val.groupby("measure")[["model MAE", "no-change MAE"]].mean() if not val.empty else \
            pd.DataFrame(columns=["model MAE", "no-change MAE"])
        ny = (fc.merge(NAMES[["state"]], left_on="facility_id", right_index=True)
                .query("state == 'NY'").groupby("measure").current.median())

        fu = fc[fc.facility_id.isin(sel)].assign(hospital=lambda d: d.facility_id.map(UR))
        if fu.empty:
            st.info(f"{hosp} has no {group} measures to forecast.")
        else:
            T = fu.groupby("measure")[["current", "forecast"]].mean()
            T["change"] = T.forecast - T.current
            hb_T = hb.reindex(T.index).fillna(group == PE).astype(bool)
            T["better when"] = hb_T.map({True: "higher", False: "lower"})
            better = better_change(T.change, hb_T)
            T["change (+ = better)"] = better
            noise = perf["model MAE"].reindex(T.index).fillna(np.inf).to_numpy(float)
            T["outlook"] = np.select([better > noise, -better > noise],
                                     ["improving", "worsening"], "holding steady")
            T["NY median"] = ny.reindex(T.index)
            T["national mean"] = nat.loc[LAST_YEAR].reindex(T.index)
            T = T.join(perf.rename(columns={"model MAE": "test MAE"}))
            order = ["current", "forecast", "change (+ = better)", "outlook", "better when", "change",
                     "NY median", "national mean", "test MAE", "no-change MAE"]
            if hosp == ALL_UR:
                T["UR hospitals"] = fu.groupby("measure").size()
                order = ["UR hospitals"] + order
            T = T[order]
            T.index = [mlabel(m, 60) for m in T.index]
            num = [c for c in T.columns if c not in ("better when", "outlook", "UR hospitals")]
            st.dataframe(T.style.format("{:.2f}", subset=num, na_rep="–")
                            .map(lambda v: {"improving": "color:#2166ac;font-weight:600",
                                            "worsening": "color:#b2182b;font-weight:600"}.get(v, ""),
                                 subset=["outlook"])
                            .map(lambda v: "" if pd.isna(v) else
                                 ("color:#2166ac" if v > 0 else "color:#b2182b" if v < 0 else ""),
                                 subset=["change (+ = better)"]),
                         **WIDE)
            how_to_read("- **change (+ = better)** flips the raw change for lower-is-better measures, so a falling "
                        "death or readmission rate shows as positive. **change** is the raw forecast minus current.\n"
                        "- **Outlook** only calls a change improving or worsening when it is bigger than the "
                        "measure's backtest error (**test MAE**, mean absolute error). Smaller changes are within "
                        "the model's noise.\n"
                        "- **no-change MAE** is the persistence baseline's error, for comparison.\n"
                        "- National level shifts aren't forecast: the model predicts each hospital's gap to the "
                        "national mean.")

        # 3. measure history chart
        st.divider()
        st.subheader(f"Measure history: {who} vs national")
        m = st.selectbox("Measure", meas, format_func=mlabel, key=f"m_{group}")
        hm = MF["hist"]
        hm = hm[hm.measure.eq(m) & hm.facility_id.isin(sel)].assign(hospital=lambda d: d.facility_id.map(UR))
        fig = px.line(hm, x="archive_year", y="score", color="hospital", markers=True,
                      color_discrete_map=UR_COLORS, labels={"archive_year": "data year"})
        fig.add_trace(go.Scatter(x=nat.index, y=nat[m], name="national mean", mode="lines",
                                 line=dict(color="grey", dash="dash")))
        for _, r in fc[fc.measure.eq(m) & fc.facility_id.isin(sel)].iterrows():
            hn = UR[r.facility_id]
            fig.add_trace(go.Scatter(x=[LAST_YEAR, FC_YEAR], y=[r.current, r.forecast], mode="lines+markers",
                                     line=dict(dash="dot", color=UR_COLORS[hn]),
                                     marker=dict(symbol="circle-open", size=9), showlegend=False,
                                     hovertemplate=f"{hn} {FC_YEAR} forecast: %{{y:.2f}}<extra></extra>"))
        show_chart(fig, height=360, xaxis_dtick=1, legend_title_text="",
                   yaxis_title=f"{m} ({'higher' if hb.get(m, True) else 'lower'} is better)")

        with st.expander("Backtest by measure and year"):
            if val.empty:
                st.write("Not enough history to backtest.")
            else:
                st.dataframe(val.round(3), **WIDE, hide_index=True)
                st.caption("Walk-forward validation: each target year is predicted by a model trained only on "
                           "earlier year-pairs. No-change MAE is the persistence baseline. "
                           "Bias = mean error, actual − forecast (positive means the model under-predicts).")


# ---------------------------------- Methods --------------------------------------
with tabs[-1]:
    p1, p2 = st.columns(2)
    with p1:
        st.subheader("Pipeline")
        st.markdown(f"""
1. **Measures:** `{Path(measures_path).name}`, one row per hospital × year × measure, one CMS release per year
   ({', '.join(f'{y}: {d}' for y, d in REL.items())}). PSI-04 counts toward Mortality, as CMS does. Hybrid_HWM is included in Mortality for the years CMS's own Mortality group has 8 measures (2026), as in `notebooks/overall_star.ipynb`. This is what makes St. James eligible.
2. **Standardize:** z-score each measure across hospitals within each year, flipped so higher = better.
   Patient experience measures and {', '.join(sorted(HIGHER_BETTER))} are higher-is-better; every other
   measure (death, readmission and infection rates, ED times) is lower-is-better.
3. **Group score:** the mean z of the group's measures (needs ≥ {min_meas} measures), re-standardized within year.
4. **Summary score:** weighted average of the groups present: Mortality, Safety, Readmission and
   Patient experience 22% each, Timely & effective care 12%, rescaled when a group is missing.
5. **Eligibility:** ≥ 3 groups including Mortality or Safety. Peer groups are the number of groups (3, 4, 5).
6. **Stars:** k-means (5 clusters) on the summary score within year × peer group, tails trimmed at 0.125%,
   seeded at the quintile medians.
7. **Overall forecast:** classification; target = the published star at the first CMS refresh after the data
   release. Trained on data years 2020+, then applied to {LAST_YEAR}. Validated with walk-forward backtests.
8. **Group forecasts:** next-year group score from this year's score and its 1-year change (linear regression).
   For each measure: the next-year gap to the national mean, from this year's gaps on every measure in the
   group plus log volume (linear regression, missing values filled with the median). This is the same method as the
   Patient experience notebook. Whether a forecast counts as improving or worsening follows the measure's
   direction from step 2.
""")
    with p2:
        st.subheader("Known limitations")
        st.markdown(f"""
- **Safety:** HAI measures are missing for releases 2021-01 through 2026-05, so Safety is absent in 2021–2025 and the
  star models drop it (present in < 50% of training rows). The Safety tab only has the years where it exists.
- **2022 release:** lacks MORT_30_PN, PSI_04 and PSI_90, which knocks some hospitals out of eligibility that year.
- **The rebuild is approximate:** it matches the published star about 55% of the time, so the model uses the current
  published star as an input, alongside the rebuilt scores.
- **Overlapping windows:** consecutive years share data. The gap-1 backtest checks for temporal leakage.
- **Patient experience:** CMS retired 2 of the 8 HCAHPS measures in 2026, so only the 6 remaining are forecast.
- **Cutoffs and national levels** are assumed to stay where they are in {LAST_YEAR}. The proposed {FC_YEAR} Safety
  penalty is flagged, not applied.
""")

    st.divider()
    st.subheader("Data checks")
    c1, c2 = st.columns(2)
    elig = H[H.eligible].groupby(["archive_year", "peer_group"]).size().unstack(fill_value=0)
    elig.columns = [f"{int(c)} groups" for c in elig.columns]
    elig["eligible"] = elig.sum(axis=1)
    c1.markdown("**Eligible hospitals by peer group**")
    c1.dataframe(elig, **WIDE)
    cov = S.groupby(["group", "archive_year"]).measure.nunique().unstack(fill_value=0)
    c2.markdown("**Star measures with data, by group and year**")
    c2.dataframe(cov, **WIDE)

    if MT is not None:
        st.markdown("**Reconstructed star vs the published star at the next refresh**")
        st.dataframe(MT[1], **WIDE, hide_index=True)

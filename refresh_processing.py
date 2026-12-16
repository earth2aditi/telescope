"""Formatting for the quarterly CMS refresh: turns five CMS files into the dashboard's measure table.

Used by cms_data_refresh.py. The output has the same columns, group names and measure names as
data/processed/all_groups_long_with_hwm.parquet, so app/app.py can swap it in for the latest year.
Only measures the star models use are kept. See data/README.md for the mapping.
"""
import pandas as pd
from datetime import date

OUT_COLS = ["group", "facility_id", "facility_name", "state", "archive_year", "measure", "score", "volume", "end_date"]

TE = "Timely & effective care"
PE = "Patient experience"

# CMS measure ID -> (group, measure name in the dashboard), for each CMS file except HCAHPS.
# REQUIRED measures must be present with real scores, or the refresh stops.
REQUIRED = {
    "Timely_Effective_Care": {m: (TE, m) for m in ["IMM_3", "OP_18B", "OP_22", "OP_23", "OP_29", "SEP_1"]},
    "Complications_Deaths": {
        **{m: ("Mortality", m) for m in ["MORT_30_AMI", "MORT_30_CABG", "MORT_30_COPD", "MORT_30_HF",
                                         "MORT_30_PN", "MORT_30_STK", "Hybrid_HWM"]},
        "PSI_90": ("Safety", "PSI_90"),
        "COMP_HIP_KNEE": ("Safety", "COMP_HIP_KNEE"),
    },
    "Healthcare_Associated_Infections": {f"HAI_{i}_SIR": ("Safety", f"HAI_{i}_SIR") for i in range(1, 7)},
    "Unplanned_Hospital_Visits": {
        "READM_30_AMI": ("Readmission", "Heart attack"),
        "READM_30_CABG": ("Readmission", "Bypass surgery"),
        "READM_30_COPD": ("Readmission", "COPD"),
        "READM_30_HF": ("Readmission", "Heart failure"),
        "READM_30_HIP_KNEE": ("Readmission", "Hip/knee replacement"),
        "READM_30_PN": ("Readmission", "Pneumonia"),
    },
}
# Kept when CMS publishes them, but their absence is fine: CMS has retired these, or may have.
# PSI_04 is stored under Safety, as in the rest of the project; the app moves it to Mortality.
OPTIONAL = {
    "Timely_Effective_Care": {m: (TE, m) for m in ["ED_2B", "OP_2", "OP_3B", "OP_8", "OP_10", "OP_13", "OP_33", "PC_01"]},
    "Complications_Deaths": {"PSI_04": ("Safety", "PSI_04")},
}

# Patient experience: dashboard measure -> the HCAHPS linear scores averaged to make it (all must be present).
# CMS dropped the Quietness linear score in late 2026, so Cleanliness now stands alone under its own name.
HCAHPS = {
    "Nurse communication": ["H_COMP_1_LINEAR_SCORE"],
    "Doctor communication": ["H_COMP_2_LINEAR_SCORE"],
    "Communication about medicines": ["H_COMP_5_LINEAR_SCORE"],
    "Discharge information": ["H_COMP_6_LINEAR_SCORE"],
    "Cleanliness": ["H_CLEAN_LINEAR_SCORE"],
    "Overall rating & recommend": ["H_HSP_RATING_LINEAR_SCORE", "H_RECMND_LINEAR_SCORE"],
}

# Column holding the number of cases. Used if the file has it, blank otherwise.
# Left out for Mortality and Safety, where the historical table has no volume either.
VOLUME_COL = {"Timely_Effective_Care": "Sample", "Unplanned_Hospital_Visits": "Denominator"}

MIN_HOSPITALS = 3000        # hospitals expected in the whole file (about 4,800 in 2026)
MIN_SCORED = 200            # hospitals with a score expected for every required measure


def _need(df, cols, name):
    """Stop with a clear message if CMS renamed or removed a column."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: CMS file is missing column(s) {missing}. Found: {list(df.columns)}")


def _num(s):
    """Numbers from CMS text. 'Not Available' and similar become NaN; '1,234' becomes 1234."""
    return pd.to_numeric(s.astype("string").str.replace(",", "", regex=False).str.strip(), errors="coerce").astype(float)


def _ids(s):
    """Facility IDs as six-character text."""
    return s.astype(str).str.strip().str.zfill(6)


def format_measures(name, df):
    """Put one non-HCAHPS CMS file into the dashboard's format, keeping only star measures."""
    _need(df, ["Facility ID", "Facility Name", "State", "Measure ID", "Score", "End Date"], name)
    wanted = {**REQUIRED[name], **OPTIONAL.get(name, {})}
    by_upper = {k.upper(): v for k, v in wanted.items()}   # CMS has changed letter case before (OP_18b / OP_18B)
    key = df["Measure ID"].astype(str).str.strip().str.upper()
    keep = key.isin(list(by_upper))
    d, key = df[keep], key[keep]
    vol = VOLUME_COL.get(name)
    return pd.DataFrame({
        "group": key.map(lambda k: by_upper[k][0]),
        "facility_id": _ids(d["Facility ID"]),
        "facility_name": d["Facility Name"],
        "state": d["State"],
        "measure": key.map(lambda k: by_upper[k][1]),
        "score": _num(d["Score"]),
        "volume": _num(d[vol]) if vol in d.columns else float("nan"),
        "end_date": pd.to_datetime(d["End Date"], format="%m/%d/%Y", errors="coerce"),
    })


def format_hcahps(df):
    """Patient experience from the HCAHPS linear mean scores, the ones CMS uses for the star rating."""
    _need(df, ["Facility ID", "Facility Name", "State", "HCAHPS Measure ID", "HCAHPS Linear Mean Value",
               "Number of Completed Surveys", "End Date"], "Patient_Experience")
    item_to_measure = {i: m for m, items in HCAHPS.items() for i in items}
    item = df["HCAHPS Measure ID"].astype(str).str.strip().str.upper()
    keep = item.isin(list(item_to_measure))
    d = pd.DataFrame({
        "facility_id": _ids(df.loc[keep, "Facility ID"]),
        "facility_name": df.loc[keep, "Facility Name"],
        "state": df.loc[keep, "State"],
        "measure": item[keep].map(item_to_measure),
        "value": _num(df.loc[keep, "HCAHPS Linear Mean Value"]),
        "volume": _num(df.loc[keep, "Number of Completed Surveys"]),
        "end_date": pd.to_datetime(df.loc[keep, "End Date"], format="%m/%d/%Y", errors="coerce"),
    })
    out = (d.groupby(["facility_id", "measure"], as_index=False)
             .agg(facility_name=("facility_name", "first"), state=("state", "first"), score=("value", "mean"),
                  n_items=("value", "count"), volume=("volume", "first"), end_date=("end_date", "first")))
    # an average of two questions needs both of them
    out.loc[out.n_items < out.measure.map(lambda m: len(HCAHPS[m])), "score"] = float("nan")
    return out.assign(group=PE)


def validate(df):
    """Raise ValueError listing every problem, so a change at CMS can't reach the dashboard unnoticed."""
    problems = []
    n = df.facility_id.nunique()
    if n < MIN_HOSPITALS:
        problems.append(f"only {n} hospitals (expected at least {MIN_HOSPITALS})")
    expected = [v for measures in REQUIRED.values() for v in measures.values()] + [(PE, m) for m in HCAHPS]
    scored = df.groupby(["group", "measure"]).score.count()
    for g, m in expected:
        k = int(scored.get((g, m), 0))
        if k < MIN_SCORED:
            problems.append(f"{g} / {m}: {k} hospitals with a score (expected at least {MIN_SCORED})")
    pe = df[df.group.eq(PE)]
    if not pe.score.dropna().between(0, 100).all():
        problems.append("Patient experience scores outside 0-100")
    if not pe.volume.notna().any():
        problems.append("Patient experience has no survey counts")
    dup = int(df.duplicated(["facility_id", "group", "measure"]).sum())
    if dup:
        problems.append(f"{dup} duplicate hospital-measure rows")
    if problems:
        raise ValueError("Refresh stopped, nothing was saved:\n  - " + "\n  - ".join(problems))


def format_and_merge(dfs):
    """Combine the five CMS files into one checked table, one row per hospital and measure.

    dfs maps each dataset name in cms_data_refresh.DATASETS to its DataFrame. archive_year is the year
    the job ran; the app relabels it to the data year it replaces.
    """
    parts = [format_measures(name, dfs[name]) for name in REQUIRED] + [format_hcahps(dfs["Patient_Experience"])]
    full_df = pd.concat([p.assign(archive_year=date.today().year)[OUT_COLS] for p in parts], ignore_index=True)
    validate(full_df)
    return full_df

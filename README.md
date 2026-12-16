# TELESCOPE: forecasting CMS Hospital Star Ratings for UR Medicine

TELESCOPE rebuilds the CMS Overall Hospital Quality Star Rating from public data, forecasts each
hospital's star at the next CMS refresh, and shows which measure groups are holding a hospital back.
All U.S. hospitals with enough data train the models. The results focus on six UR Medicine hospitals:
Strong Memorial, Highland, F.F. Thompson, Noyes, Jones Memorial and St. James.

Data science capstone (DSCC 483), University of Rochester, with the UR Medicine Quality Institute.
**Team:** Jingyao Wang Wu, Aditi Jasapara, Kalind Adhikari, Lucas Eidson.

## Run the dashboard

The processed data is in the repo, so a fresh clone runs without downloading anything from CMS.

```bash
git clone https://github.com/earth2aditi/telescope.git
cd telescope
pip install -r app/requirements.txt
streamlit run app/app.py
```

There are two requirements files: `app/requirements.txt` is for the dashboard, and the top-level
`requirements.txt` is only for the CMS refresh job.

| Tab | What it shows |
|---|---|
| Hospital snapshot | Any U.S. hospital in any year: measures better or worse than national, and trends |
| Star forecast | Forecast stars for the UR hospitals, backtest accuracy, what-if sliders, and a table of all hospitals |
| Mortality, Safety, Readmission, Patient experience, Timely & effective care | Group score trends and measure-level forecasts |
| Methods & data checks | Pipeline steps, limitations and coverage tables |

## Results

**Forecast for the mid-2027 refresh**, from the 2026-08-13 release and the dashboard's default model:

| Hospital | CMS ID | Star now | Forecast | Probability of forecast star | Next most likely |
|---|---|---|---|---|---|
| Strong | 330285 | 3 | 3 | 49% | 2★ (42%) |
| Highland | 330164 | 3 | 3 | 55% | 4★ (32%) |
| F.F. Thompson | 330074 | 2 | 2 | 52% | 3★ (40%) |
| Noyes | 330238 | 3 | 3 | 50% | 2★ (41%) |
| Jones | 330096 | 4 | 5 | 79% | 4★ (21%) |
| St. James | 330151 | 3 | 4 | 61% | 3★ (29%) |

Strong, F.F. Thompson and Noyes are close calls between two stars, so report the probabilities along
with the star.

**Accuracy**, over 10,083 hospital-years (data years 2022–2025, each predicted by a model trained only on earlier years):

| Method | Exact star | Within one star |
|---|---|---|
| Forecast model | 61.0% | 98.2% |
| Reconstructed star (CMS rules, no model) | 56.4% | 96.8% |
| No change (hospital keeps its current star) | 52.6% | 95.2% |

Year-by-year numbers are in `data/processed/star_model_backtest.csv`.

## How it works

1. **Collect.** One CMS release per year, 2019–2026, in one row per hospital, year and measure.
2. **Standardize.** Each measure becomes a z-score within its year, flipped so higher is always better.
3. **Score groups.** Average the z-scores in each group (at least 3 measures), then re-standardize.
4. **Summarize.** Weighted average of the groups: 22% each for Mortality, Safety, Readmission and Patient
   experience, and 12% for Timely & effective care. Weights are rescaled when a group is missing.
5. **Assign stars.** A hospital needs at least 3 groups, including Mortality or Safety. K-means with five
   clusters runs separately for hospitals with 3, 4 and 5 groups.
6. **Forecast.** Multinomial logistic regression predicts the star CMS publishes at the next refresh, from
   the summary score and the current star. It trains on data years 2020 onward.

The dashboard can also use the individual group scores or gradient-boosted trees; choose them in the
sidebar. Group and measure forecasts use linear regression and are compared with a "no change" baseline.

## Repository layout

```text
telescope/
├── app/
│   ├── app.py                          Streamlit dashboard
│   └── requirements.txt                Dashboard packages
├── notebooks/
│   ├── patient_experience_hcahps.ipynb HCAHPS cleaning, checks and figures
│   └── overall_star.ipynb              Star reconstruction, forecast model and backtests
├── scripts/merge.py                    Combines the five measure groups into one table
├── data/
│   ├── README.md                       Data dictionary
│   ├── processed/                      Tables the dashboard and notebooks read
│   └── refresh_data/                   Output of the quarterly refresh job
├── reports/figures/                    Figures and small tables for the report and slides
├── cms_data_refresh.py                 Downloads current CMS data and commits it to the repo
├── refresh_processing.py               Formatting used by cms_data_refresh.py
├── requirements.txt                    Refresh job packages
└── .github/workflows/refresh-data.yml  Schedule for the refresh job
```

`config/`, `src/star/` and `tests/` are empty placeholders.

## Rebuild the data

You only need this to regenerate `data/processed/`. Run the steps in order:

1. Put the CMS annual archives, `hospitals_annual_2019.zip` to `hospitals_annual_2026.zip`, in `data/raw/`.
   Leave them zipped. Git ignores this folder.
2. Run `notebooks/patient_experience_hcahps.ipynb`. It writes the `pe_*.parquet` tables and the `pe_fig*` figures.
3. Put the other groups' cleaned tables in `data/interim/`: `Timely&effectiveCare.csv`, `readm_long.parquet`
   and `mortality_safety_wide.csv`. **The code that makes these three files is not in this repo.**
4. Run `python scripts/merge.py`. It writes `all_groups_long.parquet`.
5. Run `notebooks/overall_star.ipynb`. It adds the Hybrid_HWM mortality measure and writes
   `all_groups_long_with_hwm.parquet` and the `star_*` tables.

The notebooks also need `jupyter`. Run them from inside `notebooks/`, because their paths are relative.
The dashboard reads `published_stars.parquet`, and rebuilds it from the zips if you delete it.

## Quarterly CMS refresh

`.github/workflows/refresh-data.yml` runs `cms_data_refresh.py` at 06:00 UTC on the 1st of January, April, July and
October. To run it by hand, open **Actions → Quarterly CMS Data Refresh → Run workflow**. It downloads five
current CMS files, converts them to the dashboard's format, checks them, and commits
`data/refresh_data/dashboard_refresh_YYYY_MM_DD.parquet` to `main`. If CMS has removed a measure or renamed a column,
the job fails with a message and saves nothing.

To test without committing:

```bash
pip install -r requirements.txt
python cms_data_refresh.py --dry-run
```

**In the dashboard**, a "2026 data" choice appears in the sidebar once a refresh file exists. It opens on the 2026-08-13
release, so the results above don't change on their own. Compare the two before changing `USE_REFRESH_BY_DEFAULT` in
`app/app.py`.

**When CMS publishes new stars** (expected mid-2027), add the new release and refresh dates to `REL` and `REFRESH` in
`app/app.py` and rebuild the data. Until then the dashboard ignores refresh files dated 2027-04-15 or later, because
they could come after the stars being forecast.

## Limitations

- **Safety is mostly missing from training.** Infection measures are absent from our 2021–2025 data, so the forecast
  models that use group scores leave Safety out.
- **The star reconstruction is approximate.** It matches the star published at the next refresh 46–59% of the time,
  depending on the year. That is why the model also uses the current star.
- **Years overlap.** Some CMS measures cover up to three years, so neighboring releases share patients. Skipping a
  year between training and test data changes exact accuracy by less than one point (`star_groups_backtest.csv`).
- **The archive year is not the period of care.** For example, the 2026 patient experience scores cover October 2024
  to September 2025. The 2021 scores cover only July to December 2020.
- **Patient experience changed in 2026.** CMS retired two of the eight measures, Staff responsiveness and Care
  transition.
- **Refreshed data is not fully comparable with earlier years.** CMS no longer publishes a Quietness score, so refreshes use
  Cleanliness alone. Infection scores also shifted: the average C. diff ratio went from 0.35 to 0.70 between the August
  and December 2026 data.
- **The 2027 forecast assumes CMS's method stays the same.** The proposed Safety penalty is flagged in the dashboard
  but not applied.
- **Two 2027 forecast files exist.** `star_forecast_2027.parquet` uses the default model above.
  `star_forecast_2027_groups.parquet` uses gradient-boosted trees on the group scores and differs for Highland (4),
  F.F. Thompson (3) and Noyes (2).

## Data source

[CMS Provider Data Catalog](https://data.cms.gov/provider-data/). The data is public and reported by hospital, with no
patient-level records. This project is not affiliated with or endorsed by CMS.

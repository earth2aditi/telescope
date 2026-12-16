# Data dictionary

| Folder | Contents | In git? |
|---|---|---|
| `raw/` | CMS annual archives, `hospitals_annual_YYYY.zip` | No |
| `interim/` | Cleaned tables from each measure group, and the dashboard's scratch cache | No |
| `processed/` | Final tables read by the dashboard and notebooks | Yes |
| `refresh_data/` | Output of the quarterly refresh job | Yes |

## Conventions

- `facility_id` is the six-character CMS ID. Keep it as text, because some IDs start with zero.
- `archive_year` is the year of the CMS release, not the period of care. Use `start_date` and `end_date` for the period.
- Missing scores are blank, never 0.
- Group scores and `summary` are in standard deviations from the national mean. Higher is always better.
- Raw `score` values keep CMS's direction: lower is better for death, readmission and infection rates.

One release represents each year:

| Year | Release | Year | Release |
|---|---|---|---|
| 2019 | 2019-10-31 | 2023 | 2023-11-06 |
| 2020 | 2020-10-16 | 2024 | 2024-10-30 |
| 2021 | 2021-10-27 | 2025 | 2025-11-26 |
| 2022 | 2022-10-06 | 2026 | 2026-08-13 |

Mortality and Safety come from `mortality_safety_wide.csv`, which uses its own release labels. `scripts/merge.py` picks the
closest one per year. The 2020 label is 2020-05-01, months earlier than the other groups.

## Files in `processed/`

| File | One row per | Made by |
|---|---|---|
| `all_groups_long.parquet` | Hospital, year, measure | `scripts/merge.py` |
| `all_groups_long_with_hwm.parquet` | Same, plus Hybrid_HWM for 2026. **Main dashboard input** | `overall_star.ipynb`, cell 1b |
| `published_stars.parquet` | Hospital and CMS release (32 releases) | `app/app.py`, if missing |
| `pe_long.parquet` | Hospital, year, HCAHPS question | `patient_experience_hcahps.ipynb` |
| `pe_star.parquet` | Hospital, year, patient experience star measure | `patient_experience_hcahps.ipynb` |
| `pe_star_rating_raw.parquet` | Hospital, year, HCAHPS star row, as published | `patient_experience_hcahps.ipynb` |
| `star_reconstructed.parquet` | Eligible hospital and year | `overall_star.ipynb`, cell 4 |
| `star_validation.csv` | Data year and comparison release | `overall_star.ipynb`, cell 6 |
| `star_model_backtest.csv` | Test year and method | `overall_star.ipynb`, cell 7 |
| `star_forecast_2027.parquet` | Hospital, default model | `overall_star.ipynb`, cell 8 |
| `star_groups_backtest.csv` | Gap, test year and method | `overall_star.ipynb`, cell 11 |
| `star_forecast_2027_groups.parquet` | Hospital, gradient-boosted group model | `overall_star.ipynb`, cell 12 |
| `star_whatif_ur.csv` | UR hospital | `overall_star.ipynb`, cell 13 |

Cell numbers are the ones in the comment at the top of each notebook cell.

### Columns: `all_groups_long*.parquet`

| Column | Meaning |
|---|---|
| `group` | Mortality, Safety, Readmission, Patient experience, or Timely & effective care |
| `facility_id`, `facility_name`, `state` | Hospital |
| `archive_year` | Release year |
| `measure` | CMS measure ID, or a plain name for Readmission and Patient experience |
| `score` | Published value. Stored as text in the `_with_hwm` file; convert with `pd.to_numeric` |
| `volume` | Cases or completed surveys. Blank for Mortality and Safety |
| `end_date` | End of the measurement period. Blank for Mortality and Safety |

`PSI_04` is stored under Safety. The notebook and dashboard move it to Mortality, as CMS does.

### Columns: `pe_long.parquet` and `pe_star.parquet`

| Column | Meaning |
|---|---|
| `hcahps_measure_id`, `item_name` | HCAHPS question (`pe_long` only) |
| `star_measure` | Star Rating measure. Two of the eight average a pair of questions |
| `linear_score` / `score` | Linear mean score, 0–100. `score` is blank unless every question in the pair has a value |
| `n_items` | Questions with a score (`pe_star` only) |
| `n_surveys`, `response_rate` | Completed surveys and response rate (%) |
| `value_status` | `reported` or `not_available` (`pe_long` only) |
| `survey_footnote` | CMS footnote codes (`pe_long` only) |
| `missing_reason` | Why there is no score, such as `<100 surveys`. Empty when scored |
| `start_date`, `end_date`, `period_months` | Survey period |

In this data, CMS publishes linear scores only for hospitals with at least 100 completed surveys.

### Columns: star tables

| Column | Meaning |
|---|---|
| `summary` | Weighted summary score |
| `n_groups`, `peer_group` | Number of groups scored (3, 4 or 5) |
| `wsum`, `wtot` | Weighted sum and total weight; `summary` = `wsum` / `wtot` |
| `has_ms`, `eligible` | Has Mortality or Safety; qualifies for a star |
| `star` | Our reconstructed star |
| `cur_star` | Star CMS had published at the data release |
| `next_star` | Star at the next refresh. Blank for 2026, which is what we forecast |
| `pred_star`, `exp_star` | Most likely star, and the probability-weighted average star |
| `p1_%` … `p5_%` | Forecast probability of each star |
| `safety_bottom_q` | In the bottom quarter on Safety in 2026 |
| `g_mort`, `g_safe`, `g_readm`, `g_pe`, `g_te` | Group scores |
| `d_mort`, `d_safe`, `d_readm`, `d_pe`, `d_te` | Change in group score since the previous year |
| `pub_star`, `release` | Published star and its release date (`published_stars.parquet`) |

In the backtest files, `exact_%` is the share of exact matches, `within1_%` is the share within one star, and `mae` is the
average error in stars. `gap` is the number of years skipped between training and test data. In `star_whatif_ur.csv`, each
group column is the change in expected star if that group improves by 0.5 standard deviations.

## `refresh_data/dashboard_refresh_YYYY_MM_DD.parquet`

Same columns, group names and measure names as `all_groups_long_with_hwm.parquet`, for one release. `archive_year` is the
year the job ran; the dashboard relabels it to the data year it replaces. `refresh_processing.py` makes these changes:

| CMS file | Change |
|---|---|
| Readmission | `READM_30_AMI` → Heart attack, `_CABG` → Bypass surgery, `_COPD` → COPD, `_HF` → Heart failure, `_HIP_KNEE` → Hip/knee replacement, `_PN` → Pneumonia |
| Complications & Deaths | `PSI_90` and `COMP_HIP_KNEE` go to Safety; the death measures go to Mortality |
| Infections | Only the `_SIR` scores are kept |
| Timely & effective care | Only star measures are kept, with IDs in capitals (`OP_18b` → `OP_18B`) |
| HCAHPS | Linear mean scores, with Overall rating and Recommend averaged |

Differences from the August 2026 data:

- **Cleanliness** replaces Cleanliness & quietness, because CMS dropped the Quietness linear score. For trends and forecasts
  of this measure, the dashboard uses Cleanliness alone in earlier years too (from `pe_long.parquet`). Past group scores
  and stars still use the pair.
- **`PSI_04` and `OP_10`** are no longer in the CMS files. `ISCMR` is a different measure and is not used in place of `PSI_04`.
- **Not included:** HCAHPS `H_COMP_3` (listed again after being retired), `H_COMP_8`, `H_COMP_9` and `H_SYMP`, and
  `Hybrid_HWR`. None of them is in the dashboard's 2026 data.

`cleaned_refresh_2026_12_03.parquet` is from an earlier version of the job, in a different format. The dashboard ignores it.

## Figures without code in this repo

The notebooks here produce `pe_fig*`, `pe_ur_scores_by_year.csv` and `star_fig1_forecast_2027.png`. These figures in
`reports/figures/` came from modeling work that has not been committed: `pe_fit_overall_rating.png`,
`pe_forecast_fit_scatter.png`, `pe_forecast_r2_by_measure.png`, `pe_r2_by_measure.png`, `pe_trends_ur.png` and
`pe_ur_star_distance.png`.

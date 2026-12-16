"""Combine the five measure groups into one long table: data/processed/all_groups_long.parquet

Inputs (run from anywhere; paths are resolved from the repo root):
  data/processed/pe_star.parquet              Patient experience (notebooks/patient_experience_hcahps.ipynb)
  data/interim/Timely&effectiveCare.csv       Timely & effective care
  data/interim/readm_long.parquet             Readmission
  data/interim/mortality_safety_wide.csv      Mortality + Safety

The three data/interim files are not in git, and the code that makes them is not in this repo.
Output columns are described in data/README.md.

Run:  python scripts/merge.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"


def fid(s):
    """Facility IDs as six-character text, with leading zeros restored."""
    return s.astype(str).str.replace(r'\.0$','',regex=True).str.strip().str.zfill(6)
COLS=['group','facility_id','facility_name','state','archive_year','measure','score','volume','end_date']

pe=pd.read_parquet(PROCESSED/'pe_star.parquet')
pe=pe.rename(columns={'star_measure':'measure','n_surveys':'volume'}).assign(group='Patient experience')

te=pd.read_csv(INTERIM/'Timely&effectiveCare.csv',dtype={'facility_id':str})
te=te.rename(columns={'star_measure':'measure'}).assign(group='Timely & effective care')

rd=pd.read_parquet(INTERIM/'readm_long.parquet')
rd=rd.rename(columns={'year':'archive_year','denominator':'volume'}).assign(group='Readmission')

ms=pd.read_csv(INTERIM/'mortality_safety_wide.csv',dtype={'facility_id':str}).drop(columns='Unnamed: 0')
# one release per year, closest to the HCAHPS annual archive dates
PICK={'2019-10-01':2019,'2020-05-01':2020,'2021-10-01':2021,'2022-10-01':2022,
      '2023-11-01':2023,'2024-10-01':2024,'2025-11-01':2025,'2026-08-01':2026}
ms=ms[ms.release.isin(PICK)].copy()
ms['archive_year']=ms.release.map(PICK)
ms['facility_id']=fid(ms.facility_id)
grp=lambda m:'Mortality' if m.startswith('MORT') else 'Safety'
ms=ms.rename(columns={'measure_id':'measure'}).assign(group=ms.measure_id.map(grp),volume=float('nan'),end_date=pd.NaT)

parts=[]
for d in [pe,te,rd,ms]:
    d=d.copy(); d['facility_id']=fid(d.facility_id); d['end_date']=pd.to_datetime(d['end_date'])
    d['archive_year']=d['archive_year'].astype(int); parts.append(d[COLS])
allm=pd.concat(parts,ignore_index=True)

dup=allm.duplicated(['facility_id','archive_year','group','measure'],keep=False)
print('duplicate keys:',dup.sum()); print(allm[dup].groupby(['group','archive_year']).size().head(20))
print(allm.shape); print(allm.groupby(['group','archive_year']).score.count().unstack())
print(allm.groupby('group').measure.nunique())
UR=['330285','330164','330074','330238','330096','330151']
print(allm[allm.facility_id.isin(UR)].groupby('group').facility_id.nunique())
allm.to_parquet(PROCESSED/'all_groups_long.parquet',index=False)
print('wrote', PROCESSED/'all_groups_long.parquet')
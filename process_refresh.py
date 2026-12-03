import pandas as pd
import numpy as np
from datetime import date
import io, os
from github import Auth, Github, GithubException

# Download Data
D = "refresh/raw_data/"
te = pd.read_parquet(D + "Timely_Effective_Care.parquet")
cad = pd.read_parquet(D + "Complications_Deaths.parquet")
hai = pd.read_parquet(D + "Healthcare_Associated_Infections.parquet")
uh = pd.read_parquet(D + "Unplanned_Hospital_Visits.parquet")
pe = pd.read_parquet(D + "Patient_Experience.parquet")

# Cols needed for analysis
cols = ["Facility ID", "Facility Name", "State", "Measure ID", "Score", "Volume", "End Date"]
reg_dfs = {'Timely & effective care': te, 'Mortality': cad, 'Safety' : hai, 'Readmission' : uh}

# Format dfs 
def format_reg_dfs(group, df):
    df = df.reindex(columns=cols)
    df.columns = ["facility_id", "facility_name", "state", "measure", "score", "volume", "end_date"]
    df = df.reindex(columns=['group', 'facility_id', 'facility_name', 'state', 'archive_year', 'measure', 'score', 'volume', 'end_date'])
    df["group"] = group
    return df

te, cad, hai, uh = [format_reg_dfs(group, df) for group, df in reg_dfs.items()]

# pe is a little special so we format seperately
pe = pe.reindex(columns=["Facility ID", "Facility Name", "State", "HCAHPS Measure ID", "HCAHPS Answer Percent", "Volume", "End Date"])
pe.columns = ["facility_id", "facility_name", "state", "measure", "score", "volume", "end_date"]
pe = pe.reindex(columns=['group', 'facility_id', 'facility_name', 'state', 'archive_year', 'measure', 'score', 'volume', 'end_date'])
pe["group"] = 'Patient experience'

# Combine
full_df = pd.concat([te, cad, hai, uh, pe], ignore_index=True)
full_df = full_df.replace(["Not Available", "Not Applicable", "NA"], np.nan)
full_df["archive_year"] = date.today().year # We don't actually know that this is true...

# Save as Parquet in repo
token = os.environ.get("GITHUB_TOKEN")
if not token:
    raise RuntimeError("Missing GITHUB_TOKEN environment variable")

auth = Auth.Token(token)
repo = Github(auth=auth).get_repo("earth2aditi/telescope")
branch = "main"

buf = io.BytesIO()
full_df.to_parquet(buf, engine="pyarrow", index=False)
parquet_bytes = buf.getvalue()

path = f"refresh/refresh_data/cleaned_refresh_{date.today().strftime("%Y_%m_%d")}.parquet"
message = f"Upload {path}"

try:
    existing = repo.get_contents(path, ref=branch)
    repo.update_file(path, message, parquet_bytes, existing.sha, branch=branch)
except GithubException as exc:
    if exc.status == 404:
        repo.create_file(path, message, parquet_bytes, branch=branch)
    else:
        raise

import pandas as pd
import numpy as np
from datetime import date
import io, os

# Cols needed for analysis
COLS = ["Facility ID", "Facility Name", "State", "Measure ID", "Score", "Volume", "End Date"]
GROUPS = {
    "Timely_Effective_Care" : 'Timely & effective care',
    "Complications_Deaths":'Mortality',
    "Healthcare_Associated_Infections" :'Safety',
    "Unplanned_Hospital_Visits" : 'Readmission',
    "Patient_Experience" :'Patient experience'
    }

# Format dfs 
def format_reg_dfs(name, df):
    df = df.reindex(columns=COLS)
    df.columns = ["facility_id", "facility_name", "state", "measure", "score", "volume", "end_date"]
    df = df.reindex(columns=['group', 'facility_id', 'facility_name', 'state', 'archive_year', 'measure', 'score', 'volume', 'end_date'])
    df["group"] = GROUPS[name]
    return df

def format_and_merge(dfs):
    pe = dfs["Patient_Experience"]
    reg_dfs = {k: dfs[k] for k in ["Timely_Effective_Care", "Complications_Deaths", "Healthcare_Associated_Infections", "Unplanned_Hospital_Visits"]}
    te, cad, hai, uh = [format_reg_dfs(name, df) for name, df in reg_dfs.items()]
    
    # pe is a little special so we format seperately
    pe = pe.reindex(columns=["Facility ID", "Facility Name", "State", "HCAHPS Measure ID", "HCAHPS Answer Percent", "Volume", "End Date"])
    pe.columns = ["facility_id", "facility_name", "state", "measure", "score", "volume", "end_date"]
    pe = pe.reindex(columns=['group', 'facility_id', 'facility_name', 'state', 'archive_year', 'measure', 'score', 'volume', 'end_date'])
    pe["group"] = GROUPS["Patient_Experience"]

    # Combine
    full_df = pd.concat([te, cad, hai, uh, pe], ignore_index=True)
    full_df = full_df.replace(["Not Available", "Not Applicable", "NA"], np.nan)
    full_df["archive_year"] = date.today().year # We don't actually know that this is true...

    return(full_df)

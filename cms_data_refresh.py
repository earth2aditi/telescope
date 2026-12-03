import pandas as pd
import requests
from github import Auth, Github, GithubException
import pyarrow, fastparquet
import os, io
import refresh_processing
from datetime import date


# Setup github connection:
token = os.environ.get("GITHUB_TOKEN")
if not token:
    raise RuntimeError("Missing GITHUB_TOKEN environment variable")

auth = Auth.Token(token)
repo = Github(auth=auth).get_repo("earth2aditi/telescope")
branch = "main"

# Dictionary mapping all categories to their official CMS Dataset IDs
DATASETS = {
    "Timely_Effective_Care": "yv7e-xc69", 
    "Complications_Deaths": "ynj2-r877", 
    "Healthcare_Associated_Infections": "77hc-ibv8",
    "Unplanned_Hospital_Visits": "632h-zaca",
    "Patient_Experience": "dgck-syfz", 
}
# "General_Hospital_Info": "xubh-q36u",

# Data catalog with links to all downloads
CATALOG_URL = "https://data.cms.gov/provider-data/api/1/metastore/schemas/dataset/items"


def get_dl_links():
    # Access catalog
    response = requests.get(CATALOG_URL)
    catalog = response.json()
    dataset_ids = set(DATASETS.values())
    links = {}
    for item in catalog:
        if item.get("identifier") in dataset_ids:
            dist = item.get("distribution")
            links[item.get("identifier")] = dist[0].get("downloadURL")
    return links


def load_provider_data(dl_links):
    dfs = {}
    for name, id in DATASETS.items():
        dfs[name] = pd.read_csv(dl_links[id], low_memory=False)

    return dfs


links = get_dl_links()
dfs = load_provider_data(links)

# PROCESS AND UPLOAD DATA

full_df = refresh_processing.format_and_merge(dfs)

buf = io.BytesIO()
full_df.to_parquet(buf, engine="pyarrow", index=False)
parquet_bytes = buf.getvalue()

path = f"data/refresh_data/cleaned_refresh_{date.today().strftime("%Y_%m_%d")}.parquet"
message = f"Upload {path}"

try:
    existing = repo.get_contents(path, ref=branch)
    repo.update_file(path, message, parquet_bytes, existing.sha, branch=branch)
except GithubException as exc:
    if exc.status == 404:
        repo.create_file(path, message, parquet_bytes, branch=branch)
    else:
        raise

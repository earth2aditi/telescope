"""Download the current CMS hospital files, convert them to the dashboard's format, and commit the result.

Runs quarterly from .github/workflows/refresh-data.yml. Steps:
  1. Look up each dataset's current download link in the CMS Provider Data Catalog.
  2. Download the five hospital-level CSVs listed in DATASETS.
  3. Convert and check them with refresh_processing.format_and_merge. If a check fails, nothing is saved.
  4. Commit data/refresh_data/dashboard_refresh_YYYY_MM_DD.parquet to main through the GitHub API.
     A second run on the same day replaces that day's file.

Test without committing (no token needed; writes the file on your computer instead):
    python cms_data_refresh.py --dry-run

A real run needs a GITHUB_TOKEN environment variable with write access to the repo.
"""
import argparse
import io
import os
from datetime import date
from pathlib import Path

import pandas as pd
import requests

import refresh_processing

REPO = "earth2aditi/telescope"
BRANCH = "main"

# Dictionary mapping all categories to their official CMS Dataset IDs
DATASETS = {
    "Timely_Effective_Care": "yv7e-xc69",
    "Complications_Deaths": "ynj2-r877",
    "Healthcare_Associated_Infections": "77hc-ibv8",
    "Unplanned_Hospital_Visits": "632h-zaca",
    "Patient_Experience": "dgck-syfz",
}

# Data catalog with links to all downloads
CATALOG_URL = "https://data.cms.gov/provider-data/api/1/metastore/schemas/dataset/items"


def get_dl_links():
    """Return {CMS dataset ID: current CSV download URL} for every dataset in DATASETS."""
    response = requests.get(CATALOG_URL, timeout=120)
    response.raise_for_status()
    dataset_ids = set(DATASETS.values())
    links = {item["identifier"]: item["distribution"][0]["downloadURL"]
             for item in response.json() if item.get("identifier") in dataset_ids}
    missing = [name for name, id in DATASETS.items() if id not in links]
    if missing:
        raise RuntimeError(f"Not found in the CMS catalog: {missing}")
    return links


def load_provider_data(dl_links):
    """Download each dataset as text, so facility IDs keep their leading zeros. Returns {name: DataFrame}."""
    return {name: pd.read_csv(dl_links[id], dtype=str) for name, id in DATASETS.items()}


def upload(path, data):
    """Create or replace one file on the main branch through the GitHub API."""
    from github import Auth, Github, GithubException   # only needed for a real run

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("Missing GITHUB_TOKEN environment variable (or use --dry-run)")
    repo = Github(auth=Auth.Token(token)).get_repo(REPO)
    message = f"Upload {path}"
    try:
        existing = repo.get_contents(path, ref=BRANCH)
        repo.update_file(path, message, data, existing.sha, branch=BRANCH)
    except GithubException as exc:
        if exc.status != 404:
            raise
        repo.create_file(path, message, data, branch=BRANCH)


def main():
    parser = argparse.ArgumentParser(description="Refresh the dashboard's CMS data.")
    parser.add_argument("--dry-run", action="store_true", help="save the file locally instead of committing it")
    args = parser.parse_args()

    full_df = refresh_processing.format_and_merge(load_provider_data(get_dl_links()))
    print(full_df.groupby(["group", "measure"]).score.count().to_string())

    path = f"data/refresh_data/dashboard_refresh_{date.today():%Y_%m_%d}.parquet"
    if args.dry_run:
        out = Path(__file__).resolve().parent / path
        out.parent.mkdir(parents=True, exist_ok=True)
        full_df.to_parquet(out, engine="pyarrow", index=False)
        print(f"Dry run: wrote {out}. Nothing was committed.")
        return
    buf = io.BytesIO()
    full_df.to_parquet(buf, engine="pyarrow", index=False)
    upload(path, buf.getvalue())
    print(f"Committed {path} to {BRANCH}.")


if __name__ == "__main__":
    main()

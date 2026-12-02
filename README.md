# Cricket Analyst

Local match-prep tool. See the project brief for scope and rules.

## Setup (Windows PowerShell)
    cd D:\HomeworkXI
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

## Scrape (private, local only)
Test on one match first:
    python scraper\scrape.py --limit 1
Then everything (BCL 2026-27 + 2025-26, 3-5 s between pages, resumable):
    python scraper\scrape.py

# Sales Coaching Behavioral Analysis

## Problem Statement
A B2B sales organization maintains CRM updates, email response history, and deal-stage
transitions, but sales coaching remains intuition-driven because no behavioral analysis
identifies patterns linked to faster deal closures. This project analyzes rep behavior
(email response speed, follow-up volume) to identify what actually drives faster,
more successful deal closures — turning sales coaching from guesswork into a data-backed
process.

deployed Streamlit link- https://3audikkexql4qvfb4c7bdt.streamlit.app/

## Project Structure
- `generate_data.py` — creates the simulated CRM dataset → `data/crm_deals.csv`
- `analysis.py` — cleans data, engineers behavior categories, aggregates by rep,
  calculates correlations
- `app.py` — Streamlit dashboard visualizing the findings
- `requirements.txt` — Python packages needed


## Key Findings (from simulated data)
- Reps who respond to first emails within 6 hours win ~89% of deals, vs ~45% for
  reps who take over 24 hours.
- Response time is strongly correlated with time-to-close (0.75).
- Higher follow-up volume is associated with higher win rates.

## Methods Used
Pandas (ingestion, cleaning, feature engineering, groupby aggregation, correlation
analysis) and Streamlit (interactive dashboard with rep-level filtering).

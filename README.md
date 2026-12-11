# NYC Congestion Pricing and Subway Entries

This project examines how MTA subway ridership changed after NYC congestion pricing began by comparing station complexes inside the Congestion Relief Zone against complexes outside it.

### Key Findings & Methodology
- **Difference-in-Differences Estimate:** The model is a Poisson regression with station and date fixed effects. Standard errors are clustered by station and date. It puts the change inside the zone, relative to outside, at **-1.0%** (95% CI: **-2.6% to +0.6%**).
- **Pre-Trend Caveat:** Inside complexes were already gaining on outside ones before tolling began. The same model gives **+8.2%** on a placebo toll date in 2023 and **+4.3%** in 2024. So we can't read this estimate as the toll's causal effect.
* **Origin-Destination (O-D) Alignment:** In 2025, subway trips *into* the zone from outside rose **7.3%**, while trips starting and ending *outside* the zone rose **8.9%**.

---

## Data & Results

* Data from MTA *Subway Hourly Ridership* and *Subway Origin-Destination* tables via `data.ny.gov`, mapped against the official Congestion Relief Zone geofence.
* Summary tables and charts are located in [`results/`](results/).
* [`notebooks/results.ipynb`](notebooks/results.ipynb) reviews the main results alongside bus, forecast, and station profile extensions.

---

## Reproducing the Analysis

To rebuild the main results, use **Python 3.12**. By default, scripts store data in `data/` and `outputs/` two levels above the repository folder (or inside `CPN_WORKSPACE` if configured). 

> **Note:** The initial subway data pull takes **~2 hrs**.

```bash
# Set up the virtual environment and install dependencies
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Fetch data and run the main pipeline
.venv/bin/python src/fetch_data.py
.venv/bin/python src/fetch_reference.py
.venv/bin/python src/run_pipeline.py

# Run test suite
.venv/bin/python -m pytest -q tests
```

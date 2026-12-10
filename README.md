# AI-Based Intelligent Decision Support System — Unified DSS Project

This folder combines your three Digital Twin prototypes (manufacturing,
healthcare, business/retail) and your NLP pipeline's output into one fused
Digital Twin Readiness Index, shown on one Streamlit dashboard, and lets you
open each twin's own full dashboard from that same app.

## Folder layout — everything is already in the right place

```
dss_project/
├── dashboard.py          <- run THIS: entry point + navigation between pages
├── dss_overview.py        <- "DSS Overview" page (Step 4: the fused Readiness Index)
├── twin_embed.py          <- registry (TWINS) + runner that opens each twin's own dashboard
├── .streamlit/config.toml <- light theme for the whole app
├── dss_engine.py          <- Step 2: NLP + twin fusion logic
├── evidence_schema.py     <- Step 1: common evidence schema + adapters
├── twin_runners.py        <- Step 3: real (non-mocked) twin integration
├── master_nlp_aspects.csv <- your NLP pipeline's aspect-sentiment output
├── requirements.txt
├── manufacturing_twin/    <- trimmed copy of manufacturing_twin (no venv/)
│   ├── twin.py, stream.py, dashboard_standalone.py, dt/ ...
│   ├── models/metropt3_sae/  <- frozen sparse autoencoder, scaler, thresholds
│   └── data/               <- place MetroPT3_AirCompressor_.csv here (not in git)
├── healthcare_twin/        <- full copy of twin_app
│   ├── app.py, config.py, digital_twin.py, dss_interface.py, ...
│   └── data/ (middlesex_hospital_raw_215.csv, generated modelling table)
└── retail_twin/             <- full copy of retail_digital_twin
    ├── app.py, twin.py, simulation.py, recommendations.py, ...
    ├── models/demand_model.pkl
    └── data/ (train.csv, test.csv)
```

**Nothing needs to be moved.** `dss_overview.py` looks for `manufacturing_twin/`,
`healthcare_twin/`, `retail_twin/` and `master_nlp_aspects.csv` right next to
itself (see `TWIN_DIRS` / `ASPECTS_CSV` at the top of `dss_overview.py`) — that's
exactly this layout. If you ever move a twin folder elsewhere, update the
matching path in `TWIN_DIRS` instead of moving files back.

One thing I *did* trim: the manufacturing twin's original zip included a full
Python `venv/` (~245 MB) bundled inside it. That's your local virtual
environment, not project code — it doesn't travel with the project and isn't
included here. The manufacturing twin now scores the MetroPT-3 air
compressor with a frozen sparse autoencoder. Model artifacts are in
`manufacturing_twin/models/metropt3_sae/`. The MetroPT-3 CSV is a separate
download (UCI dataset 791) and is gitignored.

## 1. Install dependencies

From inside `dss_project/`:

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

This installs pandas, numpy, scikit-learn, xgboost, joblib, streamlit and
plotly (the twin dashboards need plotly). Install the CPU build of PyTorch
first, so the manufacturing autoencoder does not pull a CUDA wheel:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 2. Run the unified dashboard

```bash
streamlit run dashboard.py
```

Opens at `http://localhost:8501`. The top navigation bar has one page per
dashboard:

| Page | What it is |
|---|---|
| **DSS Overview** | The fused NLP + twin Readiness Index (below). Also has "Open ..." buttons for each twin. |
| **Manufacturing Twin** | The manufacturing twin's own full dashboard (`manufacturing_twin/dashboard_standalone.py`) |
| **Healthcare Twin** | The healthcare twin's own full dashboard (`healthcare_twin/app.py`) |
| **Retail Twin** | The retail twin's own full dashboard (`retail_twin/app.py`) |

The twin pages run each twin's own Streamlit script. See `twin_embed.py`
for how they are isolated from each other (working directory, module names,
page config). The manufacturing page is the MetroPT-3 anomaly-alarm replay.

On the DSS Overview page, first load will:
1. Run the manufacturing twin on a MetroPT-3 window (2020-06-04 to
   2020-06-05 12:00 by default) with the frozen sparse autoencoder. The
   packet is an anomaly alarm, not a failure probability. The overview
   scores the twin on whether an alarm episode overlaps each reported
   failure inside that replay, and fuses that score with the
   literature/news component.
2. Score the Middlesex Hospital weekly extract (2020-03-15 to 2024-04-21):
   reported staffed beds, derived occupancy, and a one-week occupied-bed forecast
3. Run the retail twin's simulation for a sample network (3 stores × 10
   items) using the real trained demand model
4. Load `master_nlp_aspects.csv` and aggregate sentiment per sector
5. Fuse each sector's NLP + twin evidence into a Readiness Index

This first run takes a little longer (loading three models, running three
simulations) — results are cached for the rest of the session. Use the
"🔄 Re-run all twins" button in the app to force a fresh run.

## 3. If something is missing

`twin_runners.py`'s three `run_*_twin()` functions check for their required
files up front and raise a clear `FileNotFoundError` naming exactly what's
missing, rather than failing partway through — so if a folder got moved or a
file didn't copy, the dashboard's error banner will tell you precisely which
file to restore and where.

## Adding another twin's dashboard

Put its files in a folder next to `dashboard.py`, then add one entry to the
`TWINS` registry in `twin_embed.py` (folder name, entry script, label, icon).
The navigation bar and the buttons on the overview page pick it up
automatically. If the new twin uses a `st.session_state` key that another twin
also uses for the same purpose (both retail and manufacturing use `"playing"`),
add that key to `_SHARED_STATE_KEYS` in `twin_embed.py`.

## What you can safely add or swap later

- **Healthcare is Middlesex Hospital only.** `run_healthcare_twin` reads
  `healthcare_twin/data/middlesex_hospital_raw_215.csv` and will not switch
  to another facility. The previous PMC simulation is in
  `healthcare_twin/legacy_pmc/` and is not on the live path.
- **A different retail scenario**: `run_retail_twin(twin_dir, scenario_name=...,
  demand_pct=..., lead_time_delta=...)` — same presets as `retail_twin/app.py`'s
  sidebar (Demand Surge, Supply Disruption, Combined Disruption, or Custom).
- **A shorter manufacturing replay**: `run_manufacturing_twin(twin_dir,
  machine_id=..., n_readings=...)`. The default window is the reported E3
  interval's lead-in. Reported event times are dataset labels, not verified
  onsets.
- **Updated NLP results**: just overwrite `master_nlp_aspects.csv` with a
  fresh run of your `aspect_sentiment.py` pipeline — `dss_engine.py` re-reads
  it fresh on every dashboard run (nothing is cached across files).

## Running a single twin's own standalone app (optional)

Each twin still has its own original Streamlit app if you want to demo it
individually rather than through the unified dashboard:

```bash
cd manufacturing_twin && streamlit run dashboard_standalone.py
cd healthcare_twin    && streamlit run app.py
cd retail_twin        && streamlit run app.py
```

The unified app's overview page calls their underlying modules directly, and
the twin pages run their `app.py`, so both can be used independently without
conflict. Two small differences from the earlier copies: `retail_twin/app.py`
is the newer standalone version (dark-mode readability CSS, days-of-supply
metric), and `healthcare_twin/app.py` has a one-line fix in the Forecasting tab
(`ts.iloc[...]` on a `DatetimeIndex` raised an AttributeError).

## Ablation study

The manufacturing and healthcare twins are compared in `ablation/`. Retail is
not part of the study. Variants are listed in `ablation/registry.yaml`.

The healthcare study forecasts staffed inpatient beds occupied one week ahead
at Middlesex Hospital. It does not use the retired PMC simulation. Model family
is chosen on target weeks before 2023-01-01. The locked test is the
post-2023-10-08 window. Results and the model card are written to
`results/healthcare/` as well as the combined ablation tables.

The manufacturing run retrains the sparse autoencoder (MSE plus an L1 penalty
on the hidden units) and freezes each alarm threshold on validation. It needs
the training tables (`features.parquet`, `eval_index.parquet`,
`sensors_clean.parquet`, `failure_events.csv`), passed with `--data-dir` or
`METROPT_PACKAGE_DIR`. Those tables are the ones the published model was fit
on. The dashboard feature builder is a later reconstruction and is not used
for the ablation. If the tables are missing, features are rebuilt from the
MetroPT-3 CSV.

```bash
python -m ablation.run --domain manufacturing --seeds 5 --data-dir PATH_TO_PACKAGE
python -m ablation.run --domain healthcare --seeds 1
python -m ablation.run --domain all --seeds 5 --data-dir PATH_TO_PACKAGE
python -m pytest ablation/tests/test_ablation.py manufacturing_twin/tests/test_metropt3.py
```

`--seeds 5` uses seeds 42 through 46. Seed 42 is the published manufacturing
seed. The healthcare forecast is deterministic, so it runs once.
Outputs land in `results/ablation/`: one tidy CSV, an aggregated CSV with mean,
std, and delta versus the full variant, Markdown and LaTeX tables, and one
figure per domain (PNG and PDF). Checkpoints are cached under
`results/ablation/cache/` and reused on the next run.

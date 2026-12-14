# Retraining scam-contract detectors under drift and delayed labels: code and data

Rebuild started 14 Dec 2026. Every number in the paper must come from code in this folder.

## Layout
- `data/raw/xspide/`   Real X-SPIDE data (Pennella et al. 2025), MIT licence,
                        from github.com/LucaPennella/x-spide-smart-ponzi-detection, commit dcf6027.
                        7,446 contracts, 880 scams. Opcode columns are raw counts.
- `src/`               Generator and simulation code.
    - `generator.py`  Semi-synthetic generator: real X-SPIDE contracts, each used once per run,
                       split into 12 quarters, with injected gradual / abrupt / combined drift.
- `realdata/`          Scripts for the real-data analyses:
    - `fetch_creation_times.sql`             BigQuery query for contract creation times
    - `fetch_creation_times_etherscan.py`    Same via Etherscan API (needs an API key)
    - `run_real_protocol.py`                 Algorithm 1 on real quarterly periods
- `results/realdata/`  Real-data results, produced by `src/realdata_analysis.py`.
- `results/simulation/` Simulation raw outputs and tables, produced by `src/simulation.py` and `src/analyze_simulation.py`.
- `paper/`             Current manuscript draft.

## Status
- [x] Step 1: project structure, real data
- [x] Step 2: rebuild the generator (`src/generator.py`; check: `results/simulation/generator_check.csv`)
- [x] Step 3: simulation, 7 policies x 4 scenarios x 10 seeds (`src/simulation.py`, `src/analyze_simulation.py`;
      raw outputs and tables in `results/simulation/`). Runtime 11.5 min on 2 cores.
- [x] Step 4: real-data analyses (`src/realdata_analysis.py`, 2.4 min; outputs `results/realdata/era_*`,
      `v3_generator_fidelity.csv`, `sparsity.txt`). Superseded files from 13 Dec (same numbers, made without
      a script): `fidelity_signature.csv`, `real_era_runs.csv`, `real_recalibration_runs.csv`,
      `real_shap_era_ranking.csv` - safe to delete.
- [x] Step 5: figures (`src/make_figures.py` -> `paper/figs/`) and manuscript V-4 (`paper/Manuscript V-4.pdf`,
      LaTeX in `paper/latex/`; compile `v4.tex` with pdflatex). `paper/Scam Contract Drift Manuscript Final Draft.pdf`
      is superseded (its simulation came from the earlier, parametric generator).

## Before submission
- Create the public repository (GitHub + Zenodo DOI) from this folder and put its URL in the Data and Code
  Availability section of `paper/latex/v4.tex`.
- Fill in authors, affiliations, acknowledgements and the AI-use statement.
- Optional, strongest next step: run `realdata/fetch_creation_times.sql` in BigQuery, then
  `realdata/run_real_protocol.py`, to test H2, H3 and label delay on real quarterly data.

## Reproduce everything
    pip install numpy pandas scipy scikit-learn shap matplotlib joblib
    python src/simulation.py --seeds 10 --jobs 2     # ~12 min
    python src/analyze_simulation.py
    python src/realdata_analysis.py                  # ~2.5 min
    python src/make_figures.py

# Seed-42 rerun (November 2026)

Code and results behind the revised manuscript "The Recall-Compression Paradox in Autoencoder-Based Insider Threat Detection: Bottleneck Ablation, SHAP-LIME Agreement, and Employee-Level Validation".

Every number in the manuscript comes from `results/results.json`.

## Data

The dataset is not included. Download the insider threat dataset linked in the main README and place it as:

- `data/data.csv` (raw, 299,880 rows)
- `data/Final_ITD.csv` (balanced, standardised, 29,880 rows; rebuild it with `code/build_dataset.py`)

Set `ITD_BASE` to this folder if you run the scripts from elsewhere.

## Order

1. `code/build_dataset.py` (rebuild and check the balanced file)
2. `code/map_groups.py` (employee IDs for grouped validation)
3. `code/stage1_baselines.py` (XGBoost, RF, MLP, AE-MLP, 5-fold CV)
4. `code/stage2_ablation.py` (autoencoder bottleneck sweep and no-AE control)
5. `code/stage3_xai.py` (SHAP and LIME agreement)
6. `code/stage5_grouped.py` and `code/stage6_grouped_ablation.py` (employee-grouped CV)
7. `code/stage4_assemble.py` (collects everything into results.json)

Seed 42 throughout. `code/xgb_version_check.py` checks results across XGBoost versions.

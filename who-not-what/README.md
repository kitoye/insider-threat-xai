# Who, Not What: code and results

Code and result files for the paper "Who, Not What: Identity Leakage in Insider Threat Detection" (manuscript in preparation, not yet published). Code maintained by Kitoye Ebire Okonny.

The paper asks how much of a detector's score comes from recognising the employee and how much from the behaviour. It scores the same models under a random split, an employee-separated split and a time split.

- Task A: is this day malicious?
- Task B: does this day belong to an insider (one label per employee)?

## Data (not included)

All data are synthetic.

- Kaggle: Insider Threat Dataset for Classified Environments (Bdil, 2025), https://www.kaggle.com/datasets/efchbd1013/insider-threat-dataset-for-classified-environments. File `insider_threat_dataset.csv`.
- CERT Insider Threat Test Dataset r4.2, r5.2 and r6.2, with the answer key (Carnegie Mellon University). Follow the terms on the download page.

## Folders

| Folder | What it does |
| --- | --- |
| `kaggle_task_b/` | Kaggle, Task B, published settings: the numbered scripts run in order |
| `kaggle_both_tasks/` | Kaggle, both tasks under the CERT design, plus re-identification, thinning and employee-level checks |
| `cert/` | CERT feature extraction, main runs, re-identification, encoding and employee-level checks |
| `results/` | Per-fold scores, bootstrap intervals and summary tables |
| `figures/`, `make_figures.py` | Figures 1 to 6, drawn from `results/` |

## How to run

    pip install -r requirements.txt
    python make_figures.py                      # figures from the saved results

    cd kaggle_task_b
    python 1_prepare_data.py /path/to/insider_threat_dataset.csv
    python 2_check_grouping.py
    python 3_run.py fixed                       # add a number to run only the first few jobs
    python 3_run.py tuned
    python 4_analyse.py
    python 5_time_split.py
    python 6_time_split_strict.py

    cd ../kaggle_both_tasks
    python prepare.py /path/to/insider_threat_dataset.csv
    python kag_taskA.py                         # both tasks, despite the name
    python reid_kag.py
    python review_kaggle.py
    python employee_average_kaggle.py

    cd ../cert
    python extract_r42.py ROOT ANSWERS day_r42.pkl
    python extract_r52_r62.py ROOT ANSWERS 5.2 day_r52.pkl
    python cert_run_r42.py day_r42.pkl OUTDIR WORKERS
    python cert_run_r52.py day_r52.pkl OUTDIR WORKERS
    python cert_run_r62.py day_r62.pkl OUTDIR WORKERS
    python review_cert.py DAY.pkl TAG CUTDATE 1  # last value: 1 runs the encoding check, 0 the re-identification test
    python employee_average.py DAY.pkl TAG WORKERS

Each CERT script states its arguments in its first lines. The scripts in `kaggle_task_b/` and `kaggle_both_tasks/` need the feature list in `../rerun-2026-11/results/results.json`, so clone the whole repository.

## Known limits

- r6.2 has five insiders, so its results are a stress test only.
- Neural models were not tuned on CERT.
- XGBoost scores in the CERT employee-level rerun differ from the saved main-run folds by up to 0.044 on a single fold. The behaviour-only means agree to three decimals. The cause was not found. The other four models match exactly.

## AI tools

The scripts were written and run with the help of Claude (Anthropic) under the direction of the first author.

Licence: MIT (see the main folder).

# Explain or abstain: code for the book chapter

Code and result files for the chapter "Explain or Abstain" (Okonny, in *Generative and Agentic AI for Sustainable Digital Transformation*, Springer, Studies in Computational Intelligence).

The pipeline trains the AHIM-XGB insider-threat detector, explains each alert with SHAP and LIME on the full detector score, and lets a local language model (Llama 3 8B Instruct) write a triage note only when SHAP and LIME agree on at least k features with the same sign. Otherwise the agent abstains. It then scores the notes for unsupported claims and faithfulness.

## Data

The data is not included here. It is the public, synthetic Insider Threat Dataset for Classified Environments by Efrat Bdil on Kaggle (Apache 2.0 licence):
https://www.kaggle.com/datasets/efchbd1013/insider-threat-dataset-for-classified-environments (version 1, file `insider_threat_dataset.csv`).

The scripts download it with `kagglehub`. Stage A checks that the file has 299,880 rows after two summary rows are removed.

## Files

| File | What it does |
| --- | --- |
| `scripts/ahim_model.py` | Preprocessor fitted on training rows only, the AHIM-XGB detector (S = alpha * s_IF + (1 - alpha) * p_XGB), alpha and threshold tuning on validation, and the deletion (faithfulness) test |
| `scripts/stage_a_ahim.py` | Stage A (CPU): employee-level split, detector, SHAP and LIME on the full score, the agreement gate, and the prompts for stage B |
| `scripts/stage_b_generate.py` | Stage B (GPU): writes the notes with vLLM, greedy decoding, max 300 tokens; logs time and GPU energy |
| `scripts/score_notes.py` | Unsupported claims, deletion test against random feature sets, and the abstention trade-off for k = 2, 3, 4 |
| `scripts/extra_analysis.py` | Like-for-like comparison on the gated alerts, and how often notes cite personal attributes |
| `scripts/hf_job_entry.py` | The entry point used for the Hugging Face Jobs run (set `RESULTS_REPO` to your own private dataset) |
| `run_local.sh` | Runs every step on one machine |
| `results/` | The summary files behind the chapter's Tables 1 and 2 and Figs. 2 to 4, and `sensitive_same192_by_alert.csv`, which flags the personal attributes each note cites on the 192 gated alerts. The other per-alert and per-note files (all 1,392 notes) are larger and not included |
| `figures/plot_figures.py` | Draws the chapter's Figs. 2, 3 and 4 from the files in `results/` (matplotlib) |

## How to run

```bash
bash run_local.sh
```

Stage A, scoring and the extra checks run on a CPU. Stage B needs a GPU with about 24 GB; the chapter's run used one NVIDIA L4 on Hugging Face Jobs (l4x1) and took 1,546 s in total. The model is `NousResearch/Meta-Llama-3-8B-Instruct` in float16.

## Seeds and settings

- Seeds 0, 1 and 2. Each seed redraws the employee split (60/20/20 of employees, stratified), retrains both models and reruns SHAP and LIME. The Isolation Forest, XGBoost, LIME and the alert sampling all use the same seed.
- vLLM uses seed 42 and temperature 0.
- The random feature sets in the deletion test use a seed taken from each alert's id.

## Versions

Package versions were not pinned for the 25 December 2026 run; pip installed the latest releases that day. The run log records vLLM 0.35.0. A rerun with newer packages may give slightly different numbers.

## Changes from the run

The scripts are as they ran, except for comments that named an earlier private file, and the default results repository in `hf_job_entry.py`.

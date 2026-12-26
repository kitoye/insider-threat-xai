#!/usr/bin/env bash
# Runs the whole pipeline on one machine. Stages A, scoring and the extra checks run on a CPU;
# stage B (the notes) needs a GPU with about 24 GB (the chapter used one NVIDIA L4).
set -euo pipefail
cd "$(dirname "$0")/scripts"
pip install -r ../requirements.txt
CSV=$(python -c "import kagglehub,glob,os; d=kagglehub.dataset_download('efchbd1013/insider-threat-dataset-for-classified-environments'); print(max(glob.glob(os.path.join(d,'**','*.csv'),recursive=True),key=os.path.getsize))")
python stage_a_ahim.py "$CSV" outA --seeds 0 1 2
python stage_b_generate.py outA/prompts_all.jsonl outA/stage_b_results.json > outA/stage_b.log 2>&1
python score_notes.py outA outA/stage_b_results.json outS
python extra_analysis.py outA outA/stage_b_results.json outS outX

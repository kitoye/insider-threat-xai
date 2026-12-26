"""Entry point for the one Hugging Face L4 job. Downloads the scripts from the private
results dataset, installs packages, fetches the Kaggle file, runs stage A, stage B and
scoring, then saves results to a PRIVATE dataset repo in the account that runs the job and
prints the summaries to the log."""
import base64, io, os, subprocess, sys, tarfile, glob, json, time
T0 = time.time()
W = "/tmp/w"; os.makedirs(W, exist_ok=True)
from huggingface_hub import snapshot_download
REPO = os.environ.get("RESULTS_REPO", "YOUR_HF_USER/explain-or-abstain-results")
snapshot_download(REPO, repo_type="dataset", allow_patterns=["scripts/*"], local_dir=W)
os.chdir(os.path.join(W, "scripts"))
def run(cmd):
    print(f"\n### {cmd}  (t+{time.time()-T0:.0f}s)", flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode:
        print(f"### FAILED: {cmd}", flush=True); sys.exit(r.returncode)
run("pip install -q pandas numpy scikit-learn xgboost shap lime matplotlib joblib kagglehub vllm pynvml huggingface_hub")
import kagglehub
d = kagglehub.dataset_download(os.environ.get("KAGGLE_DATASET", "efchbd1013/insider-threat-dataset-for-classified-environments"))
csvs = sorted(glob.glob(os.path.join(d, "**", "*.csv"), recursive=True), key=os.path.getsize, reverse=True)
print("files:", [(os.path.basename(c), os.path.getsize(c)) for c in csvs], flush=True)
if not csvs:
    print("### FAILED: no CSV in the Kaggle download", flush=True); sys.exit(2)
run(f"python stage_a_ahim.py '{csvs[0]}' outA --seeds 0 1 2")
run("python stage_b_generate.py outA/prompts_all.jsonl outA/stage_b_results.json > outA/stage_b.log 2>&1; tail -n 5 outA/stage_b.log")
run("python score_notes.py outA outA/stage_b_results.json outS")
for f in ["outA/stage_a_summary.json", "outS/score_summary.json"]:
    print(f"\n===== {f} =====\n" + open(f).read(), flush=True)
from huggingface_hub import HfApi
api = HfApi(); repo = os.environ.get("RESULTS_REPO", "YOUR_HF_USER/explain-or-abstain-results")
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
for f in glob.glob("outA/seed_*/detector.joblib"):
    os.remove(f)
api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=".", allow_patterns=["outA/**", "outS/**"])
print(f"\n### saved to private dataset {repo}; total {time.time()-T0:.0f}s", flush=True)

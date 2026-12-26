"""Stage B (GPU job): write triage notes with Llama 3 8B Instruct via vLLM.
Reads prompts from a file (argv[1]) or gzip+base64 env vars PCHUNK0..n, prints gzip+base64 results between markers.
Measures batch throughput, single-note latency on 20 prompts, and GPU energy via NVML."""
import os, sys, json, gzip, base64, time, threading
# Prompts: a prompts_all.jsonl path as the first argument, or gzip+base64 env chunks PCHUNK0..n.
# An optional second argument is where to write the results JSON (they are also printed to the log).
if len(sys.argv) > 1:
    lines = open(sys.argv[1]).read().splitlines()
else:
    blob = "".join(os.environ[k] for k in sorted((k for k in os.environ if k.startswith("PCHUNK")), key=lambda s: int(s[6:])))
    lines = gzip.decompress(base64.b64decode(blob)).decode().splitlines()
prompts = [json.loads(l) for l in lines if l.strip()]
print("prompts", len(prompts), flush=True)
MODEL = os.environ.get("MODEL", "NousResearch/Meta-Llama-3-8B-Instruct")

import pynvml
pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
energy = {"j": 0.0}; stop = threading.Event()
def sample():
    last = time.time()
    while not stop.is_set():
        time.sleep(0.2); now = time.time()
        energy["j"] += pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0 * (now - last); last = now
def measure(fn):
    energy["j"] = 0.0; stop.clear(); t = threading.Thread(target=sample); t.start()
    t0 = time.time(); out = fn(); dt = time.time() - t0
    stop.set(); t.join(); return out, dt, energy["j"]

from vllm import LLM, SamplingParams
llm = LLM(model=MODEL, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.90, seed=42)
sp = SamplingParams(temperature=0.0, max_tokens=300)
msgs = [[{"role": "system", "content": q["system"]}, {"role": "user", "content": q["user"]}] for q in prompts]

outs, dt, joules = measure(lambda: llm.chat(msgs, sp, use_tqdm=False))
print(f"batch: {len(msgs)} notes in {dt:.1f}s, {joules/3600:.3f} Wh total", flush=True)
single = []
for m in msgs[:20]:
    _, d1, j1 = measure(lambda: llm.chat([m], sp, use_tqdm=False)); single.append((d1, j1))
res = dict(model=MODEL, gpu=pynvml.nvmlDeviceGetName(h),
           batch_seconds=dt, batch_wh=joules / 3600, n=len(msgs),
           single_latency_s=[s for s, _ in single], single_wh=[j / 3600 for _, j in single],
           outputs=[dict(alert_id=q["alert_id"], condition=q["condition"], seed=q.get("seed"), text=o.outputs[0].text,
                         n_tokens=len(o.outputs[0].token_ids)) for q, o in zip(prompts, outs)])
if len(sys.argv) > 2:
    json.dump(res, open(sys.argv[2], "w"))
payload = base64.b64encode(gzip.compress(json.dumps(res).encode())).decode()
print("===RESULTS-BEGIN===")
for i in range(0, len(payload), 4000): print(payload[i:i+4000])
print("===RESULTS-END===", flush=True)

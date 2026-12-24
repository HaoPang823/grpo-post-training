import json, re, time, sys, statistics
from concurrent.futures import ThreadPoolExecutor
import vime
print("vime module:", vime.__file__)

LOG = "/workspace/work/e2e_focus/bench30b_gpu_dspark.log"
text = open(LOG, "r", encoding="utf-8", errors="replace").read()

pat = re.compile(r"(?:First rollout sample|Finish rollout): \[(.*?)\], label: (.*?), reward: (\S+)", re.DOTALL)
recs = []
for m in pat.finditer(text):
    try:
        s = eval(m.group(1), {"__builtins__": {}})
        if isinstance(s, list):
            s = "".join(str(x) for x in s)
        recs.append((s, m.group(2)))
    except Exception as e:
        pass
print("parsed real samples:", len(recs))

# ---- deepscaler reward timing on real responses ----
from vime.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward
import sympy
# count sympy calls by wrapping grade_answer_sympy
import vime.rollout.rm_hub.deepscaler as ds
orig_sympy = ds.grade_answer_sympy
calls = {"n": 0}
def wrapped(a, b):
    calls["n"] += 1
    return orig_sympy(a, b)
ds.grade_answer_sympy = wrapped

times = []
for s, label in recs:
    lab = label.strip().strip("'\"")
    if lab in ("None", ""):
        lab = ""
    t0 = time.perf_counter()
    get_deepscaler_rule_based_reward(s, lab)
    times.append(time.perf_counter() - t0)

if times:
    print("deepscaler per-sample ms: mean=%.1f median=%.1f max=%.1f n=%d sympy_calls=%d" % (
        statistics.mean(times)*1000, statistics.median(times)*1000, max(times)*1000, len(times), calls["n"]))
    print("  est total for 256 samples (serial): %.1fs" % (statistics.mean(times)*256))

# ---- score-centering decode timing on synthetic realistic payload ----
from vime.utils.score_centering import decode_score_centering_response
N_TOK = 1450
K = 128
rows = []
import random
random.seed(0)
for p in range(N_TOK):
    ent = [{"token_id": j, "logprob": -random.random()*10} for j in range(K)]
    rows.append({"token_id": 1000+p, "logprob": -random.random(), "top_logprobs": ent})
payload = {"choices": [{"token_ids": [row["token_id"] for row in rows],
                        "logprobs": {"content": rows}}],
           "meta_info": {"finish_reason": "stop"}}
content = json.dumps(payload).encode()
print("synthetic score-centering payload: %.2f MB for %d tokens x %d" % (len(content)/1e6, N_TOK, K))

def one():
    t0 = time.perf_counter()
    decode_score_centering_response(content, K)
    return time.perf_counter() - t0

one(); one()
single = [one() for _ in range(3)]
print("decode single-response ms: mean=%.1f" % (statistics.mean(single)*1000))

t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=32) as ex:
    list(ex.map(lambda _: one(), range(256)))
wall = time.perf_counter() - t0
print("decode 256 responses via 32-thread to_thread emulation: %.1fs (wall)" % wall)

# plain json.loads baseline (1 logprob/token, no score centering) for contrast
small = {"choices": [{"token_ids": [i for i in range(N_TOK)],
                      "logprobs": {"content": [{"token_id": i, "logprob": -0.1} for i in range(N_TOK)]}}],
         "meta_info": {}}
sc = json.dumps(small).encode()
t0 = time.perf_counter()
for _ in range(256):
    json.loads(sc)
print("json.loads 256 small (no score-centering) responses: %.2fs" % (time.perf_counter()-t0))

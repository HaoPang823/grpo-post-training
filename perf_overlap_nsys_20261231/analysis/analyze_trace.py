"""Extra diagnostics for the VIME V3 draft-overlap Nsight SQLite trace (stdlib only)."""
import collections
import re
import sqlite3
import sys
from pathlib import Path

DB = Path(sys.argv[1]).resolve()
OUT_SVG = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None

conn = sqlite3.connect(DB)
strings = dict(conn.execute("select id,value from StringIds"))


def nm(i):
    return strings.get(i, str(i))


def union(xs):
    out = []
    for a, b in sorted(xs):
        if a >= b:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def intersect(xs, ys):
    x, y = union(xs), union(ys)
    i = j = 0
    out = []
    while i < len(x) and j < len(y):
        a, b = x[i]
        c, d = y[j]
        if max(a, c) < min(b, d):
            out.append((max(a, c), min(b, d)))
        if b <= d:
            i += 1
        else:
            j += 1
    return out


def ms(xs):
    return sum(b - a for a, b in union(xs)) / 1e6


# ---------------------------------------------------------------- NVTX stages
marks = {}
for a, b, tid, text, idx in conn.execute(
    "select start,end,globalTid,text,textId from NVTX_EVENTS where end>start"
):
    label = text or nm(idx)
    if label and label.startswith("VIME/"):
        marks[label[5:]] = (a, b, tid)
T0, T1, MAIN_TID = marks["target_send"]
DRAFT_TID = marks["train"][2]
TARGET = (T0, T1)
DRAFT_WINDOWS = [
    ("collect", marks["collect"][0], marks["collect"][1]),
    ("train", marks["train"][0], marks["train"][1]),
    ("prepare", marks["prepare"][0], marks["prepare"][1]),
]
print("=== NVTX stages (ms relative to target_send start) ===")
for name in ("target_send", "collect", "train", "prepare", "join_wait"):
    a, b, tid = marks[name]
    who = "main" if tid == MAIN_TID else "draft"
    print(f"{name:12} tid={who:5} start={(a-T0)/1e6:9.3f} end={(b-T0)/1e6:9.3f} dur={(b-a)/1e6:9.3f}")


def stage_call(t, tid):
    if tid == MAIN_TID:
        if T0 <= t < T1:
            return "target_send", "main"
        return "main_other", "main"
    if tid == DRAFT_TID:
        for n, a, b in DRAFT_WINDOWS:
            if a <= t < b:
                return n, "draft"
        return "draft_other", "draft"
    for n, a, b in DRAFT_WINDOWS:
        if a <= t < b:
            return n, "helper"
    return "other", "helper"


# ---------------------------------------------------------------- runtime APIs
runtime = []  # (start, end, tid, corr, api)
launches = {}  # corr -> (stage, thread_class, api, start, dur)
for a, b, tid, corr, idx in conn.execute(
    "select start,end,globalTid,correlationId,nameId from CUPTI_ACTIVITY_KIND_RUNTIME"
):
    api = nm(idx)
    st, tc = stage_call(a, tid)
    runtime.append((a, b, tid, corr, api, st, tc))
    launches[corr] = (st, tc, api, a, b - a)

# ---------------------------------------------------------------- kernels
CATS = [
    ("nccl_broadcast", re.compile(r"nccl.*broadcast", re.I)),
    ("nccl_allgather", re.compile(r"nccl.*allgather", re.I)),
    ("nccl_other", re.compile(r"nccl", re.I)),
    ("gemm", re.compile(r"nvjet|cutlass|gemm|matmul|xmma|h[bs]168|ampere", re.I)),
    ("attention", re.compile(r"flex_attention", re.I)),
    ("loss", re.compile(r"loss_forward_kernel|loss_backward_kernel", re.I)),
    ("optim_clip", re.compile(r"multi_tensor_apply|LpNorm", re.I)),
    ("cat_copy", re.compile(r"CatArrayBatchedCopy|direct_copy_kernel|elementwise_kernel", re.I)),
]


def classify(kernel):
    for name, pat in CATS:
        if pat.search(kernel):
            return name
    return "other"


kernels = []  # dicts
for a, b, corr, idx, dev, proc, stream in conn.execute(
    "select start,end,correlationId,demangledName,deviceId,globalPid,streamId "
    "from CUPTI_ACTIVITY_KIND_KERNEL"
):
    if proc >> 24 != MAIN_TID >> 24:
        continue
    kname = nm(idx)
    launch = launches.get(corr)
    if launch is not None:
        st, tc, api, lstart, ldur = launch
    else:
        st, tc, api, lstart, ldur = "unknown", "unknown", "unknown", a, 0
    # helper-thread launches outside NVTX windows fall back to kernel time windows
    if st in ("other", "draft_other", "main_other"):
        for n, wa, wb in DRAFT_WINDOWS:
            if wa <= a < wb:
                st = n
                break
        else:
            if T0 <= a < T1:
                st = "target_send"
    cat = classify(kname)
    kernels.append(
        dict(start=a, end=b, dur=b - a, corr=corr, name=kname, stream=stream,
             stage=st, thread=tc, api=api, cat=cat, lstart=lstart)
    )

print("\n=== GPU kernels: union ms by stage / category / stream ===")
agg = collections.defaultdict(lambda: [0, 0.0])
for k in kernels:
    key = (k["stage"], k["cat"], k["stream"])
    agg[key][0] += 1
    agg[key][1] += k["dur"] / 1e6
for key in sorted(agg, key=lambda k: -agg[k][1])[:50]:
    print(f"{agg[key][1]:9.3f} ms  n={agg[key][0]:5d}  stage={key[0]:12} stream={key[2]:4} cat={key[1]}")

print("\n=== kernel union per stage (all streams) ===")
for stage in ("collect", "train", "prepare", "target_send", "other", "unknown"):
    ks = [k for k in kernels if k["stage"] == stage]
    if not ks:
        continue
    print(f"{stage:12} n={len(ks):5d} union={ms([(k['start'], k['end']) for k in ks]):9.3f} ms")

# ---------------------------------------------------------------- overlap metrics
nccl_all = [(k["start"], k["end"]) for k in kernels if k["cat"].startswith("nccl")]
nccl_in_target = intersect(nccl_all, [TARGET])
nccl_bcast_in_target = intersect(
    [(k["start"], k["end"]) for k in kernels if k["cat"] == "nccl_broadcast"], [TARGET]
)
nccl_ag_in_target = intersect(
    [(k["start"], k["end"]) for k in kernels if k["cat"] == "nccl_allgather"], [TARGET]
)
train_win = (marks["train"][0], marks["train"][1])
train_stream92 = [
    (k["start"], k["end"]) for k in kernels
    if k["stream"] == 92 and train_win[0] <= k["start"] < train_win[1]
]
train_stage = [(k["start"], k["end"]) for k in kernels if k["stage"] == "train"]
gemm_train = [(k["start"], k["end"]) for k in kernels if k["stage"] == "train" and k["cat"] == "gemm"]
gemm_stream92 = [
    (k["start"], k["end"]) for k in kernels
    if k["stream"] == 92 and train_win[0] <= k["start"] < train_win[1] and k["cat"] == "gemm"
]
attn_train = [(k["start"], k["end"]) for k in kernels if k["stage"] == "train" and k["cat"] == "attention"]
loss_train = [(k["start"], k["end"]) for k in kernels if k["stage"] == "train" and k["cat"] == "loss"]
optim_train = [(k["start"], k["end"]) for k in kernels if k["stage"] == "train" and k["cat"] == "optim_clip"]
other_train = [(k["start"], k["end"]) for k in kernels if k["stage"] == "train" and k["cat"] == "other"]

print("\n=== overlap metrics ===")
print(f"target_wall                 {ms([TARGET]):9.3f} ms")
print(f"nccl_in_target (union)      {ms(nccl_in_target):9.3f} ms  (broadcast {ms(nccl_bcast_in_target):.3f}, allgather {ms(nccl_ag_in_target):.3f})")
print(f"train_host                  {ms([train_win]):9.3f} ms")
print(f"train_gpu (stage)           {ms(train_stage):9.3f} ms")
print(f"train_gpu (stream 92)       {ms(train_stream92):9.3f} ms")
print(f"gemm (stage, nvjet)         {ms(gemm_train):9.3f} ms  (stream92 {ms(gemm_stream92):.3f})")
print(f"attention (train)           {ms(attn_train):9.3f} ms")
print(f"loss kernels (train)        {ms(loss_train):9.3f} ms")
print(f"optim/clip kernels (train)  {ms(optim_train):9.3f} ms")
print(f"other kernels (train)       {ms(other_train):9.3f} ms")
x_train = intersect(nccl_in_target, train_stage)
x_gemm = intersect(nccl_in_target, gemm_train)
print(f"nccl x train_gpu            {ms(x_train):9.3f} ms  R2 = {ms(x_train)/max(ms(train_stage),1e-9):.4f}")
print(f"nccl x gemm                 {ms(x_gemm):9.3f} ms  R1 = {ms(x_gemm)/max(ms(gemm_train),1e-9):.4f}")
# NCCL kernels active while train window is running (by execution interval)
nccl_during_train = intersect(nccl_all, [train_win])
print(f"nccl active in train window {ms(nccl_during_train):9.3f} ms (any stream)")
# per-collect/prepare
for n, a, b in DRAFT_WINDOWS:
    if n == "train":
        continue
    print(f"nccl active in {n:8}    {ms(intersect(nccl_all, [(a,b)])):9.3f} ms")
print(f"nccl after prepare to T1    {ms(intersect(nccl_all, [(marks['prepare'][1], T1)])):9.3f} ms")

# ordering
first_nccl = min((k for k in kernels if k["cat"].startswith("nccl")), key=lambda k: k["start"])
first_gemm = min((k for k in kernels if k["cat"] == "gemm" and k["stage"] == "train"), key=lambda k: k["start"])
first_train_kernel = min((k for k in kernels if k["stage"] == "train"), key=lambda k: k["start"])
print("\n=== ordering (ms relative to target_send start) ===")
print(f"first NCCL kernel          start={(first_nccl['start']-T0)/1e6:9.3f} stream={first_nccl['stream']} cat={first_nccl['cat']} dur={first_nccl['dur']/1e6:.3f}")
print(f"first draft kernel         start={(first_train_kernel['start']-T0)/1e6:9.3f} stream={first_train_kernel['stream']} cat={first_train_kernel['cat']} {first_train_kernel['name'][:60]}")
print(f"first draft GEMM           start={(first_gemm['start']-T0)/1e6:9.3f} stream={first_gemm['stream']} dur={first_gemm['dur']/1e6:.3f}")
# first NCCL after first GEMM
nccl_after = [k for k in kernels if k["cat"].startswith("nccl") and k["start"] > first_gemm["start"]]
print(f"NCCL kernels started after first draft GEMM: {len(nccl_after)}")
nccl_in_train_started = [k for k in kernels if k["cat"].startswith("nccl") and train_win[0] <= k["start"] < train_win[1]]
print(f"NCCL kernels started inside train window: {len(nccl_in_train_started)} (union {ms([(k['start'],k['end']) for k in nccl_in_train_started]):.3f} ms)")

# ---------------------------------------------------------------- GPU idle gaps
print("\n=== GPU idle gaps ===")
all_k = union([(k["start"], k["end"]) for k in kernels])
target_gaps = []
cur = T0
for a, b in union(intersect(all_k, [TARGET])):
    if a > cur:
        target_gaps.append((a - cur, cur, a))
    cur = max(cur, b)
if cur < T1:
    target_gaps.append((T1 - cur, cur, T1))
print(f"target window: GPU busy={ms(intersect(all_k,[TARGET])):.3f} ms idle={ms([TARGET])-ms(intersect(all_k,[TARGET])):.3f} ms")
for dur, a, b in sorted(target_gaps, reverse=True)[:12]:
    print(f"  idle {dur/1e6:8.3f} ms  from {(a-T0)/1e6:8.3f} to {(b-T0)/1e6:8.3f}")
train_gaps = []
cur = train_win[0]
for a, b in union(intersect([(k["start"], k["end"]) for k in kernels if k["stream"] == 92], [train_win])):
    if a > cur:
        train_gaps.append((a - cur, cur, a))
    cur = max(cur, b)
if cur < train_win[1]:
    train_gaps.append((train_win[1] - cur, cur, train_win[1]))
print(f"train stream92: busy={ms(intersect([(k['start'],k['end']) for k in kernels if k['stream']==92],[train_win])):.3f} ms idle={ms([train_win])-ms(intersect([(k['start'],k['end']) for k in kernels if k['stream']==92],[train_win])):.3f} ms")
for dur, a, b in sorted(train_gaps, reverse=True)[:10]:
    print(f"  stream92 idle {dur/1e6:8.3f} ms  from {(a-T0)/1e6:8.3f} to {(b-T0)/1e6:8.3f}")

# host launch gaps on draft stream during train window
launch_times = sorted(
    k["lstart"] for k in kernels
    if k["stream"] == 92 and train_win[0] <= k["lstart"] < train_win[1]
)
lgaps = [(launch_times[i + 1] - launch_times[i], launch_times[i], launch_times[i + 1])
         for i in range(len(launch_times) - 1)]
print(f"draft stream host launch gaps: n={len(lgaps)} >1ms={sum(1 for g in lgaps if g[0] > 1e6)} total>1ms={sum(g[0] for g in lgaps if g[0]>1e6)/1e6:.3f} ms")
for dur, a, b in sorted(lgaps, reverse=True)[:10]:
    print(f"  launch gap {dur/1e6:8.3f} ms at {(a-T0)/1e6:8.3f} -> {(b-T0)/1e6:8.3f}")

# ---------------------------------------------------------------- runtime API breakdown
print("\n=== runtime API by stage/thread (top 30 by total) ===")
api_agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
for a, b, tid, corr, api, st, tc in runtime:
    key = (st, tc, api)
    e = api_agg[key]
    e[0] += 1
    e[1] += (b - a) / 1e6
    e[2] = max(e[2], (b - a) / 1e6)
for k in sorted(api_agg, key=lambda k: -api_agg[k][1])[:35]:
    v = api_agg[k]
    print(f"{v[1]:9.3f} ms max={v[2]:8.3f} n={v[0]:6d} stage={k[0]:14} thr={k[1]:6} {k[2]}")

print("\n=== memory allocation APIs (cudaMalloc / cudaFree / cudaMallocAsync / cudaHostAlloc) ===")
mem_pat = re.compile(r"cudaMalloc|cudaFree|cudaHostAlloc|cudaMallocHost|cudaFreeHost|cudaMemPool|cuMemAlloc|cuMemFree", re.I)
mem_agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
mem_calls = []
for a, b, tid, corr, api, st, tc in runtime:
    if mem_pat.search(api):
        e = mem_agg[(st, tc, api)]
        e[0] += 1
        e[1] += (b - a) / 1e6
        e[2] = max(e[2], (b - a) / 1e6)
        mem_calls.append(dict(start=a, end=b, dur=(b - a) / 1e6, stage=st, thread=tc, api=api, tid=tid))
for k in sorted(mem_agg, key=lambda k: -mem_agg[k][1]):
    v = mem_agg[k]
    print(f"{v[1]:9.3f} ms max={v[2]:8.3f} n={v[0]:5d} stage={k[0]:14} thr={k[1]:6} {k[2]}")
# concurrent allocation overlap between threads
mains = [c for c in mem_calls if c["thread"] == "main"]
drafts = [c for c in mem_calls if c["thread"] != "main"]
pairs = []
for x in mains:
    for y in drafts:
        ov = min(x["end"], y["end"]) - max(x["start"], y["start"])
        if ov > 0:
            pairs.append((ov / 1e6, x, y))
print(f"concurrent alloc calls: main-target vs draft-thread overlapping pairs={len(pairs)} total_overlap={sum(p[0] for p in pairs):.3f} ms")
for ov, x, y in sorted(pairs, reverse=True)[:8]:
    print(f"  overlap {ov:8.3f} ms target({x['api']} {x['dur']:.3f}ms @{(x['start']-T0)/1e6:.3f}) vs draft({y['api']} {y['dur']:.3f}ms @{(y['start']-T0)/1e6:.3f})")
# target alloc calls inside train window
in_train = [c for c in mains if train_win[0] <= c["start"] < train_win[1]]
print(f"target_send alloc calls started inside train window: n={len(in_train)} total={sum(c['dur'] for c in in_train):.3f} ms")

print("\n=== sync APIs by stage/thread ===")
sync_pat = re.compile(r"cudaStreamSynchronize|cudaDeviceSynchronize|cudaEventSynchronize|cudaEventQuery|cudaStreamWaitEvent", re.I)
sync_agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
sync_calls = []
for a, b, tid, corr, api, st, tc in runtime:
    if sync_pat.search(api):
        e = sync_agg[(st, tc, api)]
        e[0] += 1
        e[1] += (b - a) / 1e6
        e[2] = max(e[2], (b - a) / 1e6)
        sync_calls.append(dict(start=a, end=b, dur=(b - a) / 1e6, stage=st, thread=tc, api=api, tid=tid))
for k in sorted(sync_agg, key=lambda k: -sync_agg[k][1]):
    v = sync_agg[k]
    print(f"{v[1]:9.3f} ms max={v[2]:8.3f} n={v[0]:5d} stage={k[0]:14} thr={k[1]:6} {k[2]}")
print("top individual sync calls:")
for c in sorted(sync_calls, key=lambda c: -c["dur"])[:15]:
    print(f"  {c['dur']:8.3f} ms at {(c['start']-T0)/1e6:8.3f} stage={c['stage']:12} thr={c['thread']:6} {c['api']}")

# sync table
print("\n=== CUPTI synchronization activity table ===")
sync_types = {r[0]: r[2] for r in conn.execute("select * from ENUM_CUPTI_SYNC_TYPE")}
sync_tbl = collections.defaultdict(lambda: [0, 0.0, 0.0])
for a, b, stype, corr in conn.execute(
    "select start,end,syncType,correlationId from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"
):
    launch = launches.get(corr)
    stage = launch[0] if launch else "unknown"
    e = sync_tbl[(sync_types.get(stype, str(stype)), stage)]
    e[0] += 1
    e[1] += (b - a) / 1e6
    e[2] = max(e[2], (b - a) / 1e6)
for k in sorted(sync_tbl, key=lambda k: -sync_tbl[k][1]):
    v = sync_tbl[k]
    print(f"{v[1]:9.3f} ms max={v[2]:8.3f} n={v[0]:5d} type={k[0]:18} stage={k[1]}")

# ---------------------------------------------------------------- memcpy
print("\n=== memcpy by kind and stage ===")
kinds = {r[0]: r[2] for r in conn.execute("select * from ENUM_CUDA_MEMCPY_OPER")}
mc_agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
mc_calls = []
for a, b, corr, kind, nbytes in conn.execute(
    "select start,end,correlationId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY"
):
    launch = launches.get(corr)
    stage = launch[0] if launch else "unknown"
    tc = launch[1] if launch else "unknown"
    e = mc_agg[(kinds.get(kind, str(kind)), stage, tc)]
    e[0] += 1
    e[1] += (b - a) / 1e6
    e[2] += nbytes / 1e6
    e[3] = max(e[3], (b - a) / 1e6)
    mc_calls.append(dict(start=a, end=b, dur=(b - a) / 1e6, kind=kinds.get(kind, str(kind)),
                         stage=stage, thread=tc, bytes=nbytes, corr=corr))
for k in sorted(mc_agg, key=lambda k: -mc_agg[k][1])[:25]:
    v = mc_agg[k]
    print(f"{v[1]:9.3f} ms max={v[3]:8.3f} n={v[0]:5d} MB={v[2]:9.1f} kind={k[0]:16} stage={k[1]:12} thr={k[2]}")
print("top D2H memcpy calls:")
for c in sorted([c for c in mc_calls if c["kind"] == "Device-to-Host"], key=lambda c: -c["dur"])[:15]:
    print(f"  {c['dur']:8.3f} ms at {(c['start']-T0)/1e6:8.3f} stage={c['stage']:12} thr={c['thread']:6} bytes={c['bytes']}")
print("D2H during train: n=%d total=%.3f ms bytes=%.1f MB" % (
    len([c for c in mc_calls if c['kind']=='Device-to-Host' and c['stage']=='train']),
    sum(c['dur'] for c in mc_calls if c['kind']=='Device-to-Host' and c['stage']=='train'),
    sum(c['bytes'] for c in mc_calls if c['kind']=='Device-to-Host' and c['stage']=='train')/1e6))

# ---------------------------------------------------------------- cross-thread blocking
print("\n=== long host API calls (>10ms) overlapping calls on other threads (>1ms) ===")
long_calls = [r for r in runtime if (r[1] - r[0]) / 1e6 > 10.0]
pairs = []
for x in long_calls:
    for y in long_calls:
        if x[2] == y[2] or x[0] >= y[0]:
            continue
        ov = min(x[1], y[1]) - max(x[0], y[0])
        if ov > 1e6:
            pairs.append((ov / 1e6, x, y))
print(f"long calls: {len(long_calls)}, overlapping cross-thread pairs: {len(pairs)}")
for ov, x, y in sorted(pairs, reverse=True)[:20]:
    print(f"  overlap {ov:8.3f} ms | {x[5]:12} {x[4]} {(x[1]-x[0])/1e6:.3f}ms @{(x[0]-T0)/1e6:.3f} | {y[5]:12} {y[4]} {(y[1]-y[0])/1e6:.3f}ms @{(y[0]-T0)/1e6:.3f}")

# ---------------------------------------------------------------- draft train step breakdown
print("\n=== draft train kernel timeline (stream 92, train window) ===")
train_k = [k for k in kernels if k["stream"] == 92 and train_win[0] <= k["start"] < train_win[1]]
loss_fwd = [k for k in train_k if k["cat"] == "loss" and "forward" in k["name"]]
loss_bwd = [k for k in train_k if k["cat"] == "loss" and "backward" in k["name"]]
print(f"stream92 kernels in train window: {len(train_k)}; loss_forward={len(loss_fwd)} loss_backward={len(loss_bwd)}")
for k in sorted(loss_fwd + loss_bwd, key=lambda k: k["start"]):
    print(f"  {(k['start']-T0)/1e6:8.3f} dur={k['dur']/1e6:7.3f} {k['name'][:40]}")
# step boundaries from loss_backward or gaps
bounds = [train_win[0]] + [k["start"] for k in sorted(loss_fwd, key=lambda k: k["start"])]
# fallback: split train window into 10 equal host steps if loss_fwd count != 10
print("per-step aggregate (using loss_forward starts as boundaries):")
starts = [k["start"] for k in sorted(loss_fwd, key=lambda k: k["start"])]
if len(starts) >= 2:
    segs = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else train_win[1]
        segs.append((s, e))
    for i, (s, e) in enumerate(segs):
        ks = [k for k in train_k if s <= k["start"] < e]
        by = collections.defaultdict(float)
        for k in ks:
            by[k["cat"]] += k["dur"] / 1e6
        gaps = []
        cur = s
        for a, b in union([(k["start"], k["end"]) for k in ks]):
            if a > cur:
                gaps.append(a - cur)
            cur = max(cur, b)
        print(f"  step {i}: host_seg={(e-s)/1e6:7.3f} ms kernels={len(ks):4d} busy={ms([(k['start'],k['end']) for k in ks]):7.3f} "
              f"gemm={by['gemm']:6.3f} attn={by['attention']:6.3f} loss={by['loss']:6.3f} optim={by['optim_clip']:6.3f} other={by['other']:6.3f} idle_gaps={sum(gaps)/1e6:6.3f}")

# ---------------------------------------------------------------- streams
print("\n=== streams summary ===")
streams = collections.defaultdict(lambda: [0, 1e30, 0, collections.Counter()])
for k in kernels:
    s = streams[k["stream"]]
    s[0] += 1
    s[1] = min(s[1], k["start"])
    s[2] = max(s[2], k["end"])
    s[3][k["cat"]] += 1
for sid in sorted(streams):
    s = streams[sid]
    print(f"stream {sid:4}: n={s[0]:5d} first={(s[1]-T0)/1e6:8.3f} last={(s[2]-T0)/1e6:8.3f} cats={dict(s[3])}")

# ---------------------------------------------------------------- SVG timeline
if OUT_SVG is not None:
    def svg_escape(s):
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    colors = {
        "nccl_broadcast": "#e74c3c", "nccl_allgather": "#f39c12", "nccl_other": "#d35400",
        "gemm": "#2980b9", "attention": "#8e44ad", "loss": "#16a085",
        "optim_clip": "#27ae60", "cat_copy": "#7f8c8d", "other": "#95a5a6",
    }

    def render(fname, x0, x1, streams_to_show):
        W, H = 1500, 420
        left, right, top = 120, 30, 50
        lane_h = 55
        plot_w = W - left - right
        def X(t):
            return left + (t - x0) / (x1 - x0) * plot_w
        rows = len(streams_to_show) + 1
        height = top + rows * lane_h + 80
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" font-family="monospace" font-size="11">',
                 f'<rect width="{W}" height="{height}" fill="#ffffff"/>',
                 f'<text x="{left}" y="20" font-size="14">VIME V3 overlap target_send capture (relative ms)</text>']
        # host bands
        y = top
        parts.append(f'<text x="10" y="{y+18}">host NVTX</text>')
        for name, col in (("target_send", "#ecf0f1"), ("collect", "#f9e79f"), ("train", "#aed6f1"), ("prepare", "#d5f5e3")):
            a, b, _ = marks[name]
            xa, xb = X(max(a, x0)), X(min(b, x1))
            if xb > xa:
                parts.append(f'<rect x="{xa:.1f}" y="{y}" width="{max(0.5,xb-xa):.1f}" height="{lane_h-8}" fill="{col}" stroke="#555"/>')
                parts.append(f'<text x="{xa+2:.1f}" y="{y+14}">{name}</text>')
        # axis ticks
        y_axis = top + rows * lane_h + 10
        step = max(100, int((x1 - x0) / 15))
        t = (int(x0) // step) * step
        while t <= x1:
            if t >= x0:
                xx = X(t)
                parts.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{y_axis}" stroke="#eee"/>')
                parts.append(f'<text x="{xx-15:.1f}" y="{y_axis+14}">{int(t)}</text>')
            t += step
        for i, sid in enumerate(streams_to_show):
            y = top + (i + 1) * lane_h
            parts.append(f'<text x="10" y="{y+18}">stream {sid}</text>')
            parts.append(f'<rect x="{left}" y="{y}" width="{plot_w}" height="{lane_h-8}" fill="#fafafa" stroke="#ddd"/>')
            ks = [k for k in kernels if k["stream"] == sid and k["end"] >= x0 and k["start"] <= x1]
            for k in sorted(ks, key=lambda k: k["start"]):
                xa = X(max(k["start"], x0))
                xb = X(min(k["end"], x1))
                parts.append(f'<rect x="{xa:.2f}" y="{y+3}" width="{max(0.6, xb-xa):.2f}" height="{lane_h-14}" fill="{colors.get(k["cat"], "#999")}" stroke="none"/>')
            # mark first NCCL and first GEMM on top lane
        if streams_to_show:
            y = top + lane_h
            for label, k, col in (("first NCCL", first_nccl, "#c0392b"), ("first draft GEMM", first_gemm, "#1f4e79")):
                tt = (k["start"] - T0) / 1e6
                if x0 <= tt <= x1:
                    xx = X(tt)
                    parts.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{y_axis}" stroke="{col}" stroke-dasharray="4,2"/>')
                    parts.append(f'<text x="{xx+2:.1f}" y="{top+12}" fill="{col}">{label} @{tt:.0f}ms</text>')
        # legend
        ly = y_axis + 30
        lx = left
        for cat, col in colors.items():
            parts.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{col}"/>')
            parts.append(f'<text x="{lx+16}" y="{ly}">{cat}</text>')
            lx += 110
        parts.append("</svg>")
        Path(fname).write_text("\n".join(parts))
        print(f"wrote {fname}")

    render(str(OUT_SVG), 0, (T1 - T0) / 1e6, [60, 64, 68, 92])
    zoom = OUT_SVG.with_name(OUT_SVG.stem + "_train_zoom.svg")
    render(str(zoom), 2600, 5000, [60, 64, 68, 92])

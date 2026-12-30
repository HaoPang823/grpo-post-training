import re,ast,sys
def parse(p):
    txt=open(p,encoding="utf-8",errors="replace").read()
    txt=re.sub(r"\x1b\[[0-9;]*m","",txt)
    out={}
    for m in re.finditer(r"perf (\d+): (\{)", txt):
        i=m.end()-1; depth=0
        for j in range(i,len(txt)):
            if txt[j]=='{': depth+=1
            elif txt[j]=='}':
                depth-=1
                if depth==0:
                    s=txt[i:j+1]; break
        else: continue
        try: d=ast.literal_eval(s)
        except Exception: continue
        out.setdefault(m.group(1),{}).update(d)
    return out
p=sys.argv[1]
keys=("perf/log_probs_time","perf/step_time","perf/train_time","perf/train_wait_time","perf/draft_save_time","perf/draft_train_time","perf/actor_train_time","perf/save_model_time","perf/ref_log_probs_time","perf/draft_collect_time")
for step,d in sorted(parse(p).items(), key=lambda x:int(x[0])):
    print("step",step,{k:round(d[k],2) for k in keys if k in d})

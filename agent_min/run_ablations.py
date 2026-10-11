"""The ablation driver: one component per comparison, each isolating a single design decision.

Five comparisons, matching the plan "add one component, run one comparison, then add the next":

  A architecture   react vs plan_execute        -- does committing to a plan help or hurt on this task?
  B tool count     search vs search+calculator  -- does tool SECRETION degrade when a second tool appears?
  C memory         off vs on                    -- do facts carried across tasks help the later hops?
  D loop control   fail-rate 0 vs 1             -- does the repeated-action detector fire, and is it
                                                   distinguishable from "ran out of steps"?
  E budget         tight vs loose               -- context management only matters if the budget binds

Every condition shells out to run_eval.py so there is exactly ONE implementation of the loop; a second
copy here would be free to disagree with it.  Set --dry-run to print the commands without running them.

Usage:
  python agent_min/run_ablations.py            # all five
  python agent_min/run_ablations.py --only A C
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(BASE, "runs", "agent_min", "ablations")

# tag -> extra CLI args.  Every condition differs from its partner in exactly ONE argument.
CONDITIONS = {
    "A_react":         ["--arch", "react", "--policies", "truncate", "--n", "12"],
    "A_plan_execute":  ["--arch", "plan_execute", "--policies", "truncate", "--n", "12"],
    "B_two_tools":     ["--arch", "react", "--tools", "search", "calculator", "--n", "12"],
    "B_one_tool":      ["--arch", "react", "--tools", "search", "--n", "12"],
    "C_memory_off":    ["--arch", "react", "--n", "24"],
    "C_memory_on":     ["--arch", "react", "--n", "24", "--memory"],
    "D_fail0":         ["--arch", "react", "--n", "12", "--max-steps", "6"],
    "D_fail1":         ["--arch", "react", "--n", "12", "--max-steps", "6", "--fail-rate", "1.0"],
    "E_budget_tight":  ["--arch", "react", "--n", "12", "--budget", "120", "--policies", "none", "truncate"],
    "E_budget_loose":  ["--arch", "react", "--n", "12", "--budget", "4000", "--policies", "none", "truncate"],
    "F_zeroshot":      ["--arch", "react", "--n", "12"],
    "F_fewshot":       ["--arch", "react", "--n", "12", "--demo"],
}
PAIRS = [("A", "A_react", "A_plan_execute"), ("B", "B_one_tool", "B_two_tools"),
         ("C", "C_memory_off", "C_memory_on"), ("D", "D_fail0", "D_fail1"),
         ("E", "E_budget_tight", "E_budget_loose"), ("F", "F_zeroshot", "F_fewshot")]

# ----------------------------------------------------------------------------------------------
# SET 2, on the EASY corpus (one lookup per question).
# Set 1 scored 0.00-0.21, and at that level every difference is inside noise -- the comparison cannot
# separate anything if the base capability is below the floor.  So: first establish a variant the model can
# solve, THEN ablate on it.  Two conditions are deliberately NOT re-run here: memory (it can only pay off
# when a later question reuses an earlier fact, which needs the multi-hop ordering) and budget (a one-hop
# task's context never grows enough to bind).  Those two keep their hard-set results.
EASY_CONDITIONS = {
    "A2_react_easy":        ["--arch", "react", "--difficulty", "easy", "--n", "12"],
    "A2_plan_execute_easy": ["--arch", "plan_execute", "--difficulty", "easy", "--n", "12"],
    "B2_two_tools_easy":    ["--arch", "react", "--difficulty", "easy", "--tools", "search", "calculator", "--n", "12"],
    "B2_one_tool_easy":     ["--arch", "react", "--difficulty", "easy", "--tools", "search", "--n", "12"],
    "D2_fail0_easy":        ["--arch", "react", "--difficulty", "easy", "--n", "12"],
    "D2_fail1_easy":        ["--arch", "react", "--difficulty", "easy", "--n", "12", "--fail-rate", "1.0"],
    "F2_zeroshot_easy":     ["--arch", "react", "--difficulty", "easy", "--n", "12"],
    "F2_fewshot_easy":      ["--arch", "react", "--difficulty", "easy", "--n", "12", "--demo"],
}
EASY_PAIRS = [("A2", "A2_react_easy", "A2_plan_execute_easy"), ("B2", "B2_one_tool_easy", "B2_two_tools_easy"),
              ("D2", "D2_fail0_easy", "D2_fail1_easy"), ("F2", "F2_zeroshot_easy", "F2_fewshot_easy")]


def run(tag, extra, dry):
    out = os.path.join(OUT, tag + ".json")
    log = os.path.join(OUT, tag + ".log")
    cmd = [sys.executable, "-u", os.path.join(HERE, "run_eval.py")] + extra + ["--out", out]
    print("  $ %s" % " ".join(cmd[1:]), flush=True)
    if dry:
        return None
    os.makedirs(OUT, exist_ok=True)
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=BASE)
    if rc != 0 or not os.path.exists(out):
        # No silent success: a condition that produced no JSON is a FAILED condition, not a zero score.
        print("    !! exit=%s and out exists=%s -- see %s" % (rc, os.path.exists(out), log), flush=True)
        return None
    with open(out, encoding="utf-8") as fh:
        return json.load(fh)


def summarize(tag, a_tag, b_tag, res):
    a, b = res.get(a_tag), res.get(b_tag)
    if not a or not b:
        print("  %-4s SKIPPED (a condition produced no result)" % tag)
        return
    print("  %-4s %-18s %-18s" % (tag, a_tag, b_tag))
    for policy in sorted(set(a["results"]) | set(b["results"])):
        ra = a["results"].get(policy, {}).get("agg", {})
        rb = b["results"].get(policy, {}).get("agg", {})
        if not ra and not rb:
            continue
        pa = ra.get("success", float("nan"))
        pb = rb.get("success", float("nan"))
        print("        policy=%-9s success %.2f -> %.2f  (%+.2f)   steps %.1f -> %.1f   peak %d -> %d"
              % (policy, pa, pb, pb - pa, ra.get("steps", 0), rb.get("steps", 0),
                 ra.get("peak_tokens", 0), rb.get("peak_tokens", 0)))
    fa = a["results"].get("truncate", {}).get("failures", {})
    fb = b["results"].get("truncate", {}).get("failures", {})
    if fa or fb:
        print("        failures  %s  ->  %s" % (fa, fb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="subset of A B C D E / A2 B2 D2 F2")
    ap.add_argument("--set", default="hard", choices=["hard", "easy"], help="which condition set to run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    conditions = CONDITIONS if args.set == "hard" else EASY_CONDITIONS
    pairs = PAIRS if args.set == "hard" else EASY_PAIRS

    res = {}
    for tag, extra in conditions.items():
        if args.only and tag.split("_")[0] not in args.only and tag[0] not in args.only:
            continue
        print("[run] %s" % tag, flush=True)
        res[tag] = run(tag, extra, args.dry_run)

    if args.dry_run:
        return 0
    print()
    print("=" * 78)
    for tag, a_tag, b_tag in pairs:
        if args.only and tag not in args.only:
            continue
        summarize(tag, a_tag, b_tag, res)
    print("=" * 78)
    print("Each pair differs in exactly one argument.  Read the failure taxonomy next to the score: a drop")
    print("with the same failures means the change made the model worse at the same thing, while a drop with")
    print("NEW failure labels means a different mechanism broke.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

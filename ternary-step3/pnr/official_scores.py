#!/usr/bin/env python3
"""Recompute the official KV260 scores of the hard-wired designs from Vivado's own reports (22 Nov 2026).

    python3 pnr/official_scores.py [OUT.json]       (from ternary-step3/; default pnr/out_vivado/official_scores.json)

For each design folder pnr/out_vivado/<design>/ written by judge.py / vivado.py, and each OFFICIAL placement directive
of its problem (judge.kv260_directives: five for hw16, three for hw64): Fmax = 1000 / (period - WNS) from
results_<directive>.txt, LUTs from util_<directive>.txt. Score = area x clock period in ns, area = max(LUTs, design
flip-flops / 2); the reports give all registers including the test wrapper's, so the script checks that LUTs exceed
half of even that upper bound (then area = LUTs exactly) and refuses otherwise. Official score = median over the
directives. Extra placements found in a folder (older runs) are listed but not used."""
import glob, json, os, re, statistics, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pnr"))
import judge
import vivado

DESIGNS = ["hw16_tree", "hw16_csel", "hw16_deepseek_pipe6", "hw16_cse_skew4",
           "hw64_tree", "hw64_csel", "hw64_cse_deep", "hw64_cse_skew4"]


def num(pattern, text):
    m = re.search(pattern, text)
    if not m:
        raise ValueError(f"not found: {pattern}")
    return float(m.group(1))


def design_scores(name):
    d = os.path.join(HERE, "pnr", "out_vivado", name)
    problem = name.split("_")[0]
    official = tuple(judge.PROBLEMS[problem].get("kv260_directives", vivado.DIRECTIVES))
    period = num(r"-period ([\d.]+)", open(os.path.join(d, "clock.xdc")).read())
    runs, extra = [], []
    for r in sorted(glob.glob(os.path.join(d, "results_*.txt"))):
        dirv = os.path.basename(r)[len("results_"):-4]
        if dirv not in official:
            extra.append(dirv)
            continue
        util = open(os.path.join(d, f"util_{dirv}.txt")).read()
        wns = num(r"wns (-?[\d.]+)", open(r).read())
        luts = int(num(r"\| CLB LUTs\s*\|\s*(\d+)", util))
        regs = int(num(r"\| CLB Registers\s*\|\s*(\d+)", util))
        if luts < regs / 2:
            raise SystemExit(f"{name} {dirv}: LUTs {luts} < registers/2 {regs / 2}: needs the design-only flip-flop count")
        ns = period - wns
        runs.append(dict(directive=dirv, luts=luts, all_registers=regs, wns_ns=wns, fmax_mhz=round(1000 / ns, 1),
                         score=round(luts * ns)))
    missing = [x for x in official if x not in [r["directive"] for r in runs]]
    if missing:
        raise SystemExit(f"{name}: missing official placements {missing}")
    med = statistics.median(r["score"] for r in runs)
    best = min(runs, key=lambda r: abs(r["score"] - med))
    return dict(design=name, problem=problem, period_ns=period, directives=list(official), runs=runs,
                score=round(med), luts=best["luts"], fmax_mhz=best["fmax_mhz"], unused_older_placements=extra)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "pnr", "out_vivado", "official_scores.json")
    res = [design_scores(n) for n in DESIGNS]
    for r in res:
        print(f"{r['design']:22s} {r['luts']:6d} LUTs  {r['fmax_mhz']:6.1f} MHz  score {r['score']:7d}  "
              f"(median of {len(r['runs'])})")
    json.dump(dict(tool="Vivado 2025.2", part="xck26-sfvc784-2LV-c", rule="score = max(LUTs, design FFs/2) x "
                   "clock period ns, median over the problem's placement directives", designs=res),
              open(out, "w"), indent=1)
    print(f"written {out}")


if __name__ == "__main__":
    main()

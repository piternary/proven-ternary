#!/usr/bin/env python3
"""Run a packaged design on the real KV260 over SSH and record the result (run from ternary-step3/).

    python3 board/run_board.py board/out/hw16_deepseek_pipe6            check + planted + sweep
    python3 board/run_board.py board/out/hw16_deepseek_pipe6 --no-sweep check + planted only
    python3 board/make_board.py hw16 designs/X.tdl --build --board      build, then this

Needs: the board on and reachable as `ssh kria` (key login, passwordless sudo; ~/.ssh/config),
and a package made by make_board.py --build (board/out/<design>/ternary-<problem>.tar.gz).
Another host: KV260_HOST=name python3 board/run_board.py ...

Steps (each must pass, or the run stops and says why):
  1. reach the board; copy the package and the current kv260_ternary.py to ~/runs/<design>/;
  2. load the bitstream (install.sh -> xmutil loadapp);
  3. `check` at 100 MHz: PC vectors, 200 new random vectors (formula recomputed on the board),
     5 self-test checksums. Must print ALL CORRECT;
  4. planted: the same check with a copy of expected.json where one vector bit and one
     checksum bit are flipped. Must FAIL at exactly those two places (proves the checker
     can say "wrong" on this design);
  5. sweep: raise the design clock from ~80% of Vivado's prediction in 10 MHz steps until
     results go wrong (stops at 2 failing steps or 85 C); clock set back to 100 MHz.
Results: board/out/<design>/board_result.json and board_run.log (with --no-sweep: board_result_nosweep.json
and board_run_nosweep.log, so a quick check never replaces a full run's record), and one line appended to
runs/board_results.jsonl (history of every board run).
The official score is NOT changed by this: it stays the worst-case static timing.
"""
import json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOST = os.environ.get("KV260_HOST", "kria")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
SWEEP_HI, SWEEP_STEP = 700, 10          # MHz; the clock planner is tested to 700
PLANT_VECTOR, PLANT_BIT, PLANT_SEED_INDEX = 7, 40, 2

PLANT_PY = """
import json
E = json.load(open("expected.json"))
i, o = E["vectors"][{v}]
E["vectors"][{v}] = [i, format(int(o, 16) ^ (1 << {b}), "x")]
s, n, h = E["selftest"][{k}]
E["selftest"][{k}] = [s, n, format(int(h, 16) ^ 1, "x")]
json.dump(E, open("expected.json", "w"))
print("planted: vector {v} output bit {b} flipped; self-test seed", s, "checksum bit 0 flipped")
"""


def ssh(cmd, timeout=600):
    return subprocess.run(SSH + [HOST, cmd], capture_output=True, text=True, timeout=timeout)


def predicted_mhz(out):
    """Vivado's worst-case fmax for the design clock, from clocks.txt (period - slack)."""
    try:
        for line in open(os.path.join(out, "clocks.txt")):
            m = re.search(r"CLOCK clk_out1\S* period ([\d.]+) slack (-?[\d.]+)", line)
            if m:
                return 1000.0 / (float(m.group(1)) - float(m.group(2)))
    except OSError:
        pass
    return None


def parse_sweep(text):
    rows = []
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+(OK|\d/3 WRONG)\s+(OK|WRONG)\s+(.*)$", line)
        if m:
            rows.append(dict(target=int(m.group(1)), actual=float(m.group(2)), measured=float(m.group(3)),
                             short_ok=m.group(4) == "OK", long_ok=m.group(5) == "OK", temps=m.group(6).strip()))
    m = re.search(r"SWEEP RESULT: highest correct (\S+) MHz; first failure (\S+) MHz", text)
    best = first_bad = None
    if m:
        best = None if m.group(1) == "None" else float(m.group(1))
        first_bad = None if m.group(2) == "None" else float(m.group(2))
    return rows, best, first_bad


def planted_caught(stdout, returncode, seed):
    """True only if the check failed at exactly the two planted places and nowhere else."""
    lines = stdout.splitlines()
    vec_bad = [l for l in lines if re.match(r"\s*vector \d+: WRONG", l)]
    st_bad = [l for l in lines if "self-test seed" in l and "WRONG" in l]
    return (returncode == 1 and "RESULT: ERRORS FOUND" in stdout
            and len(vec_bad) == 1 and f"vector {PLANT_VECTOR}: WRONG output, first differing bit {PLANT_BIT}" in vec_bad[0]
            and len(st_bad) == 1 and f"self-test seed {seed}," in st_bad[0]
            and any("200 new random vectors" in l and "all correct" in l for l in lines))


def run(out, sweep=True, log=print):
    out = os.path.abspath(out)
    pkg = os.path.join(out, "pkg")
    E = json.load(open(os.path.join(pkg, "expected.json")))
    app, name = E["app"], E["design"]
    tgz = os.path.join(out, f"{app}.tar.gz")
    rdir = f"runs/{name}"
    res = dict(design=name, problem=E["problem"], app=app, built=E["built"], host=HOST,
               date=time.strftime("%Y-%m-%d %H:%M"), check=None, planted_caught=None,
               sweep=None, fmax_board=None, first_failure=None, predicted_mhz=predicted_mhz(out))
    full = []

    def step(title, cmd, timeout=600):
        t0 = time.time()
        p = ssh(cmd, timeout)
        full.append(f"$ {cmd}\n{p.stdout}{p.stderr}(exit {p.returncode}, {time.time() - t0:.0f} s)\n")
        return p

    def finish(ok, why=""):
        res["ok"] = ok
        if why:
            res["stopped"] = why
            log(f"  STOPPED: {why}")
        # a run without the sweep must not replace the record of a full run (the released result file is the
        # last full run's; a --no-sweep check overwrote the hw16 700 MHz record on 22 Nov 2026)
        stem = "board_run" if sweep else "board_run_nosweep"
        rstem = "board_result" if sweep else "board_result_nosweep"
        open(os.path.join(out, stem + ".log"), "w").write("\n".join(full))
        json.dump(res, open(os.path.join(out, rstem + ".json"), "w"), indent=1)
        os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
        with open(os.path.join(HERE, "runs", "board_results.jsonl"), "a") as f:
            f.write(json.dumps({k: v for k, v in res.items() if k != "sweep"}) + "\n")
        return res

    log(f"{name} on the real KV260 ({HOST})")
    p = step("reach", "sudo -n true && echo reachable", 30)
    if "reachable" not in p.stdout:
        return finish(False, f"board not reachable as '{HOST}' (is it on and booted? try: ssh {HOST})"
                             + (f": {p.stderr.strip()[-200:]}" if p.stderr.strip() else ""))
    # 1. copy package + current board script
    step("mkdir", f"rm -rf {rdir} && mkdir -p {rdir}")
    r = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", tgz, os.path.join(HERE, "board", "kv260_ternary.py"),
                        f"{HOST}:{rdir}/"], capture_output=True, text=True, timeout=300)
    if r.returncode:
        return finish(False, "copy to board failed: " + r.stderr[-300:])
    p = step("unpack", f"cd {rdir} && tar xzf {app}.tar.gz && cp kv260_ternary.py {app}/ && echo unpacked")
    if "unpacked" not in p.stdout:
        return finish(False, "unpacking on the board failed")
    # 2. load
    sys.path.insert(0, os.path.join(HERE, "board"))
    import board_fan                                # our design has no fan signal: give the board
    board_fan.restore_at_exit()                     # k26-starter-kits back when this script ends
    p = step("load", f"cd {rdir}/{app} && sudo sh install.sh", 180)
    if f"{app}: loaded" not in p.stdout:
        return finish(False, "loading the bitstream failed (xmutil loadapp); see board_run.log")
    log("  loaded on the FPGA")
    # 3. correctness at 100 MHz
    p = step("check", f"cd {rdir}/{app} && sudo python3 kv260_ternary.py check", 900)
    res["check"] = p.returncode == 0 and "ALL CORRECT on the real chip" in p.stdout
    for line in p.stdout.splitlines():
        if line.startswith("  manual") or "self-test seed" in line or line.startswith("RESULT"):
            log("  " + line.strip())
    if not res["check"]:
        return finish(False, "correctness check FAILED on the real chip")
    # 4. planted: the board checker must catch a flipped vector bit and a flipped checksum bit
    plant = PLANT_PY.format(v=PLANT_VECTOR, b=PLANT_BIT, k=PLANT_SEED_INDEX)
    p = step("planted", f"rm -rf /tmp/tern_planted && cp -r {rdir}/{app} /tmp/tern_planted && cd /tmp/tern_planted && "
                        f"python3 - <<'EOF'\n{plant}\nEOF\nsudo python3 kv260_ternary.py check", 900)
    seed = E["selftest"][PLANT_SEED_INDEX][0]
    caught = planted_caught(p.stdout, p.returncode, seed)
    res["planted_caught"] = caught
    log(f"  planted check (vector {PLANT_VECTOR} bit {PLANT_BIT}, seed {seed} checksum bit 0): "
        + ("both caught, nothing else flagged" if caught else "NOT caught correctly"))
    if not caught:
        return finish(False, "the board checker did not catch the planted errors exactly")
    # 5. sweep
    if sweep:
        pred = res["predicted_mhz"]
        lo = max(100, int((pred or 250) * 0.8) // 10 * 10)
        log(f"  sweep {lo}-{SWEEP_HI} MHz (Vivado worst-case prediction "
            + (f"{pred:.0f} MHz" if pred else "unknown") + ") ...")
        p = step("sweep", f"cd {rdir}/{app} && sudo python3 -u kv260_ternary.py sweep {lo} {SWEEP_HI} {SWEEP_STEP}", 3600)
        rows, best, first_bad = parse_sweep(p.stdout)
        res.update(sweep=rows, fmax_board=best, first_failure=first_bad, sweep_lo=lo)
        step("reset", f"cd {rdir}/{app} && sudo python3 kv260_ternary.py freq 100", 120)
        if p.returncode or not rows:
            return finish(False, "sweep did not complete; see board_run.log")
        if rows and not (rows[0]["short_ok"] and rows[0]["long_ok"]):
            return finish(False, f"already wrong at the sweep start ({lo} MHz): rerun lower by hand")
        hottest = max((float(t) for r in rows for t in re.findall(r"([\d.]+) C", r["temps"])), default=None)
        res["max_temp_c"] = hottest
        log(f"  real chip: correct up to {best:g} MHz"
            + (f", first wrong at {first_bad:g} MHz" if first_bad else f" (no failure up to {SWEEP_HI})")
            + (f"; {best / pred:.2f}x the worst-case prediction" if pred and best else "")
            + (f"; hottest sensor {hottest:.1f} C" if hottest else ""))
    log("BOARD RUN: PASS" + ("" if sweep else " (no sweep)"))
    return finish(True)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    os.chdir(HERE)
    res = run(args[0], sweep="--no-sweep" not in sys.argv, log=lambda m: print(m, flush=True))
    sys.exit(0 if res.get("ok") else 1)


if __name__ == "__main__":
    main()

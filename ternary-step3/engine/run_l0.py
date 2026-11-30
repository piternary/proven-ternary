#!/usr/bin/env python3
"""Run all 7 matrices of BitNet layer 0 on the KV260's four engines (milestone 3 bitstream) over SSH.

    python3 engine/run_l0.py        (from ternary-step3/; board on, `ssh kria`; package engine/out4 built)

Copies engine/out4/ternary-eng4.tar.gz, engine/eng_l0_board.py and engine/data/l0_all.npz (make it first with
engine/eng_l0.py prepare) to ~/runs/eng/l0/ on the board, loads the bitstream (install.sh), runs
`sudo python3 eng_l0_board.py`, and saves engine/out4/l0_result.json + l0_run.log; appends a line to
runs/eng_results.jsonl. Exit 0 only if the board run passed. Written 19 Nov 2026."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOST = os.environ.get("KV260_HOST", "kria")
OUT = os.path.join(HERE, "engine", "out4")
APP = "ternary-eng4"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]


def run(log=print):
    files = [os.path.join(OUT, f"{APP}.tar.gz"), os.path.join(HERE, "engine", "eng_l0_board.py"),
             os.path.join(HERE, "engine", "data", "l0_all.npz")]
    for f in files:
        if not os.path.exists(f):
            log(f"missing {os.path.relpath(f, HERE)} (build with engine/build_eng.py --engines 4; data with engine/eng_l0.py prepare)")
            return False
    if subprocess.run(SSH + ["true"], capture_output=True).returncode:
        log(f"board not reachable as {HOST}")
        return False
    t0 = time.time()
    subprocess.run(SSH + ["mkdir -p runs/eng && sudo rm -rf runs/eng/l0 && mkdir runs/eng/l0"], check=True)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes"] + files + [f"{HOST}:runs/eng/l0/"], check=True)
    sys.path.insert(0, os.path.join(HERE, "board"))
    import board_fan                                # our design has no fan signal: give the board
    board_fan.restore_at_exit()                     # k26-starter-kits back when this script ends
    cmd = (f"cd runs/eng/l0 && tar xzf {APP}.tar.gz && cp eng_l0_board.py l0_all.npz {APP}/ && cd {APP} && "
           "sudo sh install.sh >/dev/null && sudo python3 -B eng_l0_board.py")
    p = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=3600)
    out = p.stdout + p.stderr
    open(os.path.join(OUT, "l0_run.log"), "w").write(out)
    for line in p.stdout.splitlines():
        log(line)
    if p.returncode and "LAYER 0 BOARD RUN" not in out:
        log("board run failed:\n" + p.stderr[-1500:])
        return False
    r = subprocess.run(SSH + [f"cat runs/eng/l0/{APP}/l0_result.json"], capture_output=True, text=True)
    if r.returncode == 0:
        res = json.loads(r.stdout)
        json.dump(res, open(os.path.join(OUT, "l0_result.json"), "w"), indent=1)
        with open(os.path.join(HERE, "runs", "eng_results.jsonl"), "a") as f:
            f.write(json.dumps(dict(what="layer0_all_matrices", **{k: res.get(k) for k in (
                "date", "engines", "clock_mhz", "fused_engine_us", "single_engine_us", "fused_host_c_us",
                "single_host_c_us", "gbytes_per_s", "ok")})) + "\n")
    log(f"  ({time.time() - t0:.0f} s)")
    return p.returncode == 0


if __name__ == "__main__":
    sys.exit(0 if run() else 1)

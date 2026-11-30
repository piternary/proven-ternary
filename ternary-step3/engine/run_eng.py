#!/usr/bin/env python3
"""Run the built ternary-engine package on the KV260 over SSH (host `kria`, or KV260_HOST).

    python3 engine/run_eng.py          (or: python3 engine/build_eng.py --board-only)

Copies engine/out/ternary-eng.tar.gz to ~/runs/eng/, loads the bitstream (install.sh), runs
`sudo python3 eng_board.py all`, and saves engine/out/board_result.json + board_run.log; appends a
line to runs/eng_results.jsonl. Written 18 Nov 2026."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOST = os.environ.get("KV260_HOST", "kria")
OUT = os.path.join(HERE, "engine", "out")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]


def run(log=print, app="ternary-eng", out=OUT):
    """Copy the package of build `app` (folder `out`) to the board, load it and run eng_board.py there."""
    OUT = out
    tgz = os.path.join(OUT, f"{app}.tar.gz")
    if not os.path.exists(tgz):
        log("no package: run python3 engine/build_eng.py first")
        return False
    if subprocess.run(SSH + ["true"], capture_output=True).returncode:
        log(f"board not reachable as {HOST}")
        return False
    t0 = time.time()
    subprocess.run(SSH + [f"mkdir -p runs/eng && sudo rm -rf runs/eng/{app}"], check=True)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", tgz, f"{HOST}:runs/eng/"], check=True)
    sys.path.insert(0, os.path.join(HERE, "board"))
    import board_fan                                # our design has no fan signal: give the board
    board_fan.restore_at_exit()                     # k26-starter-kits back when this script ends
    cmd = (f"cd runs/eng && tar xzf {app}.tar.gz && cd {app} && sudo sh install.sh >/dev/null && "
           "sudo python3 -B eng_board.py all")
    p = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=1800)
    out = p.stdout + p.stderr
    open(os.path.join(OUT, "board_run.log"), "w").write(out)
    for line in p.stdout.splitlines():
        log(line)
    if p.returncode and "ENGINE BOARD RUN" not in out:
        log("board run failed:\n" + p.stderr[-1500:])
        return False
    r = subprocess.run(SSH + [f"cat runs/eng/{app}/eng_result.json"], capture_output=True, text=True)
    if r.returncode == 0:
        res = json.loads(r.stdout)
        json.dump(res, open(os.path.join(OUT, "board_result.json"), "w"), indent=1)
        os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
        with open(os.path.join(HERE, "runs", "eng_results.jsonl"), "a") as f:
            f.write(json.dumps({k: res[k] for k in ("date", "engines", "clock_mhz", "engine_us", "beats_per_cycle",
                                                    "gbytes_per_s", "cpu", "ok") if k in res}) + "\n")
    log(f"  ({time.time() - t0:.0f} s)")
    return p.returncode == 0


if __name__ == "__main__":
    n = int(sys.argv[sys.argv.index("--engines") + 1]) if "--engines" in sys.argv else 1
    sys.exit(0 if run(app="ternary-eng" if n == 1 else f"ternary-eng{n}",
                      out=os.path.join(HERE, "engine", "out" if n == 1 else f"out{n}")) else 1)

#!/usr/bin/env python3
"""Log the KV260 module's power (INA260 on the SOM, 20 samples/s) on the board while a command runs on the PC.

    python3 board/power_run.py LABEL -- python3 engine/run_model.py --eng5

Writes board/out/power/LABEL.json: the power trace (board clock), the command's output, and a summary:
  idle   = median of the 10 s measured before the command starts,
  busy   = median of the longest stretch above idle + 0.4 W (the run's working phase),
  energy per token = busy power x the time per token the run reports (filled in by the caller).
The INA260 measures the SOM (Zynq, DDR, its regulators) at its 5 V input: not the carrier board, fan or wall socket.
"""
import json, os, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLER = r'''
import glob, sys, time
p = [h for h in glob.glob("/sys/class/hwmon/hwmon*") if open(h + "/name").read().startswith("ina260")][0] + "/power1_input"
f = open(sys.argv[1], "w", buffering=1)
while True:
    t = time.time(); f.write("%.3f %s\n" % (t, open(p).read().strip())); time.sleep(max(0.0, 0.05 - (time.time() - t)))
'''


def ssh(cmd, **kw):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "kria", cmd], capture_output=True, text=True, **kw)


def main():
    if "--" not in sys.argv or sys.argv.index("--") != 2:
        sys.exit(__doc__)
    label, cmd = sys.argv[1], sys.argv[3:]
    remote = f"/tmp/power_{label}.txt"
    r = ssh(f"cat > /tmp/power_sampler.py && (nohup python3 /tmp/power_sampler.py {remote} >/dev/null 2>&1 & echo $!)",
            input=SAMPLER)
    pid = r.stdout.strip()
    if not pid.isdigit():
        sys.exit(f"sampler did not start: {r.stdout} {r.stderr}")
    print(f"[power] sampler PID {pid} on the board; measuring idle for 10 s", flush=True)
    try:
        time.sleep(10)
        t0 = float(ssh("date +%s.%N").stdout)
        lines = []
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line); lines.append(line.rstrip("\n"))
        rc = proc.wait()
        t1 = float(ssh("date +%s.%N").stdout)
        time.sleep(3)
    finally:
        ssh(f"kill {pid}")
    raw = ssh(f"cat {remote} && rm -f {remote}").stdout.split("\n")
    trace = [(float(a), int(b) / 1e6) for a, b in (l.split() for l in raw if l.strip())]
    idle = statistics.median(p for t, p in trace if t < t0)
    run = [(t, p) for t, p in trace if t0 <= t <= t1]
    best, cur = [], []
    for t, p in run:
        if p > idle + 0.4:
            cur.append((t, p))
            if len(cur) > len(best):
                best = cur
        else:
            cur = []
    summ = {"label": label, "command": cmd, "exit_code": rc, "idle_W": round(idle, 3),
            "run_s": round(t1 - t0, 1), "run_mean_W": round(statistics.mean(p for t, p in run), 3),
            "busy_s": round(best[-1][0] - best[0][0], 1) if best else 0,
            "busy_median_W": round(statistics.median(p for t, p in best), 3) if best else None,
            "busy_max_W": round(max(p for t, p in best), 3) if best else None,
            "sensor": "INA260 on the K26 SOM 5 V input (hwmon ina260_u14), 20 Hz; not carrier, fan or wall"}
    os.makedirs(os.path.join(HERE, "out", "power"), exist_ok=True)
    out = os.path.join(HERE, "out", "power", f"{label}.json")
    json.dump({"summary": summ, "t0": t0, "t1": t1, "trace": trace, "output": lines}, open(out, "w"))
    print("[power] " + json.dumps(summ))
    print(f"[power] saved {out}")
    sys.exit(rc)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fair CPU baseline: bitnet.cpp's own 2-bit kernel (I2_S) on the KV260's four ARM Cortex-A53 cores, on the
same real layer (BitNet b1.58 2B-4T, layer 0 q_proj, 2560 x 2560, 14 tokens) the ternary engine computes.

    python3 engine/cpu_baseline/run_cpu_baseline.py           (board, host `kria` or KV260_HOST)
    python3 engine/cpu_baseline/run_cpu_baseline.py --local   (this PC; x86 takes bitnet.cpp's AVX2 path)
    ... --layer   all 7 matrices of layer 0 (engine/data/l0_all.npz, from engine/eng_l0.py), each checked row by row;
                  the per-token time of the layer = sum of the 7 medians (4 cores). Saves cpu_baseline_layer[_local].json

Exports w/x/y from engine/data/l0_qproj.npz, compiles bench_i2s.cpp with bitnet.cpp's src/ggml-bitnet-mad.cpp
(unchanged, commit in BITNET_COMMIT) on the target, checks every row of every token, and times the kernel on
1 core and all cores. Saves engine/out/cpu_baseline[_local].json. Written 18 Nov 2026."""
import json, os, shutil, subprocess, sys, tarfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.dirname(HERE)
HOST = os.environ.get("KV260_HOST", "kria")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
BITNET_COMMIT = "0b341e582afbf9e1011f24744b554c96a3477eb5"
FILES = ["bench_i2s.cpp", "busy_note.sh", "numpy_time.py", "stubs/ggml-bitnet.h", "stubs/ggml-quants.h", "stubs/ggml-cpu-impl.h",
         "bitnet-src/src/ggml-bitnet-mad.cpp", "bitnet-src/include/gemm-config.h"]
CXX = "g++ -O3 -march=native -fopenmp -Istubs -Ibitnet-src/include bench_i2s.cpp bitnet-src/src/ggml-bitnet-mad.cpp -o bench_i2s"
PROBE = ("uname -m; nproc; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null; "
         "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null; cat /proc/loadavg; "
         "pgrep -c -f '^/usr/bin/python3 /usr/bin/unattended-upgrade$' || true")


def stage(dst):
    os.makedirs(os.path.join(dst, "data"), exist_ok=True)
    for f in FILES:
        os.makedirs(os.path.dirname(os.path.join(dst, f)) or dst, exist_ok=True)
        shutil.copy(os.path.join(HERE, f), os.path.join(dst, f))
    Z = np.load(os.path.join(ENG, "data", "l0_qproj.npz"))
    w, x, y = Z["w"], Z["x"], Z["y"]
    assert w.min() >= -1 and w.max() <= 1 and x.min() >= -128 and x.max() <= 127
    w.astype(np.int8).tofile(os.path.join(dst, "data", "w.i8"))
    x.astype(np.int8).tofile(os.path.join(dst, "data", "x.i8"))
    y.astype(np.int32).tofile(os.path.join(dst, "data", "y.i32"))
    open(os.path.join(dst, "data", "shape.txt"), "w").write(f"{w.shape[0]} {w.shape[1]} {x.shape[0]}\n")


MATS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def stage_layer(dst):
    for f in FILES:
        os.makedirs(os.path.dirname(os.path.join(dst, f)) or dst, exist_ok=True)
        shutil.copy(os.path.join(HERE, f), os.path.join(dst, f))
    Z = np.load(os.path.join(ENG, "data", "l0_all.npz"))
    for m in MATS:
        d = os.path.join(dst, "data_" + m)
        os.makedirs(d, exist_ok=True)
        w, x, y = Z[m + ".w"], Z[m + ".x"], Z[m + ".y"]
        assert w.min() >= -1 and w.max() <= 1 and x.min() >= -128 and x.max() <= 127 and w.shape[1] % 128 == 0
        w.astype(np.int8).tofile(os.path.join(d, "w.i8"))
        x.astype(np.int8).tofile(os.path.join(d, "x.i8"))
        y.astype(np.int32).tofile(os.path.join(d, "y.i32"))
        open(os.path.join(d, "shape.txt"), "w").write(f"{w.shape[0]} {w.shape[1]} {x.shape[0]}\n")


def run_remote(work, cmd, local):
    if local:
        return subprocess.run(["bash", "-c", cmd], cwd=work, capture_output=True, text=True)
    tgz = os.path.join(HERE, "cpu_baseline.tar.gz")
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(work, arcname="cpu_baseline")
    subprocess.run(SSH + ["mkdir -p runs/eng && rm -rf runs/eng/cpu_baseline"], check=True)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", tgz, f"{HOST}:runs/eng/"], check=True)
    return subprocess.run(SSH + [f"cd runs/eng && tar xzf cpu_baseline.tar.gz && cd cpu_baseline && {cmd}"],
                          capture_output=True, text=True, timeout=3600)


def main_layer(local, reps=10):
    work = os.path.join(HERE, "work")
    shutil.rmtree(work, ignore_errors=True)
    stage_layer(work)
    benches = " && ".join(f"OMP_WAIT_POLICY=active OMP_PROC_BIND=close ./bench_i2s data_{m} {reps}" for m in MATS)
    cmd = f"{CXX} && {PROBE} && sh busy_note.sh sh -c '{benches}'"
    t0 = time.time()
    p = run_remote(work, cmd, local)
    if p.returncode:
        sys.exit("FAILED:\n" + p.stdout[-2000:] + p.stderr[-3000:])
    lines = p.stdout.strip().splitlines()
    js = [json.loads(l) for l in lines if l.startswith('{"R"')]
    if len(js) != len(MATS):
        sys.exit(f"expected {len(MATS)} results, got {len(js)}")
    probe = [l for l in lines if not l.startswith("{")]
    ok, per = True, {}
    print(f"bitnet.cpp I2_S kernel on {'PC' if local else HOST}, all 7 matrices of layer 0, 14 tokens x {reps} reps; "
          f"probe {probe}")
    for q in p.stderr.splitlines():
        if q.startswith("BUSY"):
            print("  " + q)
    for m, r in zip(MATS, js):
        exact = all(x["wrong_rows"] == 0 for x in r["runs"])
        pl = r["planted"]
        pok = pl["wrong_rows"] == 1 and pl["which"] == pl["row"] and pl["after_restore"] == 0 and pl.get("delta") == pl.get("delta_expected") != 0
        ok &= exact and pok
        best = {}
        for th in sorted({x["threads"] for x in r["runs"]}):
            cand = [x for x in r["runs"] if x["threads"] == th]
            best[th] = min(cand, key=lambda x: x["median_us"])
        per[m] = dict(R=r["R"], K=r["K"], exact=exact, planted_caught=pok,
                      **{f"t{th}": dict(variant=b["variant"], min_us=b["min_us"], median_us=b["median_us"]) for th, b in best.items()})
        top = max(best)
        print(f"  {m:9s} {r['R']:5d} x {r['K']:4d}: {'all rows exact' if exact else 'NOT EXACT'}, planted "
              f"{'caught' if pok else 'NOT caught'}; {top} cores min {best[top]['min_us']:.0f} us, median "
              f"{best[top]['median_us']:.0f} us ({best[top]['variant']}); 1 core median {best[1]['median_us']:.0f} us")
    top = max(int(k[1:]) for k in per["q_proj"] if k.startswith("t"))
    lay = {th: dict(min_us=round(sum(per[m][f"t{th}"]["min_us"] for m in MATS), 1),
                    median_us=round(sum(per[m][f"t{th}"]["median_us"] for m in MATS), 1)) for th in (1, top)}
    res = dict(date=time.strftime("%Y-%m-%d %H:%M"), target="PC" if local else HOST, probe=probe, reps=reps,
               bitnet_commit=BITNET_COMMIT, compile=CXX, omp="OMP_WAIT_POLICY=active OMP_PROC_BIND=close",
               matrices=per, layer_per_token=lay, cores=top, exact=ok, seconds=round(time.time() - t0))
    out = os.path.join(ENG, "out", "cpu_baseline_layer_local.json" if local else "cpu_baseline_layer.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"  layer 0, all 7 matrices, per token: {top} cores {lay[top]['median_us']:.0f} us (sum of medians; sum of "
          f"mins {lay[top]['min_us']:.0f}), 1 core {lay[1]['median_us']:.0f} us")
    print(f"saved {out}")
    print("CPU BASELINE (LAYER): " + ("PASS (exact)" if ok else "NOT EXACT / planted not caught"))
    sys.exit(0 if ok else 1)


def main():
    local = "--local" in sys.argv
    if "--layer" in sys.argv:
        head = subprocess.run(["git", "-C", os.path.join(HERE, "bitnet-src"), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        if head != BITNET_COMMIT:
            sys.exit(f"bitnet-src is at {head or '?'}, expected {BITNET_COMMIT}")
        return main_layer(local)
    reps = 20
    head = subprocess.run(["git", "-C", os.path.join(HERE, "bitnet-src"), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head != BITNET_COMMIT:
        sys.exit(f"bitnet-src is at {head or '?'}, expected {BITNET_COMMIT}")
    work = os.path.join(HERE, "work")
    shutil.rmtree(work, ignore_errors=True)
    stage(work)
    # threads spin between layers like llama.cpp's thread pool, instead of sleeping (OpenMP default)
    bench = f"OMP_WAIT_POLICY=active OMP_PROC_BIND=close ./bench_i2s data {reps}"
    # on the board: note what else is busy, then time numpy and the bitnet.cpp kernel
    cmd = f"{CXX} && {PROBE} && " + (bench if local else f"sh busy_note.sh sh -c 'python3 numpy_time.py && {bench}'")
    t0 = time.time()
    if local:
        p = subprocess.run(["bash", "-c", cmd], cwd=work, capture_output=True, text=True)
    else:
        tgz = os.path.join(HERE, "cpu_baseline.tar.gz")
        with tarfile.open(tgz, "w:gz") as tf:
            tf.add(work, arcname="cpu_baseline")
        subprocess.run(SSH + ["mkdir -p runs/eng && rm -rf runs/eng/cpu_baseline"], check=True)
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", tgz, f"{HOST}:runs/eng/"], check=True)
        p = subprocess.run(SSH + [f"cd runs/eng && tar xzf cpu_baseline.tar.gz && cd cpu_baseline && {cmd}"],
                           capture_output=True, text=True, timeout=1800)
    if p.returncode:
        sys.exit("FAILED:\n" + p.stdout[-2000:] + p.stderr[-3000:])
    lines = p.stdout.strip().splitlines()
    res = json.loads(lines[-1])
    numpy_cpu = None if local else json.loads(lines[-2])
    arch, ncpu, *rest = lines[:-2] if not local else lines[:-1]
    res["numpy"] = numpy_cpu
    res["quiet"] = [l for l in p.stderr.splitlines() if l.startswith("BUSY")]
    res.update(date=time.strftime("%Y-%m-%d %H:%M"), target="PC" if local else HOST, arch=arch,
               probe=rest, omp="OMP_WAIT_POLICY=active OMP_PROC_BIND=close", bitnet_commit=BITNET_COMMIT, compile=CXX, seconds=round(time.time() - t0))
    out = os.path.join(ENG, "out", "cpu_baseline_local.json" if local else "cpu_baseline.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"bitnet.cpp I2_S kernel on {res['target']} ({arch}, {res['cores']} cores), {res['R']} x {res['K']}, "
          f"{res['tokens']} tokens x {reps} reps; probe {rest}")
    for q in res["quiet"]:
        print("  " + q)
    if numpy_cpu:
        print(f"  numpy on the same cores, same window: float32 BLAS {numpy_cpu['float32_blas_us']:.0f} us, int32 {numpy_cpu['int32_us']:.0f} us")
    ok = True
    for r in res["runs"]:
        ex = r["wrong_rows"] == 0
        ok &= ex
        print(f"  {r['variant']:>12}, {r['threads']} thread(s): {'all rows exact' if ex else str(r['wrong_rows']) + ' WRONG rows, first ' + str(r['first_bad'])}"
              f"; min {r['min_us']:.0f} us, median {r['median_us']:.0f} us")
    pl = res["planted"]
    pok = pl["wrong_rows"] == 1 and pl["which"] == pl["row"] and pl["after_restore"] == 0 and pl.get("delta") == pl.get("delta_expected") != 0
    ok &= pok
    print(f"  planted: one weight of row {pl['row']} changed: "
          + (f"caught, only row {pl['row']} wrong; exact again after restore" if pok else f"NOT as expected {pl}"))
    print(f"saved {out}")
    print("CPU BASELINE: " + ("PASS (exact)" if ok else "NOT EXACT (see wrong rows)"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

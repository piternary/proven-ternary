#!/usr/bin/env python3
"""The whole-model CPU baseline: bitnet.cpp itself (llama.cpp + its I2_S kernels) generating text on the KV260's
4 ARM cores, with Microsoft's own GGUF of BitNet b1.58 2B4T. The fair end-to-end comparison for engine milestone 5.

    python3 engine/cpu_baseline/bitnet_e2e.py fetch    (PC: the GGUF, SHA-256 checked against Hugging Face's, and the
                                                        llama.cpp fork bitnet.cpp pins, as a GitHub tarball)
    python3 engine/cpu_baseline/bitnet_e2e.py build    (board: cmake from PyPI into ~/.local/lib/ternary-cmake -- no
                                                        system change -- then llama-completion and llama-bench, gcc, ~30 min)
    python3 engine/cpu_baseline/bitnet_e2e.py run      (board: llama-bench prompt 14 / generate 16 tokens on 4 threads,
                                                        and llama-completion greedy on the demo sentence; out/bitnet_e2e.json)

Versions: bitnet.cpp commit 1876a3e8 (27 Jan 2026) with its llama.cpp submodule Eddie-Wang1120/llama.cpp 1f86f058,
cmake 3.31.6 (PyPI, Feb 2025), GGUF microsoft/bitnet-b1.58-2B-4T-gguf (Dec 2025). (The kernel-only baseline uses
bitnet.cpp 0b341e58's ggml-bitnet-mad.cpp.)
Written 19 Nov 2026 (engine milestone 5)."""
import hashlib, json, os, re, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.dirname(HERE)
WORK = os.path.join(HERE, "e2e")            # NOT "work": run_cpu_baseline.py deletes work/ on every run
HOST = os.environ.get("KV260_HOST", "kria")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
GGUF_URL = "https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf"
# bitnet.cpp's last version before its July 2026 llama.cpp rework (that fork, isHuangXin/llama.cpp 390c3077, built
# with gcc on the A53 wrote "????" at 6.2 s per token: its I2_S path targets x86). January 2026 pins the original
# ARM-capable fork:
BITNET_COMMIT = "1876a3e8895f5f88f976760fdbc588c1eafa2d48"           # 27 Jan 2026, "[merge] submodule llama.cpp"
BITNET_URL = f"https://codeload.github.com/microsoft/BitNet/tar.gz/{BITNET_COMMIT}"
LLAMA_COMMIT = "1f86f058de0c3f4098dedae2ae8653c335c868a1"            # its submodule (Eddie-Wang1120/llama.cpp)
LLAMA_URL = f"https://codeload.github.com/Eddie-Wang1120/llama.cpp/tar.gz/{LLAMA_COMMIT}"
CMAKE = "cmake==3.31.6"
WHEELS = os.path.join(WORK, "wheels")             # the board has no internet: the wheel comes from the PC
GGUF = os.path.join(WORK, "ggml-model-i2_s.gguf")                  # as published (x86 I2_S layout)
GGUF_ARM = os.path.join(WORK, "ggml-model-i2_s-arm.gguf")          # repacked for ARM by gguf_i2s_arm.py
LLAMA_TGZ = os.path.join(WORK, f"llama.cpp-{LLAMA_COMMIT[:8]}.tar.gz")
BITNET_TGZ = os.path.join(WORK, f"BitNet-{BITNET_COMMIT[:8]}.tar.gz")
REMOTE = "runs/cpu_e2e"
PROMPT = "Ternary hardware can run AI with almost no multiplications."
UA = {"User-Agent": "python-urllib"}


def get(url, rng=None, tries=6):
    h = dict(UA)
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as f:
                d = f.read()
            if rng and len(d) != rng[1] - rng[0] + 1:
                raise IOError("short range")
            return d
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def hf_sha(url):
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    try:
        h = urllib.request.build_opener(NoRedirect).open(urllib.request.Request(url, method="HEAD", headers=UA)).headers
    except urllib.error.HTTPError as e:
        h = e.headers
    return (h.get("X-Linked-Etag") or "").strip('"'), int(h.get("X-Linked-Size") or 0)


def fetch():
    os.makedirs(WORK, exist_ok=True)
    if not (os.path.isdir(WHEELS) and any(f.startswith("cmake-3.31.6") for f in os.listdir(WHEELS))):
        subprocess.run([sys.executable, "-m", "pip", "download", CMAKE, "--platform", "manylinux2014_aarch64",
                        "--python-version", "3.10", "--only-binary=:all:", "--no-deps", "-d", WHEELS, "-q"], check=True)
    sha, size = hf_sha(GGUF_URL)
    if len(sha) != 64:
        sys.exit("no published SHA-256 for the GGUF")
    if not os.path.exists(GGUF):
        chunk = 1 << 20
        n = (size + chunk - 1) // chunk
        parts = os.path.join(WORK, "gguf.parts")
        os.makedirs(parts, exist_ok=True)

        def one(i):
            p = os.path.join(parts, f"{i:05d}")
            a, b = i * chunk, min((i + 1) * chunk, size) - 1
            if not (os.path.exists(p) and os.path.getsize(p) == b - a + 1):
                open(p + ".tmp", "wb").write(get(GGUF_URL, (a, b)))
                os.replace(p + ".tmp", p)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, range(n)))
        h = hashlib.sha256()
        with open(GGUF + ".part", "wb") as f:
            for i in range(n):
                d = open(os.path.join(parts, f"{i:05d}"), "rb").read()
                h.update(d)
                f.write(d)
        if h.hexdigest() != sha:
            sys.exit(f"GGUF SHA-256 MISMATCH ({h.hexdigest()} vs published {sha})")
        os.replace(GGUF + ".part", GGUF)
        for i in range(n):
            os.remove(os.path.join(parts, f"{i:05d}"))
        os.rmdir(parts)
    print(f"GGUF: {size:,} bytes, SHA-256 == Hugging Face's published {sha[:16]}...")
    for url, path, what in ((BITNET_URL, BITNET_TGZ, f"bitnet.cpp at {BITNET_COMMIT[:8]}"),
                            (LLAMA_URL, LLAMA_TGZ, f"its llama.cpp fork at {LLAMA_COMMIT[:8]}")):
        if not os.path.exists(path):
            open(path, "wb").write(get(url))
        print(f"{what}: {os.path.getsize(path):,} bytes, SHA-256 "
              f"{hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16]}... (GitHub tarball)")


def sh(cmd, timeout=None):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout)


def build():
    for f in (GGUF, LLAMA_TGZ, BITNET_TGZ):
        if not os.path.exists(f):
            sys.exit("run fetch first")
    src = os.path.join(HERE, "bitnet-src")
    sh(f"mkdir -p {REMOTE}")
    have = sh(f"sha256sum {REMOTE}/ggml-model-i2_s.gguf 2>/dev/null").stdout.split()[:1]
    want = hf_sha(GGUF_URL)[0]
    if have != [want]:
        print("copying the GGUF (1.19 GB) to the board", flush=True)
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", GGUF, f"{HOST}:{REMOTE}/"], check=True)
    whl = [os.path.join(WHEELS, f) for f in os.listdir(WHEELS) if f.startswith("cmake-3.31.6") and f.endswith(".whl")]
    if len(whl) != 1:
        sys.exit("cmake wheel missing: run fetch")
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", LLAMA_TGZ, BITNET_TGZ, whl[0], f"{HOST}:{REMOTE}/"], check=True)
    cmd = (f"set -e; cd {REMOTE} && rm -rf bitnet-src && mkdir bitnet-src && "
           f"tar xzf {os.path.basename(BITNET_TGZ)} --strip-components=1 -C bitnet-src && "
           "rm -rf bitnet-src/3rdparty/llama.cpp && mkdir -p bitnet-src/3rdparty/llama.cpp && "
           f"tar xzf {os.path.basename(LLAMA_TGZ)} --strip-components=1 -C bitnet-src/3rdparty/llama.cpp && "
           f"(test -x ~/.local/lib/ternary-cmake/cmake/data/bin/cmake || python3 -m pip install -q --no-index --target ~/.local/lib/ternary-cmake {os.path.basename(whl[0])}) && "
           "export PATH=~/.local/lib/ternary-cmake/cmake/data/bin:$PATH && cd bitnet-src && "
           # setup_env.py's code-generation step for BitNet-b1.58-2B-4T on arm64, as it runs it:
           "python3 utils/codegen_tl1.py --model bitnet_b1_58-3B --BM 160,320,320 --BK 64,128,64 --bm 32,64,32 "
           "> ../codegen.log 2>&1 && "
           "cmake -B build -DBITNET_ARM_TL1=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TOOLS=ON "
           "-DLLAMA_BUILD_COMMON=ON "
           # the fork turns on ARM dot-product instructions whenever the COMPILER supports them; the A53 (ARMv8.0)
           # has none ("Illegal instruction"), so both checks are preset to OFF: bitnet.cpp's plain NEON I2_S path,
           # the same one the kernel baseline (bench_i2s, -march=native) runs on this CPU
           "-DGGML_COMPILER_SUPPORT_DOTPROD=OFF -DCOMPILER_SUPPORTS_ARMV82_DOTPROD=OFF > ../cmake.log 2>&1 && "
           "T=$(cmake --build build --target help | grep -o 'llama-completion' | head -1); "
           "cmake --build build -j4 --target ${T:-llama-cli} llama-bench > ../build.log 2>&1 && ls -la build/bin")
    t0 = time.time()
    p = sh(cmd, timeout=7200)
    print(p.stdout[-1500:], p.stderr[-3000:])
    print(f"build {'OK' if p.returncode == 0 else 'FAILED'} ({(time.time() - t0) / 60:.0f} min)")
    return p.returncode == 0


def run():
    bin_ = f"{REMOTE}/bitnet-src/build/bin"
    m = f"{REMOTE}/ggml-model-i2_s-arm.gguf"
    have = sh(f"sha256sum {m} 2>/dev/null").stdout.split()[:1]
    want = hashlib.sha256(open(GGUF_ARM, "rb").read()).hexdigest()
    if have != [want]:
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", GGUF_ARM, f"{HOST}:{REMOTE}/"], check=True)
    probe = sh("cat /proc/loadavg; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").stdout.split()
    p1 = sh(f"{bin_}/llama-bench -m {m} -p 14 -n 16 -t 4 -r 5 -o json", timeout=1800)
    bench = json.loads(p1.stdout) if p1.returncode == 0 else None
    if bench is None:
        print(p1.stderr[-2000:])
    p2 = sh(f"{bin_}/llama-cli -m {m} -p '{PROMPT}' -n 16 --temp 0 -t 4 --verbose-prompt < /dev/null 2>&1", timeout=1800)
    out = p2.stdout
    line = [x for x in out.splitlines() if x.startswith(PROMPT)]
    text = line[0][len(PROMPT):] if line else None
    perf = {k: float(v) for k, v in re.findall(r"_perf_context_print:\s+(prompt eval|eval) time.*?\(\s*([\d.]+) ms per token", out)}
    res = dict(date=time.strftime("%Y-%m-%d %H:%M"), loadavg_before=probe[:3], cpu_khz=probe[-1], prompt=PROMPT,
               bench=[dict(n_prompt=b["n_prompt"], n_gen=b["n_gen"], avg_ts=b["avg_ts"], stddev_ts=b["stddev_ts"],
                           type_k=b.get("type_k"), model_type=b.get("model_type"), model_size=b.get("model_size"))
                      for b in (bench or [])],
               cli_text=text, cli_ms_per_token=perf)
    os.makedirs(os.path.join(ENG, "out"), exist_ok=True)
    json.dump(res, open(os.path.join(ENG, "out", "bitnet_e2e.json"), "w"), indent=1)
    open(os.path.join(ENG, "out", "bitnet_e2e_cli.log"), "w").write(out)
    for b in res["bench"]:
        what = "prompt" if b["n_prompt"] else "generation"
        print(f"  bitnet.cpp llama-bench, 4 threads, {what}: {b['avg_ts']:.2f} +- {b['stddev_ts']:.2f} tokens/s "
              f"({b['model_type']}, {b['model_size'] / 1e9:.2f} GB)")
    print(f"  llama-cli greedy: {PROMPT!r} -> {text!r}; ms per token {perf}")
    ref = json.load(open(os.path.join(ENG, "data", "model", "meta.json")))
    res["same_text_as_hf"] = text == ref["textA"]
    print(f"  same text as Hugging Face's model and the engines: {'yes' if res['same_text_as_hf'] else 'NO'}")
    json.dump(res, open(os.path.join(ENG, "out", "bitnet_e2e.json"), "w"), indent=1)
    ok = bool(res["bench"]) and text is not None
    print("BITNET.CPP WHOLE MODEL: " + ("PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["fetch"]:
        fetch()
    elif cmd == ["build"]:
        sys.exit(0 if build() else 1)
    elif cmd == ["run"]:
        sys.exit(0 if run() else 1)
    else:
        sys.exit(__doc__)

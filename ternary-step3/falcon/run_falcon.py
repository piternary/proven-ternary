#!/usr/bin/env python3
"""Run Falcon3-7B-Instruct-1.58bit on the KV260 over SSH, then audit everything on the PC. (7B milestone 1)

    python3 falcon/run_falcon.py --check     read-only look at the board: free disk, RAM, DMA (CMA) memory, kernel
                                             command line; says whether the 7B run can fit. Changes nothing.
    python3 falcon/run_falcon.py             (board on, `ssh kria`; engine/out5 package; falcon/data from
                                             falcon/model.py prepare, head, pack)

The four big files (eng_w5.bin 1332 MB, head_w.bin 403 MB, embed.bf16 805 MB, lm_head.bf16 805 MB) are copied to
~/runs/falcon/data/ (or $FALCON_BOARD_DATA, e.g. a USB stick) on the board only when their SHA-256 there differs from meta.json. The milestone 8 bitstream
(ternary-eng5) is loaded, falcon_board.py runs, board_out.npz comes back and falcon/audit.py recomputes everything.
Saves falcon/out/falcon_result.json + falcon_run.log; appends to runs/eng_results.jsonl. Exit 0 only if the board
run and the audit both pass. Written 20 Nov 2026."""
import json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "falcon"))
HOST = os.environ.get("KV260_HOST", "kria")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
DATA = os.path.join(HERE, "falcon", "data")
# where the 4 big files live on the board: the microSD (default) or e.g. a USB stick mounted at /mnt/ternary
# (FALCON_BOARD_DATA=/mnt/ternary/falcon-data; 20 Nov 2026). Absolute, or relative to the board's home folder.
BDATA = os.environ.get("FALCON_BOARD_DATA", "runs/falcon/data")
OUT = os.path.join(HERE, "falcon", "out")
PKG = os.path.join(HERE, "engine", "out5", "ternary-eng5.tar.gz")
APP = "ternary-eng5"
BIG = ["eng_w5.bin", "head_w.bin", "embed.bf16", "lm_head.bf16"]
SMALL = ["params.npz", "meta.json", "head.npz"]
CODE = [os.path.join(HERE, "falcon", f) for f in ("falcon_board.py", "host.py", "falcon_np.py", "falcon_host.c")] + \
       [os.path.join(HERE, "engine", f) for f in ("eng_model_board.py", "bitnet_np.py", "lm_head.py")]
SHA_KEY = {"eng_w5.bin": "eng_w5_sha256", "head_w.bin": "head_w_bin_sha256", "embed.bf16": "embed_bf16_sha256",
           "lm_head.bf16": "lm_head_bf16_sha256"}
CMA_ADVICE_MB = 1536     # boot setting to ask for: the board's boot layout caps the DMA area at ~1616 MiB (below)
# The ternary weights need 1316 MiB of the DMA (CMA) area (one buffer per layer), the result buffers a few MiB, the
# output layer's int8 rows 384 MiB: more than the board can reserve (its U-Boot puts the device tree at 0x0fff2000 and the
# ramdisk at 0x75b5a000, so the largest 16 MiB-aligned area below them is 0x10000000-0x75000000 = 1616 MiB). So the
# head engines take as many rows as fit and the ARM the rest (falcon_board.head_split). Minimum to run at all:
CMA_MIN_MIB = 1271 + 8 + 32 + 24 + 8


def cma_cap_mib(initrd_bytes, top=0x79000000, low=0x10000000, align=16 << 20):
    """The kernel reserves the DMA area (16 MiB aligned) below the ramdisk U-Boot loaded (it ended at 0x79000000 in the
    16 Nov boot log) and above the device tree at 0x0fff2000; the kernel image and swiotlb live elsewhere."""
    return ((top - initrd_bytes) // align * align - low) >> 20


def cma_advice(initrd_bytes):
    return min(1600, (cma_cap_mib(initrd_bytes) - 16) // 16 * 16)


def sh(cmd, **kw):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, **kw)


def check(log=print):
    """Read-only: what the board has vs what the 7B run needs; where its DMA (CMA) size is set."""
    if subprocess.run(SSH + ["true"], capture_output=True).returncode:
        log(f"board not reachable as {HOST}")
        return False
    out = sh(f"mkdir -p {BDATA} && df -m --output=avail {BDATA} | tail -1; grep -E 'MemTotal|MemAvailable|CmaTotal|CmaFree' /proc/meminfo; "
             "cat /proc/cmdline; ls /dev/dma_heap; du -sm ~/runs 2>/dev/null | tail -1").stdout
    log(out.rstrip())
    lines = out.splitlines()
    free_mb = int(lines[0].strip())
    mi = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in lines[1:5] if ":" in l}
    boot = sh("sudo -n dmesg 2>/dev/null | grep -m2 -E 'cma: |Reserved memory'; uname -r; "
              "dpkg-query -W -f='${Package} ${Version}\\n' flash-kernel 2>/dev/null; "
              "grep -E '^LINUX_KERNEL_CMDLINE' /etc/default/flash-kernel 2>/dev/null; "
              "ls /boot/firmware 2>/dev/null | tr '\\n' ' '; echo; "
              "strings /boot/firmware/boot.scr.uimg 2>/dev/null | grep -E 'cma=|setenv bootargs \" '; "
              "stat -c 'initrd %s bytes' /boot/initrd.img-$(uname -r)").stdout
    log("  boot setup (read-only):\n    " + boot.rstrip().replace("\n", "\n    "))
    have = sh("sha256sum " + " ".join(f"{BDATA}/{f}" for f in BIG) + " 2>/dev/null").stdout
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    missing = sum(os.path.getsize(os.path.join(DATA, f)) for f in BIG if meta[SHA_KEY[f]] not in have) // 2 ** 20
    ok_disk = free_mb > missing + 1500
    # CmaTotal decides, not CmaFree: file pages (e.g. after reading the model files) sit in the CMA area until an
    # allocation moves them out; the system's own use at boot is ~10 MiB (falcon_board measures it after dropping caches)
    ok_cma = mi.get("CmaTotal", 0) - 16 >= CMA_MIN_MIB
    import host as Hs
    import falcon_np as F
    split = Hs.head_split(mi.get("CmaTotal", 0) - 16 - 1271 - 4, F.VOCAB, F.H, len(meta["head_rows"]))
    rd = [int(l.split()[1]) for l in boot.splitlines() if l.startswith("initrd ")]
    advice = cma_advice(rd[0]) if rd else CMA_ADVICE_MB
    log(f"  disk: {free_mb} MB free, {missing} MB still to copy -> {'OK' if ok_disk else 'NOT ENOUGH (new microSD needed)'}")
    log(f"  DMA (CMA) memory: {mi.get('CmaTotal', 0)} MiB total, {mi.get('CmaFree', 0)} MiB free; the 7B run needs "
        f">= {CMA_MIN_MIB} MiB (+ ~16 the system uses) -> {'OK' if ok_cma else f'NOT ENOUGH (boot setting cma= must grow; ask for cma={advice}M)'}")
    if ok_cma:
        log("  output layer: " + ("all rows on the head engines" if split is None else
            f"{split[0]} rows per head engine, {F.VOCAB - sum(split)} rows on the ARM"))
    log(f"  RAM: {mi.get('MemTotal', 0)} MiB total, {mi.get('MemAvailable', 0)} MiB available")
    if rd:
        log(f"  estimate of the largest cma= this boot layout allows: {cma_cap_mib(rd[0])} MiB (U-Boot loaded the "
            f"ramdisk to end at 0x79000000 on 16 Nov; ask for at most {cma_advice(rd[0])}M)")
    return ok_disk and ok_cma


def run(log=print):
    t0 = time.time()
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    need = [PKG] + CODE + [os.path.join(DATA, f) for f in BIG + SMALL + ["ref.npz"]]
    for f in need:
        if not os.path.exists(f):
            log(f"missing {os.path.relpath(f, HERE)}")
            return False
    if not check(log):
        log("the board cannot hold the 7B run yet (see above); nothing was changed")
        return False
    sh(f"mkdir -p {BDATA}")
    for f in BIG:
        have = sh(f"sha256sum {BDATA}/{f} 2>/dev/null").stdout.split()
        if have[:1] != [meta[SHA_KEY[f]]]:
            log(f"  copying {f} ({os.path.getsize(os.path.join(DATA, f)) / 1e6:.0f} MB) to the board")
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", os.path.join(DATA, f), f"{HOST}:{BDATA}/{f}"],
                           check=True)
    subprocess.run(SSH + ["sudo rm -rf runs/falcon/pkg && mkdir -p runs/falcon/pkg"], check=True)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", PKG] + CODE + [os.path.join(DATA, f) for f in SMALL]
                   + [f"{HOST}:runs/falcon/pkg/"], check=True)
    bdir = sh(f"cd {BDATA} && pwd").stdout.strip()
    links = " ".join(f"{bdir}/{f}" for f in BIG)
    names = " ".join(os.path.basename(f) for f in CODE) + " " + " ".join(SMALL)
    sys.path.insert(0, os.path.join(HERE, "board"))
    import board_fan                                # our design has no fan signal: give the board
    board_fan.restore_at_exit()                     # k26-starter-kits back when this script ends
    cmd = (f"cd runs/falcon/pkg && tar xzf {APP}.tar.gz && cp {names} {APP}/ && ln -s {links} {APP}/ && cd {APP} && "
           "sudo sh install.sh >/dev/null && sudo python3 -B falcon_board.py")
    p = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=7200)
    os.makedirs(OUT, exist_ok=True)
    out = p.stdout + p.stderr
    open(os.path.join(OUT, "falcon_run.log"), "w").write(out)
    for line in p.stdout.splitlines():
        log(line)
    if "FALCON BOARD RUN" not in out:
        log("board run failed:\n" + p.stderr[-2000:])
        return False
    local = os.path.join(OUT, "board_out.npz")
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{HOST}:runs/falcon/pkg/{APP}/board_out.npz", local], check=True)
    res = json.loads(sh(f"cat runs/falcon/pkg/{APP}/falcon_result.json").stdout)
    log("audit on the PC:")
    import audit as AU
    ok_a, S = AU.audit(local, log=log)
    try:
        import model as MD
        tok = MD.tokenizer()
        res["text_generated"] = tok.decode(res["generated"])
        log(f"  the board wrote: {res['text_generated']!r}")
    except ImportError:
        log("  (tokenizers not on PYTHONPATH: text not decoded)")
    res["audit"] = S
    res["ok"] = bool(p.returncode == 0 and ok_a and "hardware checks ok" in out)
    res["date"] = time.strftime("%Y-%m-%d %H:%M")
    json.dump(res, open(os.path.join(OUT, "falcon_result.json"), "w"), indent=1, default=str)
    with open(os.path.join(HERE, "runs", "eng_results.jsonl"), "a") as f:
        f.write(json.dumps(dict(what="falcon7b_generation", date=res["date"], tokens_per_s=res.get("tokens_per_s"),
                                per_prompt_token_ms=res.get("per_prompt_token_ms"),
                                per_generated_token_ms=res.get("per_generated_token_ms"), tokens=res.get("generated"),
                                ok=res["ok"])) + "\n")
    log(f"  ({time.time() - t0:.0f} s)")
    log("FALCON 7B ON THE BOARD: " + ("PASS" if res["ok"] else "FAIL"))
    return res["ok"]


if __name__ == "__main__":
    sys.path.append(os.path.expanduser("~/.local/lib/ternary-demo"))      # tokenizers (to print the text)
    if "--check" in sys.argv:
        sys.exit(0 if check() else 1)
    sys.exit(0 if run() else 1)

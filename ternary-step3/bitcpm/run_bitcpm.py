#!/usr/bin/env python3
"""Run BitCPM-CANN-8B on the KV260 over SSH, then audit everything on the PC. (21 Nov 2026)

    python3 bitcpm/run_bitcpm.py --audit-only   PC audit of the last fetched board_out.npz (no board run)
    python3 bitcpm/run_bitcpm.py --check     read-only look at the board: free disk, RAM, DMA (CMA) memory; says whether
                                             the 8B run can fit. Changes nothing.
    PYTHONPATH=~/.local/lib/ternary-hf:~/.local/lib/ternary-demo python3 bitcpm/run_bitcpm.py
                                             (board on, `ssh kria`, USB stick mounted at /mnt/ternary; engine/out5
                                             package; /data/bitcpm/8b-board from bitcpm/bc_prep.py prepare, head, pack)

The four big files (eng_w5.bin ~1516 MB, head_w.bin 301 MB, embed.bf16 602 MB, lm_head.bf16 602 MB) are copied to
/mnt/ternary/bitcpm-data on the board (BITCPM_BOARD_DIR) only when their SHA-256 there differs from meta.json. The
milestone 8 bitstream (ternary-eng5) is loaded, bc_board.py runs, board_out.npz (written on the stick) comes back
and bitcpm/bc_audit.py recomputes everything. Saves bitcpm/out/bitcpm_result.json + bitcpm_run.log; appends to
runs/eng_results.jsonl. Exit 0 only if the board run and the audit both pass."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bitcpm"))
sys.path.insert(0, os.path.join(HERE, "engine"))
HOST = os.environ.get("KV260_HOST", "kria")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
DATA = os.environ.get("BITCPM_BOARD_DATA", "/data/bitcpm/8b-board")
BDATA = os.environ.get("BITCPM_BOARD_DIR", "/mnt/ternary/bitcpm-data")
OUT = os.path.join(HERE, "bitcpm", "out")
PKG = os.path.join(HERE, "engine", "out5", "ternary-eng5.tar.gz")
APP = "ternary-eng5"
BIG = ["eng_w5.bin", "head_w.bin", "embed.bf16", "lm_head.bf16"]
SMALL = ["params.npz", "meta.json", "head.npz"]
CODE = [os.path.join(HERE, "bitcpm", f) for f in ("bc_board.py", "bc_hostlib.py", "bc_np.py", "bc_host.c", "bc_prof.py")] + \
       [os.path.join(HERE, "engine", f) for f in ("eng_model_board.py", "bitnet_np.py", "lm_head.py")]
SHA_KEY = {"eng_w5.bin": "eng_w5_sha256", "head_w.bin": "head_w_bin_sha256", "embed.bf16": "embed_bf16_sha256",
           "lm_head.bf16": "lm_head_bf16_sha256"}


def audit_env(log=print):
    """The PC audit needs torch + tokenizers (pip --target folders, not system packages). Add the two folders the
    project uses if the imports fail; refuse BEFORE touching the board if they still fail (21 Nov 2026: a run started
    without PYTHONPATH did the whole board part, then crashed at the audit)."""
    for extra in ("~/.local/lib/ternary-hf", "~/.local/lib/ternary-demo"):
        d = os.path.expanduser(extra)
        if os.path.isdir(d) and d not in sys.path:
            sys.path.append(d)
    try:
        import torch, tokenizers  # noqa: F401
        return True
    except ImportError as e:
        log(f"the PC audit cannot run ({e}); install torch/tokenizers or set PYTHONPATH (see the docstring)")
        return False


def sh(cmd, **kw):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, **kw)


def need_mib(meta):
    """DMA memory the 8B run needs at least: the weight buffers (one per layer, 1 MiB aligned), result and x buffers,
    and the smallest split output layer (4 x 2048 rows + margin)."""
    import bc_np as F
    import bc_hostlib as Hs
    lay = {}
    for j in meta["jobs5"]:
        lay[j["l"]] = lay.get(j["l"], 0) + j["region"] * meta["engines"]
    w = sum(-(-b // 2 ** 20) for b in lay.values())
    return w, w + 8 + Hs.HEAD_MARGIN_MIB + 8 + -(-4 * 2048 * F.H // 2 ** 20)


def check(log=print):
    import bc_np as F
    import bc_hostlib as Hs
    if subprocess.run(SSH + ["true"], capture_output=True).returncode:
        log(f"board not reachable as {HOST}")
        return False
    if sh(f"findmnt -n {os.path.dirname(BDATA)}").returncode:
        log(f"{os.path.dirname(BDATA)} is not mounted on the board (USB stick: sudo mkdir -p /mnt/ternary && "
            "sudo mount -o noatime LABEL=ternary /mnt/ternary)")
        return False
    out = sh(f"mkdir -p {BDATA} && df -m --output=avail {BDATA} | tail -n 1; df -m --output=avail ~ | tail -n 1; "
             "grep -E 'MemTotal|MemAvailable|CmaTotal|CmaFree' /proc/meminfo").stdout
    log(out.rstrip())
    lines = out.splitlines()
    free_mb, home_mb = int(lines[0].strip()), int(lines[1].strip())
    mi = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in lines[2:6] if ":" in l}
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    have = sh("sha256sum " + " ".join(f"{BDATA}/{f}" for f in BIG) + " 2>/dev/null").stdout
    missing = sum(os.path.getsize(os.path.join(DATA, f)) for f in BIG if meta[SHA_KEY[f]] not in have) // 2 ** 20
    ok_disk = free_mb > missing + 1500 and home_mb > 100
    w, need = need_mib(meta)
    ok_cma = mi.get("CmaTotal", 0) - 16 >= need
    split = Hs.head_split(mi.get("CmaTotal", 0) - 16 - w - 4, F.VOCAB, F.H, len(meta["head_rows"]))
    log(f"  stick: {free_mb} MB free, {missing} MB still to copy (+ ~800 MB board_out.npz); microSD home: {home_mb} MB "
        f"free -> {'OK' if ok_disk else 'NOT ENOUGH'}")
    log(f"  DMA (CMA) memory: {mi.get('CmaTotal', 0)} MiB total; the 8B run needs >= {need} MiB ({w} for the ternary "
        f"weights) + ~16 the system uses -> {'OK' if ok_cma else 'NOT ENOUGH'}")
    if ok_cma:
        log("  output layer: " + ("all rows on the head engines" if split is None else
            f"{split[0]} rows per head engine, {F.VOCAB - sum(split)} rows on the ARM"))
    log(f"  RAM: {mi.get('MemTotal', 0)} MiB total, {mi.get('MemAvailable', 0)} MiB available")
    return ok_disk and ok_cma


def profile(log=print):
    """bc_prof.py on the board (same set-up and generation as the real run, phase timers; no audit, nothing recorded
    for one). The big files must already be on the stick (copied by a normal run)."""
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    for f in BIG:
        if sh(f"sha256sum {BDATA}/{f} 2>/dev/null").stdout.split()[:1] != [meta[SHA_KEY[f]]]:
            log(f"{f} on the board differs from meta.json: run a normal run first")
            return False
    subprocess.run(SSH + ["sudo rm -rf runs/bitcpm/pkg && mkdir -p runs/bitcpm/pkg"], check=True)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", PKG] + CODE + [os.path.join(DATA, f) for f in SMALL]
                   + [f"{HOST}:runs/bitcpm/pkg/"], check=True)
    links = " ".join(f"{BDATA}/{f}" for f in BIG)
    names = " ".join(os.path.basename(f) for f in CODE) + " " + " ".join(SMALL)
    sys.path.insert(0, os.path.join(HERE, "board"))
    import board_fan                                # our design has no fan signal: give the board
    board_fan.restore_at_exit()                     # k26-starter-kits back when this script ends
    cmd = (f"cd runs/bitcpm/pkg && tar xzf {APP}.tar.gz && cp {names} {APP}/ && ln -s {links} {APP}/ && cd {APP} && "
           "sudo sh install.sh >/dev/null && sudo python3 -B bc_prof.py " + " ".join(a for a in sys.argv[1:] if a.startswith("--spin=")))
    p = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=3600)
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "prof_run.log"), "w").write(p.stdout + p.stderr)
    for line in (p.stdout + p.stderr[-3000:]).splitlines():
        log(line)
    return "PROFILE DONE" in p.stdout


def run(log=print):
    t0 = time.time()
    if not audit_env(log):
        return False
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    need = [PKG] + CODE + [os.path.join(DATA, f) for f in BIG + SMALL + ["ref.npz"]]
    for f in need:
        if not os.path.exists(f):
            log(f"missing {f}")
            return False
    if not check(log):
        log("the board cannot hold the 8B run (see above); nothing was changed")
        return False
    for f in BIG:
        have = sh(f"sha256sum {BDATA}/{f} 2>/dev/null").stdout.split()
        if have[:1] != [meta[SHA_KEY[f]]]:
            log(f"  copying {f} ({os.path.getsize(os.path.join(DATA, f)) / 1e6:.0f} MB) to the board")
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", os.path.join(DATA, f), f"{HOST}:{BDATA}/{f}"],
                           check=True)
    subprocess.run(SSH + [f"sudo rm -rf runs/bitcpm/pkg {BDATA}/board_out.npz && mkdir -p runs/bitcpm/pkg"], check=True)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", PKG] + CODE + [os.path.join(DATA, f) for f in SMALL]
                   + [f"{HOST}:runs/bitcpm/pkg/"], check=True)
    links = " ".join(f"{BDATA}/{f}" for f in BIG)
    names = " ".join(os.path.basename(f) for f in CODE) + " " + " ".join(SMALL)
    sys.path.insert(0, os.path.join(HERE, "board"))
    import board_fan                                # our design has no fan signal: give the board
    board_fan.restore_at_exit()                     # k26-starter-kits back when this script ends
    cmd = (f"cd runs/bitcpm/pkg && tar xzf {APP}.tar.gz && cp {names} {APP}/ && ln -s {links} {APP}/ && cd {APP} && "
           "sudo sh install.sh >/dev/null && sudo python3 -B bc_board.py")
    p = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=7200)
    os.makedirs(OUT, exist_ok=True)
    out = p.stdout + p.stderr
    open(os.path.join(OUT, "bitcpm_run.log"), "w").write(out)
    for line in p.stdout.splitlines():
        log(line)
    if "BITCPM BOARD RUN" not in out:
        log("board run failed:\n" + p.stderr[-2000:])
        return False
    local = os.path.join(DATA, "board_out.npz")
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{HOST}:{BDATA}/board_out.npz", local], check=True)
    res = json.loads(sh(f"cat runs/bitcpm/pkg/{APP}/bitcpm_result.json").stdout)
    return finish(local, res, p.returncode == 0 and "hardware checks ok" in out, t0, log)


def finish(local, res, board_ok, t0, log=print):
    """PC audit of a fetched board_out.npz + result record (shared by run() and --audit-only)."""
    log("audit on the PC:")
    import bc_audit as AU
    ok_a, S = AU.audit(local, log=log)
    import bc_prep as BP
    res["text_generated"] = BP.tokenizer().decode(res["generated"])
    log(f"  the board wrote: {res['text_generated']!r}")
    res["audit"] = S
    res["ok"] = bool(board_ok and ok_a)
    res["date"] = time.strftime("%Y-%m-%d %H:%M")
    json.dump(res, open(os.path.join(OUT, "bitcpm_result.json"), "w"), indent=1, default=str)
    with open(os.path.join(HERE, "runs", "eng_results.jsonl"), "a") as f:
        f.write(json.dumps(dict(what="bitcpm8b_generation", date=res["date"], tokens_per_s=res.get("tokens_per_s"),
                                per_prompt_token_ms=res.get("per_prompt_token_ms"),
                                per_generated_token_ms=res.get("per_generated_token_ms"), tokens=res.get("generated"),
                                ok=res["ok"])) + "\n")
    log(f"  ({time.time() - t0:.0f} s)")
    log("BITCPM-8B ON THE BOARD: " + ("PASS" if res["ok"] else "FAIL"))
    return res["ok"]


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(0 if check() else 1)
    if "--audit-only" in sys.argv:
        # audit the board_out.npz already fetched from the last board run (no board run); the board's own checks are
        # taken from that run's bitcpm_run.log, which must say "hardware checks ok"
        t0 = time.time()
        lg = open(os.path.join(OUT, "bitcpm_run.log")).read()
        ok_env = audit_env()
        res = json.loads(sh(f"cat runs/bitcpm/pkg/{APP}/bitcpm_result.json").stdout)
        sys.exit(0 if ok_env and finish(os.path.join(DATA, "board_out.npz"), res, "hardware checks ok" in lg, t0)
                 else 1)
    if "--profile" in sys.argv:
        sys.exit(0 if profile() else 1)
    sys.exit(0 if run() else 1)

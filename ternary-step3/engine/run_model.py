#!/usr/bin/env python3
"""Run the whole BitNet b1.58 2B4T model on the KV260 (engines + ARM) over SSH, then audit every product on the PC.

    python3 engine/run_model.py      (from ternary-step3/; board on, `ssh kria`; engine/out4 package built;
                                      engine/data/model/ made by engine/eng_model.py prepare)
    python3 engine/run_model.py --head   milestone 6: engine/out4h package (build_eng.py --engines 4 --head), the output
                                      layer on the head engines (needs engine/lm_head.py prepare); results in engine/out4h
    python3 engine/run_model.py --eng5   milestone 8: engine/out5 package (build_eng.py --engines 4 --head --eng5): 5 trits
                                      per byte (eng_w5.bin, engine/pack5.py), prompt tokens two per pass; engine/out5

The two big files (eng_w.bin 521 MB, embed.bf16 657 MB) are copied to ~/runs/eng/model/data/ on the board only when
their SHA-256 there differs from meta.json. Then the milestone 3 bitstream is loaded (install.sh), eng_model_board.py
runs (~1 min), board_out.npz comes back, and engine/eng_model.py's audit recomputes every product. Saves
engine/out4/model_result.json + model_run.log, appends to runs/eng_results.jsonl. Exit 0 only if the board run and
the audit both pass. Written 19 Nov 2026 (engine milestone 5)."""
import json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "engine"))
HOST = os.environ.get("KV260_HOST", "kria")
OUT = os.path.join(HERE, "engine", "out4")
DATA = os.path.join(HERE, "engine", "data", "model")
APP = "ternary-eng4"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
BIG = ["eng_w.bin", "embed.bf16"]
SMALL = ["params.npz", "meta.json"]


def sh(cmd, **kw):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, **kw)


def run(log=print, head=False, eng5=False):
    global OUT, APP, BIG, SMALL
    if eng5:                                 # milestone 8: tern_eng5 engines + head engines, 5-trit weights
        head = True
        OUT, APP = os.path.join(HERE, "engine", "out5"), "ternary-eng5"
        BIG, SMALL = ["eng_w5.bin", "embed.bf16", "head_w.bin"], ["params.npz", "meta.json", "head.npz"]
    elif head:
        OUT, APP = os.path.join(HERE, "engine", "out4h"), "ternary-eng4h"
        BIG, SMALL = ["eng_w.bin", "embed.bf16", "head_w.bin"], ["params.npz", "meta.json", "head.npz"]
    need = [os.path.join(OUT, f"{APP}.tar.gz"), os.path.join(HERE, "engine", "eng_model_board.py"),
            os.path.join(HERE, "engine", "bitnet_np.py")] + [os.path.join(DATA, f) for f in BIG + SMALL + ["ref.npz"]]
    for f in need:
        if not os.path.exists(f):
            log(f"missing {os.path.relpath(f, HERE)} (package: engine/build_eng.py --engines 4; model: engine/fetch_model.py "
                "then engine/eng_model.py prepare)")
            return False
    if subprocess.run(SSH + ["true"], capture_output=True).returncode:
        log(f"board not reachable as {HOST}")
        return False
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    want = {"eng_w.bin": meta["eng_w_sha256"], "embed.bf16": meta["embed_sha256"], "head_w.bin": meta.get("head_w_sha256"),
            "eng_w5.bin": meta.get("eng_w5_sha256")}
    t0 = time.time()
    sh("mkdir -p runs/eng/model/data")
    for f in BIG:
        have = sh(f"sha256sum runs/eng/model/data/{f} 2>/dev/null").stdout.split()
        if have[:1] != [want[f]]:
            log(f"  copying {f} ({os.path.getsize(os.path.join(DATA, f)) / 1e6:.0f} MB) to the board")
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", os.path.join(DATA, f), f"{HOST}:runs/eng/model/data/{f}"],
                           check=True)
    subprocess.run(SSH + ["sudo rm -rf runs/eng/model/pkg && mkdir runs/eng/model/pkg"], check=True)
    files = [os.path.join(OUT, f"{APP}.tar.gz"), os.path.join(HERE, "engine", "eng_model_board.py"),
             os.path.join(HERE, "engine", "bitnet_np.py")] + [os.path.join(DATA, f) for f in SMALL]
    if head:
        files.append(os.path.join(HERE, "engine", "lm_head.py"))
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes"] + files + [f"{HOST}:runs/eng/model/pkg/"], check=True)
    extra = " lm_head.py head.npz" if head else ""
    links = " ".join(f"../../data/{f}" for f in BIG)
    sys.path.insert(0, os.path.join(HERE, "board"))
    import board_fan                                # our design has no fan signal: give the board
    board_fan.restore_at_exit()                     # k26-starter-kits back when this script ends
    cmd = (f"cd runs/eng/model/pkg && tar xzf {APP}.tar.gz && cp eng_model_board.py bitnet_np.py params.npz meta.json{extra} "
           f"{APP}/ && ln -s {links} {APP}/ && cd {APP} && "
           "sudo sh install.sh >/dev/null && sudo python3 -B eng_model_board.py" + (" --head" if head else "")
           + (" --eng5" if eng5 else ""))
    p = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=3600)
    out = p.stdout + p.stderr
    open(os.path.join(OUT, "model_run.log"), "w").write(out)
    for line in p.stdout.splitlines():
        log(line)
    if "MODEL BOARD RUN" not in out:
        log("board run failed:\n" + p.stderr[-2000:])
        return False
    local = os.path.join(OUT, "board_out.npz")
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{HOST}:runs/eng/model/pkg/{APP}/board_out.npz", local], check=True)
    res = json.loads(sh(f"cat runs/eng/model/pkg/{APP}/model_result.json").stdout)
    log("audit on the PC:")
    import eng_model as M
    ok_a, S = M.audit(np.load(local), log=log)
    if head:
        import lm_head as LH
        log("audit of the output layer (head engines + certificate):")
        ok_h, SH = LH.audit_head(np.load(local), log=log)
        S = dict(S, head=SH)
        ok_a = ok_a and ok_h
    try:
        from tokenizers import Tokenizer
        import bitnet_demo as B
        tok = Tokenizer.from_str(B.cached("tokenizer.json", lambda: B.http_whole("tokenizer.json")).decode())
        Zl = np.load(local)
        res["text_prompt"] = tok.decode([int(i) for i in Zl["ids"]])
        res["text_generated"] = tok.decode([int(i) for i in Zl["gen"]])
        log(f"  the board wrote: {res['text_prompt']!r} -> {res['text_generated']!r}")
    except ImportError:
        log("  (tokenizers not on PYTHONPATH: text not decoded)")
    res["audit"] = S
    res["ok"] = bool(p.returncode == 0 and ok_a)
    json.dump(res, open(os.path.join(OUT, "model_result.json"), "w"), indent=1)
    g = res.get("generation", {})
    with open(os.path.join(HERE, "runs", "eng_results.jsonl"), "a") as f:
        f.write(json.dumps(dict(what="whole_model_generation" + ("_eng5" if eng5 else "_head" if head else ""), date=res.get("date"), engines=res.get("engines"),
                                clock_mhz=res.get("clock_mhz"), prompt=res.get("prompt"), generation=g,
                                tokens=res.get("generated"), ok=res["ok"])) + "\n")
    log(f"  ({time.time() - t0:.0f} s)")
    log("WHOLE MODEL ON THE BOARD: " + ("PASS" if res["ok"] else "FAIL"))
    return res["ok"]


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(HERE, "demo"))
    sys.path.append(os.path.expanduser("~/.local/lib/ternary-demo"))      # tokenizers (to print the text)
    sys.exit(0 if run(head="--head" in sys.argv, eng5="--eng5" in sys.argv) else 1)

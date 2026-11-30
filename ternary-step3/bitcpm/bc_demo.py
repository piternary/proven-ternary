#!/usr/bin/env python3
"""Live demo: ask BitCPM-CANN-8B questions and watch the KV260 write the answer word by word (21 Nov 2026).

    python3 bitcpm/bc_demo.py                     interactive: type a question, the board answers; empty line quits
    python3 bitcpm/bc_demo.py --question "..."    one question, then quit
    python3 bitcpm/bc_demo.py --check             the audited run's question through the demo: its 20 tokens must
                                                  equal the audited run's (bitcpm/out/bitcpm_result.json)
    options: --max-new N (default 200 tokens per answer)

Same bitstream, weights, output-layer certificate and C code as the audited run (bitcpm/run_bitcpm.py); the board
program bc_demo_board.py loads the model ONCE (~2-3 min) and then answers question after question. Differences from
the audited run: rotary tables for 1024 positions (built here with Hugging Face's own code from config.json; the
first 45 rows must equal the audited run's bit for bit), any question, and NO per-run records (14 MB per position
would not fit), so a demo answer is not audited: the audited run is `python3 bitcpm/run_bitcpm.py`. Every answer
still reports the board's hardware checks (engine error flags, certified output layer)."""
import json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bitcpm"))
sys.path.insert(0, os.path.join(HERE, "engine"))
import run_bitcpm as R

SSH_LIVE = list(R.SSH)          # the live board session needs its stdin (the questions) ...
R.SSH[1:1] = ["-n"]             # ... every other ssh (checks, install) gets none: otherwise it swallows the questions
                                # piped or typed in while the model loads (found 22 Nov 2026)
DEMO_MAXLEN = 1024
ROPE = os.path.join(R.DATA, "demo_rope.npz")
REMOTE = "runs/bitcpm/demo"


def rope():
    """demo_rope.npz: cos/sin for DEMO_MAXLEN positions; the first rows must equal params.npz's bit for bit."""
    import model as BM
    P = np.load(os.path.join(R.DATA, "params.npz"))
    if os.path.exists(ROPE):
        Z = np.load(ROPE)
    else:
        cos, sin = BM.rotary_tables("8b", DEMO_MAXLEN)
        np.savez(ROPE, cos=cos, sin=sin)
        Z = np.load(ROPE)
    n = P["cos"].shape[0]
    same = np.array_equal(Z["cos"][:n], P["cos"]) and np.array_equal(Z["sin"][:n], P["sin"])
    if Z["cos"].shape != (DEMO_MAXLEN, P["cos"].shape[1]) or not same:
        sys.exit(f"demo rotary tables differ from the audited run's first {n} rows: not used (delete {ROPE} to rebuild)")
    return n


def prompt_ids(tok, text):
    """The same chat template as bc_prep.prompt_ids, with the user's question."""
    import bc_prep as BP
    s = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    return [BP.BOS] + tok.encode(s, add_special_tokens=False).ids


def install(log=print):
    """Package, code and small files to the board (big files must already be on the stick, SHA-256 checked)."""
    meta = json.load(open(os.path.join(R.DATA, "meta.json")))
    if not R.check(log):
        return False
    for f in R.BIG:
        have = R.sh(f"sha256sum {R.BDATA}/{f} 2>/dev/null").stdout.split()
        if have[:1] != [meta[R.SHA_KEY[f]]]:
            log(f"  {f} on the board does not match meta.json: run python3 bitcpm/run_bitcpm.py once (it copies the data)")
            return False
    code = R.CODE + [os.path.join(HERE, "bitcpm", "bc_demo_board.py")]
    small = [os.path.join(R.DATA, f) for f in R.SMALL] + [ROPE]
    subprocess.run(R.SSH + [f"sudo rm -rf {REMOTE} && mkdir -p {REMOTE}"], check=True)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", R.PKG] + code + small + [f"{R.HOST}:{REMOTE}/"], check=True)
    links = " ".join(f"{R.BDATA}/{f}" for f in R.BIG)
    names = " ".join(os.path.basename(f) for f in code + small)
    sys.path.insert(0, os.path.join(HERE, "board"))
    import board_fan                                # our design has no fan signal: give the board
    board_fan.restore_at_exit()                     # k26-starter-kits back when this script ends
    p = subprocess.run(R.SSH + [f"cd {REMOTE} && tar xzf {R.APP}.tar.gz && cp {names} {R.APP}/ && ln -s {links} {R.APP}/ "
                                f"&& cd {R.APP} && sudo sh install.sh >/dev/null && echo INSTALLED"],
                       capture_output=True, text=True)
    if "INSTALLED" not in p.stdout:
        log("install failed:\n" + p.stderr[-1500:])
        return False
    return True


class Board:
    """The board program over ssh: one line per message (LOG / READY / TOK / DONE / ERR)."""
    def __init__(self, log):
        self.p = subprocess.Popen(SSH_LIVE + [f"cd {REMOTE}/{R.APP} && sudo python3 -B -u bc_demo_board.py {DEMO_MAXLEN}"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  bufsize=1)
        self.log = log

    def line(self):
        s = self.p.stdout.readline()
        if not s:
            raise RuntimeError("the board program stopped")
        return s.rstrip("\n")

    def wait_ready(self):
        while True:
            s = self.line()
            if s.startswith("READY"):
                return json.loads(s[6:])
            if s.startswith("ERR") or s.startswith("Traceback"):
                rest = s + "\n" + "".join(self.p.stdout.readlines()[-30:])
                raise RuntimeError(rest)
            self.log(s[4:] if s.startswith("LOG ") else s)

    def ask(self, ids, max_new, on_token):
        self.p.stdin.write(f"Q {max_new} {' '.join(map(str, ids))}\n")
        self.p.stdin.flush()
        while True:
            s = self.line()
            if s.startswith("TOK "):
                _, t, ms = s.split()
                on_token(int(t), float(ms))
            elif s.startswith("DONE "):
                return json.loads(s[5:])
            elif s.startswith("ERR") or s.startswith("Traceback"):
                raise RuntimeError(s + "\n" + "".join(self.p.stdout.readlines()[-30:]))
            else:
                self.log(s[4:] if s.startswith("LOG ") else s)

    def close(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.stdin.close()
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


def answer(board, tok, question, max_new, out=sys.stdout):
    ids = prompt_ids(tok, question)
    if len(ids) + max_new > DEMO_MAXLEN:
        print(f"  (question too long: {len(ids)} tokens; the limit is {DEMO_MAXLEN - max_new})")
        return None
    gen, shown = [], ""
    t0 = time.time()

    def on_token(t, ms):
        nonlocal shown
        gen.append(t)
        text = tok.decode(gen)
        if text.endswith("�"):                      # a character split over tokens: wait for the rest
            return
        out.write(text[len(shown):])
        out.flush()
        shown = text

    res = board.ask(ids, max_new, on_token)
    wall = time.time() - t0
    out.write("\n")
    res.update(gen=gen, question_tokens=len(ids), wall_s=wall)
    return res


def main():
    if not R.audit_env():
        sys.exit(1)
    check = "--check" in sys.argv
    q1 = sys.argv[sys.argv.index("--question") + 1] if "--question" in sys.argv else None
    max_new = int(sys.argv[sys.argv.index("--max-new") + 1]) if "--max-new" in sys.argv else 200
    import bc_prep as BP
    tok = BP.tokenizer()
    n = rope()
    print(f"rotary tables for {DEMO_MAXLEN} positions: first {n} rows identical to the audited run's")
    t0 = time.time()
    if not install():
        sys.exit(1)
    print(f"bitstream loaded; starting the model on the board (about 2-3 minutes) ...", flush=True)
    board = Board(lambda s: print("  " + s, flush=True))
    ok = True
    try:
        info = board.wait_ready()
        print(f"\nBitCPM-CANN-8B is running on the KV260 ({info['engines']} engines at {info['mhz']:.1f} MHz, "
              f"{info['weights_mb']:.0f} MB of ternary weights in DMA memory; ready after {time.time() - t0:.0f} s)\n")
        questions = [BP.USER] if check else ([q1] if q1 else None)
        while True:
            if questions is not None:
                if not questions:
                    break
                q = questions.pop(0)
                print(f"You: {q}")
            else:
                try:
                    q = input("You: ").strip()
                except EOFError:
                    break
                if not q:
                    break
            sys.stdout.write("Board: ")
            sys.stdout.flush()
            res = answer(board, tok, q, 20 if check else max_new)
            if res is None:
                continue
            if "error" in res:
                print(f"  (the board refused: {res['error']})")
                ok = False
                continue
            g = res["gen_ms"]
            hw = "ok" if not res["hw_bad"] else "ENGINE ERROR FLAGGED"
            print(f"  [{len(res['gen'])} tokens at {1e3 / g:.2f} tokens/s ({g:.0f} ms each); question {res['question_tokens']} "
                  f"tokens at {res['prompt_ms']:.0f} ms each; hardware checks: {hw}; output layer certified: "
                  f"{res['ncand_max']} candidate(s) at most]\n", flush=True)
            if check:
                ref = json.load(open(os.path.join(HERE, "bitcpm", "out", "bitcpm_result.json")))["generated"]
                same = res["gen"] == ref
                print(f"tokens == the audited run's 20 tokens: {same}")
                ok = same and not res["hw_bad"]
                print("DEMO CHECK: " + ("PASS" if ok else "FAIL"))
    finally:
        board.close()
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)

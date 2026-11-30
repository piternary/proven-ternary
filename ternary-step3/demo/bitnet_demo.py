#!/usr/bin/env python3
"""Real-data demo: real BitNet b1.58 2B4T activations through the hard-wired hw64 layer slice.

    PYTHONPATH=~/.local/lib/ternary-demo python3 demo/bitnet_demo.py prepare "Some text" [--name NAME]
    python3 demo/bitnet_demo.py sim NAME          (PC: the same vectors through the hw64 hardware RTL, ~10-30 min)
    python3 demo/bitnet_demo.py run NAME          (needs the board: ssh kria, hw64 package built)
    sim/run take --design NAME (default hw64_cse_deep), e.g. --design hw64_cse_skew4

(run from ternary-step3/). What it does:

prepare  - downloads ONLY what layer 0 needs from microsoft/bitnet-b1.58-2B-4T (HTTP range
           requests on model.safetensors: the q_proj tensor 1.6 MB, the input RMSNorm weight
           5 KB, q_proj's weight_scale, and one 5 KB embedding row per token; tokenizer.json
           ~9 MB once). Cached in demo/cache/.
         - checks the q_proj tensor's sha256 against the one recorded when the weights were
           first taken, and that the 64x64 slice wired into the chip (weights/...64x64.json)
           is exactly its top-left corner;
         - for every token: embedding row -> RMSNorm (float32, cast to bf16, x bf16 weight) ->
           8-bit per-token quantization (scale = 127/max|a|, round half to even, clamp to
           [-128, 127]), the recipe in Hugging Face transformers (integrations/bitnet.py,
           AutoBitLinear + ActQuant, "offline" mode; models/bitnet BitNetRMSNorm), emulated
           in numpy;
         - the chip's job for each token: y[m] = sum_k C[m][k] * xq[k] for m, k in 0..63
           (rows 0-63 of q_proj, input lanes 0-63 of 2560). Expected values computed here with
           numpy integers, and the chip input/output bit vectors (same encoding as the judge).
run      - sends the vectors to the board, the chip computes them (manual mode), the PC compares
           every output bit, and prints what the numbers mean in the real model.
Layer 0 is used because its q_proj input depends only on the current token (no attention
before it), so these are the model's exact activations without running the whole model.
"""
import hashlib, json, os, struct, subprocess, sys, time, urllib.request
import http.client as http_client
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(HERE, "demo")
CACHE = os.path.join(DEMO, "cache")
OUT = os.path.join(DEMO, "out")
REPO = "https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/resolve/main/"
WEIGHTS = os.path.join(HERE, "weights", "bitnet2b4t_l0_qproj_64x64.json")
W_TRITS, A_TRITS = 6, 21                       # the chip's sizes (METRIC_SIZE)
HOST = os.environ.get("KV260_HOST", "kria")


# ------------------------------------------------------------------ downloads (cached)

def http(name, rng=None, tries=6):
    h = {"User-Agent": "python-urllib"}
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(REPO + name, headers=h), timeout=120) as f:
                data = f.read()
            if rng and len(data) != rng[1] - rng[0] + 1:
                raise IOError(f"range request returned {len(data)} bytes, expected {rng[1] - rng[0] + 1}")
            return data
        except (OSError, http_client.HTTPException) as e:
            if k == tries - 1:
                raise
            print(f"  download of {name} interrupted ({type(e).__name__}); retrying", flush=True)
            time.sleep(2 * (k + 1))


def http_whole(name, chunk=1 << 20):
    """A whole file in 1 MB range requests (the CDN cut single long downloads at ~4.3 MB)."""
    h = {"User-Agent": "python-urllib", "Range": "bytes=0-0"}
    with urllib.request.urlopen(urllib.request.Request(REPO + name, headers=h), timeout=60) as f:
        size = int(f.headers["Content-Range"].split("/")[1])
    parts = [http(name, (a, min(a + chunk, size) - 1)) for a in range(0, size, chunk)]
    data = b"".join(parts)
    assert len(data) == size
    return data


def cached(key, fetch):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, key)
    if not os.path.exists(p):
        data = fetch()
        open(p + ".part", "wb").write(data)
        os.replace(p + ".part", p)
    return open(p, "rb").read()


class Safetensors:
    def __init__(self):
        n = struct.unpack("<Q", cached("header_len", lambda: http("model.safetensors", (0, 7))))[0]
        self.hdr = json.loads(cached("header.json", lambda: http("model.safetensors", (8, 8 + n - 1))))
        self.base = 8 + n

    def raw(self, name, row=None):
        t = self.hdr[name]
        a, b = t["data_offsets"]
        if row is not None:                             # one row of a 2-D tensor
            rb = (b - a) // t["shape"][0]
            a, b = a + row * rb, a + (row + 1) * rb
            key = f"{name}.row{row}"
        else:
            key = name
        return cached(key, lambda: http("model.safetensors", (self.base + a, self.base + b - 1)))


def bf16_to_f32(b):
    u = np.frombuffer(b, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32)


def f32_to_bf16(x):
    """Round float32 to the nearest bfloat16 (ties to even), returned as float32 (like torch .to(bf16))."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


# ------------------------------------------------------------------ BitNet layer 0 input

def layer0_qproj_input(st, token, eps):
    """xq (int, 2560) and its scale, exactly as AutoBitLinear sees layer 0's q_proj input."""
    h = bf16_to_f32(st.raw("model.embed_tokens.weight", row=token))          # bf16 values, exact in f32
    g = bf16_to_f32(st.raw("model.layers.0.input_layernorm.weight"))
    var = np.float32(np.mean(h.astype(np.float32) ** 2, dtype=np.float32))
    hs = h * np.float32(1.0 / np.sqrt(var + np.float32(eps), dtype=np.float32))
    a = f32_to_bf16(g * f32_to_bf16(hs))                                     # weight(bf16) * hs.to(bf16)
    # torch evaluates `127 / t` as t.reciprocal() * 127 (Tensor.__rtruediv__), which differs from a true
    # division in ~25% of cases by one float32 ulp: copied exactly (found by demo/crosscheck_torch.py)
    m = np.float32(max(np.abs(a).max(), np.float32(1e-5)))
    scale = np.float32(np.float32(1) / m) * np.float32(127)
    xq = np.clip(np.round(a * scale), -128, 127).astype(np.int64)            # np.round = half to even, like torch
    return xq, float(scale), a


def unpack_qproj(raw):
    """[640, 2560] uint8 -> [2560, 2560] int8 ternary (Hugging Face unpack_weights)."""
    p = np.frombuffer(raw, dtype=np.uint8).reshape(640, 2560)
    return np.concatenate([((p >> (2 * i)) & 3).astype(np.int8) - 1 for i in range(4)], axis=0)


def enc(v, n):
    bits = 0
    for i in range(n):
        t = ((v + 1) % 3) - 1
        v = (v - t) // 3
        bits |= (1 if t == 1 else 2 if t == -1 else 0) << (2 * i)
    assert v == 0, "value does not fit"
    return bits


def dec(bits, n):
    v = 0
    for i in reversed(range(n)):
        t = (bits >> (2 * i)) & 3
        v = 3 * v + (1 if t == 1 else -1 if t == 2 else 0)
    return v


# ------------------------------------------------------------------ prepare

def prepare(text, name):
    from tokenizers import Tokenizer
    t0 = time.time()
    st = Safetensors()
    cfg = json.loads(cached("config.json", lambda: http("config.json")))
    tok = Tokenizer.from_str(cached("tokenizer.json", lambda: http_whole("tokenizer.json")).decode())
    Wj = json.load(open(WEIGHTS))
    C = np.array(Wj["weights"], dtype=np.int64)                              # [64 out][64 in]
    M, L = C.shape
    # the chip's weights ARE the model's weights
    qraw = st.raw("model.layers.0.self_attn.q_proj.weight")
    sha = hashlib.sha256(qraw).hexdigest()
    if sha != Wj["source_tensor_sha256"]:
        sys.exit(f"q_proj tensor sha256 {sha} does not match the recorded {Wj['source_tensor_sha256']}")
    Wfull = unpack_qproj(qraw)
    if not np.array_equal(Wfull[:M, :L].astype(np.int64), C):
        sys.exit("weights/...64x64.json is NOT the top-left corner of the model's q_proj")
    wscale = float(bf16_to_f32(st.raw("model.layers.0.self_attn.q_proj.weight_scale"))[0])
    print(f"  q_proj tensor sha256 matches; the chip's 64x64 weights = rows 0-63, inputs 0-63 of the "
          f"model's layer-0 q_proj (weight_scale {wscale})")
    ids = tok.encode(text).ids                                               # adds <|begin_of_text|>
    pieces = [tok.id_to_token(i) for i in ids]
    xmax, amax = (3 ** W_TRITS - 1) // 2, (3 ** A_TRITS - 1) // 2
    rows = []
    for i, p in zip(ids, pieces):
        xq, sc, a = layer0_qproj_input(st, i, cfg["rms_norm_eps"])
        x = xq[:L]
        y = C @ x                                                            # the chip's job (exact ints)
        yfull = Wfull[:M].astype(np.int64) @ xq                              # all 2560 inputs, same rows
        assert np.abs(x).max() <= xmax and np.abs(y).max() <= amax
        ins = sum(enc(int(v), W_TRITS) << (2 * W_TRITS * k) for k, v in enumerate(x))   # acc_in = 0
        outs = sum(enc(int(v), A_TRITS) << (2 * A_TRITS * m) for m, v in enumerate(y))
        rows.append(dict(id=int(i), piece=p, act_scale=sc, xq64=x.tolist(), y64=y.tolist(),
                         yfull=yfull.tolist(), ins=hex(ins), outs=hex(outs),
                         xq_absmax_full=int(np.abs(xq).max())))
    res = dict(text=text, model="microsoft/bitnet-b1.58-2B-4T", layer="model.layers.0.self_attn.q_proj",
               slice="rows 0-63 (outputs), input lanes 0-63 of 2560", weight_scale=wscale,
               q_proj_sha256=sha, sizes=[W_TRITS, A_TRITS], tokens=rows,
               note="real q value (block part) = y64 * weight_scale / act_scale; full q (rows 0-63) = yfull * ...")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.json")
    json.dump(res, open(path, "w"), indent=0)
    print(f"  {len(ids)} tokens: " + " ".join(repr(p) for p in pieces))
    allx = np.array([r["xq64"] for r in rows])
    print(f"  activations into the chip: {allx.size} values, range {allx.min()}..{allx.max()} "
          f"(chip input range +-{xmax}); {np.mean(allx == 0) * 100:.0f}% zero")
    print(f"  saved {os.path.relpath(path, HERE)} ({time.time() - t0:.1f} s)")
    return path


# ------------------------------------------------------------------ PC simulation of the same hardware

def sim(name, design="designs/hw64_cse_deep.tdl"):
    """The demo vectors through the hw64 board design (tern_axi + design RTL) in iverilog, plus a
    planted wrong expected bit that must be caught. Same harness as make_board.py --sim."""
    sys.path.insert(0, os.path.join(HERE, "board"))
    import make_board as mb
    D = json.load(open(os.path.join(OUT, f"{name}.json")))
    out = os.path.join(OUT, f"sim_{name}")
    judge, gen, lat, C, g = mb.prepare("hw64", design, out)
    vec = [(int(r["ins"], 16), int(r["outs"], 16)) for r in D["tokens"]]
    clocked = "trit_reg" in open(gen).read()
    tv = os.path.join(out, "tern_axi.v")
    open(tv, "w").write(mb.tern_axi_v(g, lat, judge.TOP, clocked))
    runs = [(1, 20, mb.model_misr(g, C, 1, 20))]
    ok = True
    for label, bad in (("real_data", None), ("real_data_planted_bit", 3)):
        tbf = os.path.join(out, f"tb_{label}.v")
        open(tbf, "w").write(mb.tb_v(g, vec, runs, int(round(1e6 / 385)), bad_index=bad, meter=False))
        t0 = time.time()
        txt = mb.run_iverilog(out, [os.path.abspath(f) for f in list(judge.LIB) + [gen, tv, tbf]])
        passed = "TB PASS" in txt
        good = passed == (bad is None)
        ok &= good
        first = next((l.strip() for l in txt.splitlines() if "MISMATCH" in l), "")
        print(f"  {'ok  ' if good else 'FAIL'}  {label}: "
              + (f"all {len(vec)} tokens bit-exact in the hardware simulation" if passed else "mismatch caught: " + first)
              + f" ({time.time() - t0:.0f} s)", flush=True)
    print("SIMULATION: " + ("PASS" if ok else "FAIL"))
    return ok


# ------------------------------------------------------------------ run on the board

def run(name, design="hw64_cse_deep"):
    path = os.path.join(OUT, f"{name}.json")
    D = json.load(open(path))
    rdir = f"runs/{design}"
    app = "ternary-hw64"
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
    p = subprocess.run(ssh + [f"test -f {rdir}/{app}/expected.json && echo have"], capture_output=True, text=True)
    if "have" not in p.stdout:
        sys.exit(f"No {design} package on the board ({p.stderr.strip()[-200:]}). First run: "
                 f"python3 board/make_board.py hw64 designs/{design}.tdl --board --no-sweep")
    vin = [r["ins"] for r in D["tokens"]]
    tmp = os.path.join(OUT, f"{name}.vectors.json")
    json.dump(vin, open(tmp, "w"))
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", tmp, os.path.join(HERE, "board", "kv260_ternary.py"),
                    f"{HOST}:{rdir}/{app}/"], check=True)
    # Always reload THIS design's bitstream: every hw64 package uses the same app name, so
    # "some ternary-hw64 is active" does not mean this design is (18 Nov 2026).
    sys.path.insert(0, os.path.join(HERE, "board"))
    import board_fan                                # our design has no fan signal: give the board
    board_fan.restore_at_exit()                     # k26-starter-kits back when this script ends
    cmd = (f"cd {rdir}/{app} && sudo sh install.sh >/dev/null && "
           f"sudo python3 kv260_ternary.py vectors {name}.vectors.json {name}.chip.json")
    t0 = time.time()
    p = subprocess.run(ssh + [cmd], capture_output=True, text=True, timeout=600)
    print(p.stdout.strip())
    if p.returncode:
        sys.exit("board run failed:\n" + p.stderr[-800:])
    got = json.loads(subprocess.run(ssh + [f"cat {rdir}/{app}/{name}.chip.json"], capture_output=True,
                                    text=True, check=True).stdout)
    bad = 0
    print(f"\n  {'token':>16}  {'chip == numpy':>13}  q[0..3] from the chip (real model values, block 0 of 40)")
    for r, g in zip(D["tokens"], got["outputs"]):
        ok = int(g, 16) == int(r["outs"], 16)
        bad += not ok
        y = [dec(int(g, 16) >> (2 * A_TRITS * m), A_TRITS) for m in range(4)]
        real = [v * D["weight_scale"] / r["act_scale"] for v in y]
        print(f"  {r['piece'][:16]:>16}  {'yes' if ok else 'NO':>13}  " + "  ".join(f"{v:+.3f}" for v in real))
    n = len(D["tokens"])
    print(f"\nRESULT: {n - bad}/{n} tokens bit-exact on the real chip ({n * 64} outputs, "
          f"{n * 64 * 64} ternary multiply-adds), {time.time() - t0:.0f} s")
    json.dump(dict(design=design, date=time.strftime("%Y-%m-%d %H:%M"), tokens=n, exact=n - bad,
                   chip_outputs=got["outputs"]), open(os.path.join(OUT, f"{name}.board.json"), "w"))
    return bad == 0


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("prepare", "sim", "run"):
        sys.exit(__doc__)
    os.chdir(HERE)
    dsg = a[a.index("--design") + 1] if "--design" in a else None     # sim/run: another hw64 design
    pos = [x for i, x in enumerate(a[1:], 1) if not x.startswith("--") and a[i - 1] != "--design"]
    if a[0] == "prepare":
        name = a[a.index("--name") + 1] if "--name" in a else "demo"
        prepare(a[1], name)
    elif a[0] == "sim":
        kw = {"design": dsg if dsg.endswith(".tdl") else f"designs/{dsg}.tdl"} if dsg else {}
        sys.exit(0 if sim(pos[0] if pos else "demo", **kw) else 1)
    else:
        kw = {"design": os.path.splitext(os.path.basename(dsg))[0]} if dsg else {}
        sys.exit(0 if run(pos[0] if pos else "demo", **kw) else 1)


if __name__ == "__main__":
    main()

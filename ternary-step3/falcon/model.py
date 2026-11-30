#!/usr/bin/env python3
"""Falcon3-7B-Instruct-1.58bit for the KV260's engines, PC side (7B milestone 1, 20 Nov 2026).

    python3 falcon/fetch.py                                                    (once: falcon/cache/, SHA-256 checked)
    PYTHONPATH=~/.local/lib/ternary-hf:~/.local/lib/ternary-demo python3 falcon/model.py prepare
        reference runs -> falcon/data/ref.npz, params.npz
    python3 falcon/model.py head       int8 copy of the output layer (head_w.bin, head.npz) + the certificate on the
                                       reference run's real hidden states (candidates per position)
    python3 falcon/model.py pack       eng_w5.bin (every ternary matrix of all 28 layers, 5 trits per byte, 4 engines)
                                       + embed.bf16 / lm_head.bf16 + meta.json

prepare:
  1. Every ternary tensor (196) is unpacked with numpy and with Hugging Face's own unpack_weights: must agree.
  2. Three greedy runs of the prompt:
       X  Hugging Face's Llama model in float32 with HF's own BitLinear modules (the class quant_method "bitnet" uses):
          its integer products are exact in float32 (|partial sums| <= 127 * 23040 < 2^24; checked in int64 on layer 0)
          -> HF's maths with the engine's products. Every int8 activation is recorded.
       A  the same model in bf16 (as shipped)                                                  - what users get
       N  falcon/falcon_np.py (the code the board will mirror) with exact numpy products       - must match X
     N is checked against X by a replay (falcon_np with X's int8 activations forced: every one must be falcon_np's own
     value or lie within 0.01 of a rounding boundary), plus its negative control (one activation moved by 2: caught).
Engine runs (no hardware change; the milestone 8 bitstream: x memory 8192 inputs, 1024 groups of 5 rows per engine
per run, accumulator +-2,391,484): per layer qkv (5120 x 3072), o (3072 x 3072), gate_up as 3 runs of 15360 rows,
down (3072 x 23040) as 3 runs of 7680 inputs each whose int32 results the ARM adds (exact; 128 x 7680 = 983,040 fits
the accumulator, 128 x 23040 would not)."""
import hashlib, json, os, shutil, struct, sys, time
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "falcon"))
sys.path.insert(0, os.path.join(HERE, "engine"))
import falcon_np as F
import eng_data as D

CACHE = os.path.join(HERE, "falcon", "cache")
MODEL = os.path.join(CACHE, "model.safetensors")
OUTD = os.path.join(HERE, "falcon", "data")
N_ENG, PAGE, MAXLEN, NGEN = 4, 4096, 96, 24
STOP = (11,)                                     # <|endoftext|> (bos = eos = 11 in config.json)
USER = "In two sentences: why do ternary weights make AI hardware cheaper?"
KMAX, GMAX = 8192, 1024                          # tern_eng5: x memory 512 chunks x 16; acc memory 1024 groups


class LocalST:
    """model.safetensors read straight from disk (numpy memmap)."""
    def __init__(self, path=MODEL):
        if not os.path.exists(path):
            sys.exit("falcon/cache/model.safetensors missing: run python3 falcon/fetch.py first")
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def raw(self, name):
        a, b = self.hdr[name]["data_offsets"]
        return self.mm[self.base + a:self.base + b]

    def bf16(self, name):
        if self.hdr[name]["dtype"] != "BF16":
            sys.exit(f"{name}: dtype {self.hdr[name]['dtype']}, expected BF16")
        return (np.asarray(self.raw(name)).view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(
            self.hdr[name]["shape"])

    def ternary(self, name):
        if self.hdr[name]["dtype"] != "U8":
            sys.exit(f"{name}: dtype {self.hdr[name]['dtype']}, expected U8")
        packed = np.asarray(self.raw(name)).reshape(self.hdr[name]["shape"])
        w = np.concatenate([((packed >> (2 * i)) & 3).astype(np.int8) - 1 for i in range(4)], axis=0)
        if (w == 2).any():
            sys.exit(f"{name}: 2-bit code 3 (unused) present")
        return w


def tname(l, m):
    return f"model.layers.{l}.{F.PART[m]}.{m}"


def load_ternary(st, check_hf=True):
    if check_hf:
        import torch
        from transformers.integrations.bitnet import unpack_weights
    W, ws = {}, {}
    for l in range(F.NL):
        for m in F.ROWS:
            n = tname(l, m)
            W[l, m] = st.ternary(n + ".weight")
            if W[l, m].shape != (F.ROWS[m], F.COLS[m]):
                sys.exit(f"{n}: shape {W[l, m].shape}")
            if check_hf:
                packed = torch.from_numpy(np.asarray(st.raw(n + ".weight")).reshape(st.hdr[n + ".weight"]["shape"]).copy())
                if not np.array_equal(unpack_weights(packed, dtype=torch.int8).numpy(), W[l, m]):
                    sys.exit(f"{n}: Hugging Face's unpack_weights and numpy disagree")
            ws[l, m] = np.float32(st.bf16(n + ".weight_scale").reshape(-1)[0])
    return W, ws


def params(st, ws):
    P = {}
    for l in range(F.NL):
        for nm in F.NORMS:
            P[f"norm.{l}.{nm}"] = st.bf16(f"model.layers.{l}.{nm}.weight").astype(np.float32)
        for m in F.ROWS:
            P[f"ws.{l}.{m}"] = np.float32(ws[l, m])
    P["final_norm"] = st.bf16("model.norm.weight").astype(np.float32)
    return P


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(CACHE, "tokenizer.json"))


def prompt_ids(tok):
    """Falcon3's chat format (tokenizer_config.json chat_template, no system message), ending with the assistant tag."""
    text = f"<|user|>\n{USER}\n<|assistant|>\n"
    return tok.encode(text, add_special_tokens=False).ids


def np_greedy(P, prod, E, ids, rec=None, ngen=NGEN):
    """falcon_np token by token: the prompt, then greedy tokens. Returns (generated, final hiddens)."""
    m = F.Falcon(P, prod, rec)
    feed, gen, hs = list(ids), [], []
    i = 0
    while True:
        h = m.step(E[feed[i]].astype(np.float32))
        hs.append(h)
        if i >= len(ids) - 1:
            nxt = int(np.argmax(LMH @ h))
            gen.append(nxt)
            if nxt in STOP or len(gen) == ngen:
                break
            feed.append(nxt)
        i += 1
    return gen, np.stack(hs)


def replay(P, E, feed, Xr, prod, tol=0.01):
    """falcon_np over `feed` with every int8 activation forced to the recorded Xr[job][t, l]; each recorded one must be
    falcon_np's own quantiser output from the replayed state, or falcon_np's value must lie within tol of a rounding
    boundary next to it. Returns (stats, final hiddens)."""
    S = dict(values=0, boundary_flips=0, max_past_half=0.0, wrong=[])

    def qhook(t, l, job, a):
        own, s = F.quant(a)
        xr = Xr[job][t, l]
        S["values"] += xr.size
        d = np.nonzero(own != xr)[0]
        if d.size:
            dist = np.abs(a[d] * s - xr[d].astype(np.float32)) - np.float32(0.5)
            ok = dist <= tol
            S["boundary_flips"] += int(ok.sum())
            S["max_past_half"] = max(S["max_past_half"], float(dist.max()))
            for i in d[~ok][:3]:
                S["wrong"].append((t, l, job, int(i), int(own[i]), int(xr[i])))
        return xr, s

    m = F.Falcon(P, lambda l, job, xq: prod(l, job, xq), qhook=qhook)
    hs = [m.step(E[tok].astype(np.float32)) for tok in feed]
    S["wrong"] = S["wrong"][:10]
    S["ok"] = not S["wrong"]
    return S, np.stack(hs)


LMH = None                                     # lm_head as float32 (V, H), set in prepare()


def prepare():
    global LMH
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, DynamicCache
    from transformers.integrations.bitnet import BitLinear
    import transformers
    torch.manual_seed(0)
    os.makedirs(OUTD, exist_ok=True)
    t0 = time.time()
    st = LocalST()
    tok = tokenizer()
    ids = prompt_ids(tok)
    W, ws = load_ternary(st)
    print(f"  {len(W)} ternary matrices ({sum(w.size for w in W.values()):,} weights) unpacked; numpy == Hugging Face's "
          f"unpack_weights for all ({time.time() - t0:.0f} s); prompt {len(ids)} tokens", flush=True)
    P = params(st, ws)
    E32 = st.bf16("model.embed_tokens.weight")
    LMH = st.bf16("lm_head.weight")
    assert E32.shape == LMH.shape == (F.VOCAB, F.H)

    cfg = json.load(open(os.path.join(CACHE, "config.json")))
    cfg.pop("quantization_config")
    conf = LlamaConfig(**cfg)
    conf._attn_implementation = "eager"
    model = LlamaForCausalLM(conf).float().eval()
    inv_hf = model.model.rotary_emb.inv_freq.numpy().copy()
    inv_np = (1.0 / (np.float32(F.THETA) ** (np.arange(0, F.HD, 2, dtype=np.float32) / np.float32(F.HD)))).astype(np.float32)
    pos = torch.arange(MAXLEN)[None]
    with torch.no_grad():
        ch, sh = model.model.rotary_emb(torch.zeros(1, 1, dtype=torch.float32), pos)
    P["cos"], P["sin"] = ch[0].numpy().copy(), sh[0].numpy().copy()     # HF's own tables, shipped to the board
    cn, sn = F.rope_tables(MAXLEN, inv_hf)
    print(f"  RoPE: HF's own cos/sin tables used ({MAXLEN} positions; numpy's pow/cos/sin would differ in "
          f"{int((inv_hf != inv_np).sum())} frequencies and {int((cn != P['cos']).sum() + (sn != P['sin']).sum())} "
          f"table entries by <= {max(np.abs(cn - P['cos']).max(), np.abs(sn - P['sin']).max()):.1e})", flush=True)
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(torch.from_numpy(E32))
        model.lm_head.weight.copy_(torch.from_numpy(LMH))
        model.model.norm.weight.copy_(torch.from_numpy(P["final_norm"]))
        for l in range(F.NL):
            for nm in F.NORMS:
                model.model.layers[l].get_submodule(nm).weight.copy_(torch.from_numpy(P[f"norm.{l}.{nm}"]))
    xrec = {}

    def swap(dtype, record):
        for l in range(F.NL):
            lay = model.model.layers[l]
            for m in F.ROWS:
                n = tname(l, m)
                lin = BitLinear(F.COLS[m], F.ROWS[m], bias=False, dtype=dtype)
                lin.weight = torch.from_numpy(np.asarray(st.raw(n + ".weight")).reshape(st.hdr[n + ".weight"]["shape"]).copy())
                lin.weight_scale = torch.tensor([float(ws[l, m])], dtype=dtype)
                if record and m in ("q_proj", "o_proj", "gate_proj", "down_proj"):
                    def hook(mod, inp, l=l, m=m):
                        xq, _ = mod.activation_quant(inp[0])
                        xrec.setdefault((l, m), []).append(xq.reshape(-1, xq.shape[-1]).numpy().copy())
                    lin.register_forward_pre_hook(hook)
                setattr(lay.get_submodule(F.PART[m]), m, lin)

    def hf_greedy():
        cache = DynamicCache(config=conf)
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True)
            gen = []
            while True:
                nxt = int(out.logits[0, -1].float().argmax())
                gen.append(nxt)
                if nxt in STOP or len(gen) == NGEN:
                    return gen
                out = model(input_ids=torch.tensor([[nxt]]), past_key_values=cache, use_cache=True)

    swap(torch.float32, True)
    genX = hf_greedy()
    print(f"  run X (HF float32, HF's BitLinear, exact products): {tok.decode(genX)!r} ({time.time() - t0:.0f} s)",
          flush=True)
    JM = {"qkv": "q_proj", "o": "o_proj", "gate_up": "gate_proj", "down": "down_proj"}
    XR = {job: np.stack([np.concatenate(xrec[l, JM[job]]) for l in range(F.NL)], axis=1) for job in JM}
    feedX = ids + genX[:-1]
    assert all(v.shape[0] == len(feedX) for v in XR.values())
    # BitLinear's float32 products really are exact: layer 0, every matrix, last token, recomputed in int64
    for m in F.ROWS:
        lin = model.model.layers[0].get_submodule(F.PART[m]).get_submodule(m)
        job = next(j for j, ms in F.JOBS if m in ms)
        xq = XR[job][-1, 0]
        from transformers.integrations.bitnet import unpack_weights
        yf = torch.nn.functional.linear(torch.from_numpy(xq.astype(np.float32)), unpack_weights(lin.weight, torch.float32))
        if not np.array_equal(yf.numpy().astype(np.int64), W[0, m].astype(np.int64) @ xq.astype(np.int64)):
            sys.exit(f"float32 product of layer 0 {m} not exact")

    rot = model.model.rotary_emb
    inv = (rot.inv_freq.clone(), rot.original_inv_freq.clone())
    model.to(torch.bfloat16)
    rot.inv_freq, rot.original_inv_freq = inv          # HF keeps the RoPE frequencies in float32 when it loads bf16
    swap(torch.bfloat16, False)
    genA = hf_greedy()
    print(f"  run A (HF as shipped, bf16):                        {tok.decode(genA)!r} ({time.time() - t0:.0f} s)",
          flush=True)
    del model

    # ---- run N: falcon_np with exact numpy products
    Wjob = {}
    for l in range(F.NL):
        for job, mats in F.JOBS:
            Wjob[l, job] = np.concatenate([W[l, m] for m in mats]).astype(np.float32)
    W.clear()
    prod = lambda l, job, xq: (Wjob[l, job] @ xq.astype(np.float32)).astype(np.int64)
    genN, hN = np_greedy(P, prod, E32, ids)
    print(f"  run N (falcon_np, exact products):                  {tok.decode(genN)!r} ({time.time() - t0:.0f} s)",
          flush=True)
    RS, hR = replay(P, E32, feedX, XR, prod)
    lgR = hR[len(ids) - 1:] @ LMH.T
    tokR = [int(t) for t in lgR.argmax(1)]
    print(f"  replay of X's {RS['values']:,} int8 activations in falcon_np: wrong {len(RS['wrong'])}, boundary cases "
          f"{RS['boundary_flips']} (max {RS['max_past_half']:.1e} past x.5); tokens from the replay == X's: {tokR == genX}",
          flush=True)
    Xc = {j: v[:4].copy() for j, v in XR.items()}
    v = int(Xc["o"][3, 10, 100])
    Xc["o"][3, 10, 100] = v + 2 if v <= 125 else v - 2
    S2, _ = replay(P, E32, feedX[:4], Xc, prod)
    neg = bool(S2["wrong"] and S2["wrong"][0] == (3, 10, "o", 100, v, int(Xc["o"][3, 10, 100])))
    print(f"  replay negative control (one activation moved by 2): {'caught exactly' if neg else 'NOT CAUGHT'}", flush=True)
    ok = RS["ok"] and tokR == genX and neg
    np.savez(os.path.join(OUTD, "params.npz"), ids=np.array(ids), ngen=NGEN, stop=np.array(STOP), **P)
    np.savez(os.path.join(OUTD, "ref.npz"), ids=np.array(ids), genX=np.array(genX), genA=np.array(genA),
             genN=np.array(genN), hN=hN, hR=hR, **{f"xr_{j}": v for j, v in XR.items()})
    same = lambda a, b: f"{sum(x == y for x, y in zip(a, b))}/{max(len(a), len(b))}"
    print(f"  tokens: N vs X {same(genN, genX)}, A vs X {same(genA, genX)} (reported: free runs can split on a "
          f"rounding boundary)")
    print(f"PREPARE: {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return ok


def head():
    """int8 copy of the untied lm_head (per-row scale, as engine/lm_head.py) and the certificate on every real hidden
    state of the reference run N (prompt + generated positions): candidates per position, bound held on every row
    (against the float64 product), certified token == argmax of the full float32 logits."""
    import lm_head as LH
    t0 = time.time()
    st = LocalST()
    E = st.bf16("lm_head.weight")
    V, K = E.shape
    q8 = np.empty((V, K), np.int8)
    parts = []
    for a in range(0, V, 16384):
        q, e, dmax, q1, M = LH.quant_rows(E[a:a + 16384])
        q8[a:a + 16384] = q
        parts.append((e, dmax, q1, M))
    e, dmax, q1, M = (np.concatenate([p[i] for p in parts]) for i in range(4))
    rows = LH.split_rows(V, N_ENG)
    os.makedirs(OUTD, exist_ok=True)
    q8.tofile(os.path.join(OUTD, "head_w.bin"))
    np.savez(os.path.join(OUTD, "head.npz"), e=e, dmax=dmax, q1=q1, M=M, rows=np.array(rows))
    print(f"  head_w.bin: {V} x {K} int8 ({V * K / 1e6:.1f} MB); rows per engine {rows} ({time.time() - t0:.0f} s)",
          flush=True)
    Z = np.load(os.path.join(OUTD, "ref.npz"))
    H = Z["hN"]
    n_prompt = len(Z["ids"])
    E64 = E.astype(np.float64)
    qf = q8.astype(np.float64)
    ok, sizes = True, []
    for t in range(n_prompt - 1, H.shape[0]):
        h = H[t]
        xq, s, rmax, h1 = LH.quant_x(h)
        S = (qf @ xq.astype(np.float64)).astype(np.int64)
        A, U, cand = LH.certify(S, e, dmax, q1, M, s, rmax, h1, K)
        T = E64 @ h.astype(np.float64)
        held = bool((np.abs(T - A) <= U).all())
        Fc = LH.f32_logits(E[cand], h)
        tok = int(cand[int(np.argmax(Fc))])
        full = int(np.argmax(LH.f32_logits(E, h)))
        sizes.append(len(cand))
        ok &= held and tok == full
        print(f"  position {t:2d}: {len(cand):5d} candidates; bound held on all {V} rows: {held}; certified token {tok} "
              f"== full float32 argmax {full}: {tok == full}", flush=True)
    print(f"  candidates per generated position: median {int(np.median(sizes))}, max {max(sizes)}")
    print(f"HEAD: {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return ok


def runs_of(l):
    """The engine runs of layer l: (job, part, row range in the job's fused matrix, column range)."""
    R = {job: sum(F.ROWS[m] for m in mats) for job, mats in F.JOBS}
    out = [("qkv", 0, (0, R["qkv"]), (0, F.H)), ("o", 0, (0, F.H), (0, F.H))]
    gu = R["gate_up"] // 3
    out += [("gate_up", p, (p * gu, (p + 1) * gu), (0, F.H)) for p in range(3)]
    kd = F.FF // 3
    out += [("down", p, (0, F.H), (p * kd, (p + 1) * kd)) for p in range(3)]
    return out


def pack():
    import pack5 as P5
    t0 = time.time()
    st = LocalST()
    W, ws = load_ternary(st, check_hf=False)
    jobs5, off, hsh, nw = [], 0, hashlib.sha256(), 0
    out = os.path.join(OUTD, "eng_w5.bin")
    with open(out + ".part", "wb") as fout:
        for l in range(F.NL):
            fused = {job: np.concatenate([W[l, m] for m in mats]) for job, mats in F.JOBS}
            for job, part, (r0, r1), (c0, c1) in runs_of(l):
                Wm = fused[job][r0:r1, c0:c1]
                R, K = Wm.shape
                nw += Wm.size
                if K > KMAX or K % D.L:
                    sys.exit(f"layer {l} {job}.{part}: K = {K} does not fit the x memory")
                rows, groups = P5.rows5(R, N_ENG)
                if max(groups) > GMAX or min(groups) < 11:
                    sys.exit(f"layer {l} {job}.{part}: {groups} groups per engine outside 11..{GMAX}")
                edges = np.cumsum([0] + rows)
                packs = []
                for e in range(N_ENG):
                    S = np.zeros((groups[e] * D.M5, K), np.int8)
                    S[:rows[e]] = Wm[edges[e]:edges[e + 1]]
                    p = P5.pack5_fast(S)
                    if l == 0 and job == "down" and part == 0 and p[0] != D.pack5_weights(S)[0]:
                        sys.exit("pack5_fast != eng_data.pack5_weights")
                    back = D.unpack5_weights(p[0], S.shape[0], K)
                    if not np.array_equal(back[:rows[e]], Wm[edges[e]:edges[e + 1]]) or back[rows[e]:].any():
                        sys.exit(f"layer {l} {job}.{part} engine {e}: slice does not unpack to the matrix")
                    packs.append(p)
                region = (max(len(p[0]) for p in packs) + PAGE - 1) // PAGE * PAGE
                blob = b"".join(p[0] + b"\0" * (region - len(p[0])) for p in packs)
                fout.write(blob)
                hsh.update(blob)
                jobs5.append(dict(l=l, job=job, part=part, r0=r0, r1=r1, c0=c0, c1=c1, R=R, K=K, rows=rows,
                                  C=packs[0][1], G=groups, region=region, offset=off,
                                  nbytes=sum(len(p[0]) for p in packs)))
                off += len(blob)
            print(f"  layer {l}: {len(runs_of(l))} runs, {off / 1e6:.0f} MB so far ({time.time() - t0:.0f} s)", flush=True)
    os.replace(out + ".part", out)
    meta = dict(model="tiiuae/Falcon3-7B-Instruct-1.58bit", source=json.load(open(os.path.join(CACHE, "SOURCE.json"))),
                engines=N_ENG, page=PAGE, layers=F.NL, hidden=F.H, vocab=F.VOCAB, jobs5=jobs5,
                eng_w5_sha256=hsh.hexdigest(), eng_w5_bytes=off, written="20 Nov 2026")
    for name, fn in (("model.embed_tokens.weight", "embed.bf16"), ("lm_head.weight", "lm_head.bf16")):
        raw = np.asarray(st.raw(name))
        raw.tofile(os.path.join(OUTD, fn))
        meta[fn.replace(".", "_") + "_sha256"] = hashlib.sha256(raw.tobytes()).hexdigest()
    if os.path.exists(os.path.join(OUTD, "head.npz")):
        meta["head_rows"] = [int(r) for r in np.load(os.path.join(OUTD, "head.npz"))["rows"]]
    for fn in ("head_w.bin", "head.npz", "params.npz"):
        pth = os.path.join(OUTD, fn)
        if os.path.exists(pth):
            meta[fn.replace(".", "_") + "_sha256"] = P5.sha256_file(pth)
    json.dump(meta, open(os.path.join(OUTD, "meta.json"), "w"), indent=1)
    print(f"PACK: eng_w5.bin {off / 1e6:.1f} MB, {nw:,} weights in {len(jobs5)} runs, every slice unpacks to its "
          f"matrix; embed.bf16 + lm_head.bf16 written ({time.time() - t0:.0f} s)")
    return True


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("prepare", "head", "pack"):
        sys.exit(0 if globals()[cmd]() else 1)
    sys.exit(__doc__)

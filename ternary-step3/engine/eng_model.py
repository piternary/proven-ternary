#!/usr/bin/env python3
"""The whole BitNet b1.58 2B4T model for the KV260's engines (PC side): weights, reference runs, and the audit.

    python3 engine/fetch_model.py                     (once: demo/cache/model.safetensors, SHA-256 checked)
    PYTHONPATH=~/.local/lib/ternary-hf:~/.local/lib/ternary-demo python3 engine/eng_model.py prepare
        -> engine/data/model/  eng_w.bin (every ternary matrix of all 30 layers, packed for 4 engines, 521 MB)
                               embed.bf16 (the 128256 x 2560 embedding = output layer, as shipped, 657 MB)
                               params.npz, meta.json, ref.npz
    (the audit of a board run is called by engine/run_model.py)

prepare:
  1. Every ternary tensor is unpacked with numpy and with Hugging Face's own unpack_weights (must agree, all 210);
     layer 0's raw bytes must have the SHA-256 recorded in engine/data/l0_all.npz (milestone 4).
  2. Weights are fused per run as a driver would (qkv 3840 rows, o, gate+up 13824, down 2560 x 6912), split in equal
     row slices over 4 engines and packed in the engine's beat order (checked against eng_data.pack_weights).
  3. Three greedy runs of the demo sentence + 16 new tokens:
       A  Hugging Face's model as shipped (bf16, AutoBitLinear)                         - what users get
       X  Hugging Face's model in float32 with every ternary product computed exactly  - HF's math, engine products
       N  engine/bitnet_np.py (the code the board runs) with exact numpy products       - must match X
     N is checked against X by a replay: bitnet_np run with X's int8 activations forced must find every one of them
     to be its own value (or a rounding-boundary case) and then give X's logits to float precision. Free-running,
     N and X (and A) are compared by their tokens.
audit (of the records a board run sends back):
  every engine product y == W @ xq exactly (all layers, all tokens); the planted run has exactly one wrong row, the
  planted one, by exactly the expected amount; the restored run equals the main run bit for bit; a corrupted copy of
  the records is rejected (the audit's own negative control); the board's logits equal embed @ its final hidden state
  and its tokens are their argmax; the replay of the board's run on the PC finds every int8 activation the board fed
  the engines to be what bitnet_np computes (up to rounding-boundary cases). Tokens vs run N are reported. Written 19 Nov 2026 (engine milestone 5)."""
import hashlib, json, os, struct, sys, time
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "engine"))
sys.path.insert(0, os.path.join(HERE, "demo"))
import bitnet_np as BN
import eng_data as D

MODEL = os.path.join(HERE, "demo", "cache", "model.safetensors")
OUTD = os.path.join(HERE, "engine", "data", "model")
L0 = os.path.join(HERE, "engine", "data", "l0_all.npz")
QPROJ = os.path.join(HERE, "engine", "data", "l0_qproj.npz")
N_ENG, PAGE, MAXLEN, NGEN = 4, 4096, 64, 16
STOP = (128001, 128009)                        # <|end_of_text|>, <|eot_id|>


class LocalST:
    """model.safetensors read straight from disk (numpy memmap)."""
    def __init__(self, path=MODEL):
        if not os.path.exists(path):
            sys.exit(f"{os.path.relpath(path, HERE)} missing: run python3 engine/fetch_model.py first")
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def raw(self, name):
        a, b = self.hdr[name]["data_offsets"]
        return self.mm[self.base + a:self.base + b]

    def bf16(self, name):
        return (self.raw(name).view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(self.hdr[name]["shape"])

    def ternary(self, name):
        packed = np.asarray(self.raw(name)).reshape(self.hdr[name]["shape"])
        return np.concatenate([((packed >> (2 * i)) & 3).astype(np.int8) - 1 for i in range(4)], axis=0)


def tname(l, m):
    return f"model.layers.{l}.{BN.PART[m]}.{m}"


def equal_rows(R, n):
    g = R // D.M
    base, rem = divmod(g, n)
    return [(base + (1 if k < rem else 0)) * D.M for k in range(n)]


def pack_fast(W):
    """eng_data.pack_weights with uint8 arithmetic (same bytes; checked in prepare)."""
    R, K = W.shape
    G, C = R // D.M, K // D.L
    cod = (W == 1).astype(np.uint8) | ((W == -1).astype(np.uint8) << 1)
    cod = cod.reshape(G, D.M, C, D.L).transpose(2, 0, 1, 3).reshape(C * G, D.M * D.L // 4, 4)
    by = cod[..., 0] | (cod[..., 1] << 2) | (cod[..., 2] << 4) | (cod[..., 3] << 6)
    return by.tobytes(), C, G


def load_ternary(st, check_hf=True):
    if check_hf:
        import torch
        from transformers.integrations.bitnet import unpack_weights
    W, ws = {}, {}
    for l in range(BN.NL):
        for m in BN.ROWS:
            n = tname(l, m)
            W[l, m] = st.ternary(n + ".weight")
            if check_hf:
                packed = torch.from_numpy(np.asarray(st.raw(n + ".weight")).reshape(st.hdr[n + ".weight"]["shape"]).copy())
                if not np.array_equal(unpack_weights(packed, dtype=torch.int8).numpy(), W[l, m]):
                    sys.exit(f"{n}: Hugging Face's unpack_weights and numpy disagree")
            ws[l, m] = np.float32(st.bf16(n + ".weight_scale").reshape(-1)[0])
    return W, ws


def params(st, ws):
    P = {}
    for l in range(BN.NL):
        for nm in BN.NORMS:
            P[f"norm.{l}.{nm}"] = st.bf16(f"model.layers.{l}.{nm}.weight").astype(np.float32)
        for m in BN.ROWS:
            P[f"ws.{l}.{m}"] = np.float32(ws[l, m])
    P["final_norm"] = st.bf16("model.norm.weight").astype(np.float32)
    P["cos"], P["sin"] = BN.rope_tables(MAXLEN)
    return P


def np_greedy(P, prod, E, ids, rec=None, ngen=NGEN):
    """bitnet_np token by token: the prompt, then greedy tokens. Returns (generated, logits per step, final hiddens)."""
    m = BN.BitNet(P, prod, rec)
    feed, gen, logits, hs = list(ids), [], [], []
    i = 0
    while True:
        h = m.step(E[feed[i]].astype(np.float32))
        hs.append(h)
        if i >= len(ids) - 1:
            lg = E @ h
            nxt = int(np.argmax(lg))
            gen.append(nxt)
            logits.append(lg)
            if nxt in STOP or len(gen) == ngen:
                break
            feed.append(nxt)
        i += 1
    return gen, np.stack(logits), np.stack(hs)


def records_to_arrays(recs):
    """rec list of (l, job, xq, y) in call order (token-major, layer, job) -> {job: (xq (T, NL, K), y (T, NL, R))}."""
    out = {}
    for job, _ in BN.JOBS:
        xs = [x for (l, j, x, y) in recs if j == job]
        ys = [y for (l, j, x, y) in recs if j == job]
        T = len(xs) // BN.NL
        out[job] = (np.stack(xs).reshape(T, BN.NL, -1), np.stack(ys).astype(np.int32).reshape(T, BN.NL, -1))
    return out


def replay(P, E, feed, Xr, prod, tol=0.01):
    """bitnet_np over the token list `feed`, with every int8 activation forced to the recorded one Xr[job][t, l].
    Each recorded activation must be what bitnet_np's own quantiser gives from the replayed state, or bitnet_np's
    value must lie within tol of a rounding boundary next to it (float rounding order). Returns (stats, final hiddens)."""
    S = dict(values=0, boundary_flips=0, max_past_half=0.0, wrong=[])

    def qhook(t, l, job, a):
        own, s = BN.quant(a)
        xr = Xr[job][t, l]
        S["values"] += xr.size
        d = np.nonzero(own != xr)[0]
        if d.size:
            dist = np.abs(a[d] * s - xr[d].astype(np.float32)) - np.float32(0.5)   # > 0: past the midpoint
            ok = dist <= tol
            S["boundary_flips"] += int(ok.sum())
            S["max_past_half"] = max(S["max_past_half"], float(dist.max()))
            for i in d[~ok][:3]:
                S["wrong"].append((t, l, job, int(i), int(own[i]), int(xr[i])))
        return xr, s

    m = BN.BitNet(P, lambda l, job, xq: prod(m.t, l, job, xq), qhook=qhook)
    hs = []
    for tok in feed:
        hs.append(m.step(E[tok].astype(np.float32)))
    S["wrong"] = S["wrong"][:10]
    S["ok"] = not S["wrong"]
    return S, np.stack(hs)


def replay_negative_control(P, E, feed, Xr, prod):
    """A copy of the records with one activation moved by 2 (layer 10's o_proj input, token 3, lane 100): the replay
    must report exactly that activation (and nothing earlier)."""
    Xc = {j: v[:4].copy() for j, v in Xr.items()}
    v = int(Xc["o"][3, 10, 100])
    Xc["o"][3, 10, 100] = v + 2 if v <= 125 else v - 2
    S, _ = replay(P, E, feed[:4], Xc, prod)
    return bool(S["wrong"] and S["wrong"][0] == (3, 10, "o", 100, v, int(Xc["o"][3, 10, 100])))


def prepare():
    import torch
    from transformers import BitNetConfig, BitNetForCausalLM, DynamicCache
    from transformers.integrations.bitnet import AutoBitLinear
    import transformers
    from tokenizers import Tokenizer
    import bitnet_demo as B
    torch.manual_seed(0)
    os.makedirs(OUTD, exist_ok=True)
    t0 = time.time()
    st = LocalST()
    Zq = np.load(QPROJ)
    ids = [int(i) for i in Zq["ids"]]
    tok = Tokenizer.from_str(B.cached("tokenizer.json", lambda: B.http_whole("tokenizer.json")).decode())
    L0Z = np.load(L0)
    for m in BN.ROWS:
        h = hashlib.sha256(np.asarray(st.raw(tname(0, m) + ".weight")).tobytes()).hexdigest()
        if h != str(L0Z[f"{m}.sha256"]):
            sys.exit(f"layer 0 {m}: bytes differ from the ones verified in milestone 4")
    W, ws = load_ternary(st)
    nw = sum(w.size for w in W.values())
    print(f"  {len(W)} ternary matrices ({nw:,} weights) unpacked; numpy == Hugging Face's unpack_weights for all; "
          f"layer 0 bytes == milestone 4's ({time.time() - t0:.0f} s)", flush=True)

    # ---- engine weight file: per layer, per run, 4 engine slices padded to 4 KB each
    meta = dict(engines=N_ENG, page=PAGE, jobs=[], written="19 Nov 2026")
    hsh = hashlib.sha256()
    wpath = os.path.join(OUTD, "eng_w.bin")
    off = 0
    with open(wpath + ".part", "wb") as f:
        for l in range(BN.NL):
            for job, mats in BN.JOBS:
                Wj = np.concatenate([W[l, m] for m in mats])
                rows = equal_rows(Wj.shape[0], N_ENG)
                edges = np.cumsum([0] + rows)
                packs = [pack_fast(Wj[edges[e]:edges[e + 1]]) for e in range(N_ENG)]
                if l == 0 and job == "o":
                    for e in range(N_ENG):
                        if packs[e] != D.pack_weights(Wj[edges[e]:edges[e + 1]]):
                            sys.exit("pack_fast != eng_data.pack_weights")
                region = (max(len(p[0]) for p in packs) + PAGE - 1) // PAGE * PAGE
                blob = b"".join(p[0] + b"\0" * (region - len(p[0])) for p in packs)
                f.write(blob)
                hsh.update(blob)
                meta["jobs"].append(dict(l=l, job=job, R=int(Wj.shape[0]), K=int(Wj.shape[1]), rows=rows,
                                         C=packs[0][1], G=[p[2] for p in packs], region=region, offset=off,
                                         nbytes=sum(len(p[0]) for p in packs)))
                off += len(blob)
    os.replace(wpath + ".part", wpath)
    meta["eng_w_sha256"] = hsh.hexdigest()
    meta["eng_w_bytes"] = off
    emb_raw = np.asarray(st.raw("model.embed_tokens.weight"))
    open(os.path.join(OUTD, "embed.bf16"), "wb").write(emb_raw.tobytes())
    meta["embed_sha256"] = hashlib.sha256(emb_raw.tobytes()).hexdigest()
    meta["vocab"], meta["hidden"] = st.hdr["model.embed_tokens.weight"]["shape"]
    P = params(st, ws)
    np.savez(os.path.join(OUTD, "params.npz"), ids=np.array(ids), ngen=NGEN, stop=np.array(STOP), **P)
    print(f"  eng_w.bin {off / 1e6:.1f} MB (packed for {N_ENG} engines, checked against eng_data.pack_weights), "
          f"embed.bf16 {emb_raw.nbytes / 1e6:.1f} MB, params.npz ({time.time() - t0:.0f} s)", flush=True)

    # ---- Hugging Face's model, all 30 layers
    cfg = json.loads(B.cached("config.json", lambda: B.http("config.json")))
    c = {k: v for k, v in cfg.items() if k not in ("quantization_config", "auto_map", "architectures")}
    conf = BitNetConfig(**c)
    conf._attn_implementation = "eager"
    E32 = st.bf16("model.embed_tokens.weight")
    model = BitNetForCausalLM(conf).float().eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(torch.from_numpy(E32))
        if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
            sys.exit("lm_head is not tied to the embedding")
        model.model.norm.weight.copy_(torch.from_numpy(P["final_norm"]))
        for l in range(BN.NL):
            for nm in BN.NORMS:
                model.model.layers[l].get_submodule(nm).weight.copy_(torch.from_numpy(P[f"norm.{l}.{nm}"]))
    Wf = {k: torch.from_numpy(v.astype(np.float32)) for k, v in W.items()}
    xrec = {}

    class ExactLinear(torch.nn.Module):
        """HF's ActQuant expression, then y = W @ xq exactly (float32 matmul of integers whose partial sums stay
        below 2^24 = exact), then y / scale * weight_scale."""
        def __init__(self, l, m):
            super().__init__()
            self.l, self.m = l, m

        def forward(self, input):
            a = input.float()
            scale = 127 / a.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5)
            xq = (a * scale).round().clamp(-128, 127)
            y = xq @ Wf[self.l, self.m].T
            xrec.setdefault((self.l, self.m), []).append(xq.reshape(-1, xq.shape[-1]).to(torch.int8).numpy().copy())
            return (y / scale * float(ws[self.l, self.m])).to(input.dtype)

    def swap(make):
        for l in range(BN.NL):
            lay = model.model.layers[l]
            for m in BN.ROWS:
                setattr(lay.get_submodule(BN.PART[m]), m, make(l, m))

    def hf_greedy():
        cache = DynamicCache(config=conf)
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True)
            gen, lgs = [], []
            while True:
                lg = out.logits[0, -1].float().numpy().copy()
                nxt = int(lg.argmax())
                gen.append(nxt)
                lgs.append(lg)
                if nxt in STOP or len(gen) == NGEN:
                    return gen, np.stack(lgs)
                out = model(input_ids=torch.tensor([[nxt]]), past_key_values=cache, use_cache=True)

    swap(ExactLinear)
    genX, lgX = hf_greedy()
    print(f"  run X (HF float32, exact products): {tok.decode(genX)!r} ({time.time() - t0:.0f} s)", flush=True)
    # y = W @ xq really exact in float32: one product per matrix of layer 0 recomputed in int64
    for m in BN.ROWS:
        xq = xrec[0, m][0][0].astype(np.int64)
        yf = (Wf[0, m] @ torch.from_numpy(xq.astype(np.float32))).numpy()
        if not np.array_equal(yf.astype(np.int64), W[0, m].astype(np.int64) @ xq):
            sys.exit("float32 product not exact")

    def to_bitlinear(l, m):
        R, K = W[l, m].shape
        lin = AutoBitLinear(K, R, bias=False, dtype=torch.bfloat16, online_quant=False)
        lin.weight.data = torch.from_numpy(W[l, m]).to(torch.bfloat16)
        lin.weight_scale.data = torch.tensor([float(ws[l, m])], dtype=torch.bfloat16)
        return lin
    rot = model.model.rotary_emb
    inv = (rot.inv_freq.clone(), rot.original_inv_freq.clone())
    model.to(torch.bfloat16)
    rot.inv_freq, rot.original_inv_freq = inv          # HF keeps the RoPE frequencies in float32 when it loads bf16
    swap(to_bitlinear)
    genA, lgA = hf_greedy()
    print(f"  run A (HF as shipped, bf16):        {tok.decode(genA)!r} ({time.time() - t0:.0f} s)", flush=True)
    del model

    # ---- run N: bitnet_np, the board's code, with exact numpy products
    Wjob = {}
    for l in range(BN.NL):
        for job, mats in BN.JOBS:
            Wjob[l, job] = np.concatenate([Wf[l, m].numpy() for m in mats])
    Wf.clear()
    recs = []
    genN, lgN, hN = np_greedy(P, lambda l, job, xq: (Wjob[l, job] @ xq.astype(np.float32)).astype(np.int64), E32, ids,
                              rec=lambda l, job, xq, y: recs.append((l, job, xq, y)))
    print(f"  run N (bitnet_np, numpy products):  {tok.decode(genN)!r} ({time.time() - t0:.0f} s)", flush=True)
    RN = records_to_arrays(recs)

    # ---- compare N with X. Free-running, the two cannot stay bit-identical (an activation on a rounding boundary
    # flips with the last float bit and the flip propagates); so N is replayed with X's int8 activations forced:
    # every one of X's activations must be what bitnet_np computes, up to rounding at a boundary, and the logits
    # must then agree to float precision.
    T = RN["qkv"][0].shape[0]
    TX = len(ids) + len(genX) - 1
    XR = {job: np.stack([np.concatenate(xrec[l, mats[0]])[:TX] for l in range(BN.NL)], axis=1) for job, mats in BN.JOBS}
    agree = {job: float((XR[job][:T] == RN[job][0][:TX]).mean()) for job, _ in BN.JOBS}
    feedX = ids + genX[:-1]
    RS, hR = replay(P, E32, feedX, XR, lambda t, l, job, xq: (Wjob[l, job] @ xq.astype(np.float32)).astype(np.int64))
    lgR = hR[len(ids) - 1:] @ E32.T
    relR = max(float(np.linalg.norm(lgR[i] - lgX[i]) / np.linalg.norm(lgX[i])) for i in range(len(genX)))
    n = min(len(lgX), len(lgN))
    rel = [float(np.linalg.norm(lgN[i] - lgX[i]) / np.linalg.norm(lgX[i])) for i in range(n)]
    relA = [float(np.linalg.norm(lgA[i] - lgX[i]) / np.linalg.norm(lgX[i])) for i in range(min(len(lgA), len(lgX)))]
    same = sum(a == b for a, b in zip(genN, genX))
    print(f"  replay of X in bitnet_np ({RS['values']:,} int8 activations forced): "
          + (f"every one is bitnet_np's own value or a boundary case ({RS['boundary_flips']} within "
             f"{RS['max_past_half']:.1e} of x.5)" if RS["ok"] else f"WRONG activations: {RS['wrong'][:3]}")
          + f"; logits then agree with HF's to {relR:.1e}")
    print(f"  free-running N vs X: tokens {same}/{len(genX)} identical; int8 activations identical: "
          + ", ".join(f"{j} {100 * a:.1f}%" for j, a in agree.items()) + f"; logits differ by up to {max(rel):.1e}")
    print(f"  A vs X (HF bf16 as shipped vs float32): tokens {sum(a == b for a, b in zip(genA, genX))}/{len(genX)} "
          f"identical; logits differ by up to {max(relA):.1e} (the same rounding cascade)")
    negR = replay_negative_control(P, E32, feedX, XR,
                                   lambda t, l, job, xq: (Wjob[l, job] @ xq.astype(np.float32)).astype(np.int64))
    print(f"  replay negative control (one recorded activation moved by 2): {'caught exactly' if negR else 'NOT CAUGHT'}")
    ok = RS["ok"] and relR < 1e-4 and negR
    if not ok:
        sys.exit("bitnet_np does not reproduce Hugging Face's model")
    np.savez_compressed(os.path.join(OUTD, "ref.npz"), ids=np.array(ids), genA=np.array(genA), genX=np.array(genX),
                        genN=np.array(genN), lgN=lgN, lgX=lgX, hN=hN, text=tok.decode(ids), textN=tok.decode(genN),
                        textA=tok.decode(genA), transformers=transformers.__version__,
                        **{f"xN_{j}": RN[j][0] for j, _ in BN.JOBS})
    meta.update(prompt=tok.decode(ids), genN=genN, textN=tok.decode(genN), genA=genA, textA=tok.decode(genA),
                n_vs_x=dict(replay=RS, replay_logits_rel=relR, free_tokens_same=same, free_logits_rel_max=max(rel),
                            free_xq_identical=agree),
                a_vs_x=dict(tokens_same=sum(a == b for a, b in zip(genA, genX)), logits_rel_max=max(relA)),
                transformers=transformers.__version__)
    json.dump(meta, open(os.path.join(OUTD, "meta.json"), "w"), indent=1)
    print(f"  saved {os.path.relpath(OUTD, HERE)}/ ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------ audit of a board run

def find_wrong(Wjob, xs, ys):
    """xs (T, NL, K) int8, ys (T, NL, R) int32 for one job -> list of (t, l, row, y_board - y_true)."""
    bad = []
    for l in range(BN.NL):
        Y = (xs[:, l].astype(np.float32) @ Wjob[l].T).astype(np.int64)        # exact (|partial sums| < 2^24)
        d = ys[:, l].astype(np.int64) - Y
        for t, r in zip(*np.nonzero(d)):
            bad.append((int(t), l, int(r), int(d[t, r])))
    return bad


def audit(Zb, log=print):
    """Zb: the board's records (dict-like). Returns (ok, summary dict)."""
    st = LocalST()
    W, _ = load_ternary(st, check_hf=False)
    meta = json.load(open(os.path.join(OUTD, "meta.json")))
    Wjob = {job: [np.concatenate([W[l, m] for m in mats]).astype(np.float32) for l in range(BN.NL)]
            for job, mats in BN.JOBS}
    del W
    S, ok = {}, True
    # 1. every product of the main run
    T = Zb["x_qkv"].shape[0]
    nprod = 0
    wrong = []
    for job, _ in BN.JOBS:
        wrong += [(job,) + w for w in find_wrong(Wjob[job], Zb[f"x_{job}"], Zb[f"y_{job}"])]
        nprod += Zb[f"y_{job}"].size
    S["products_rows_checked"] = int(nprod)
    S["products_wrong"] = wrong[:10]
    ok &= not wrong
    log(f"  products: {T} tokens x {BN.NL} layers x 4 runs, {nprod:,} result rows recomputed on the PC: "
        + ("every one exact" if not wrong else f"{len(wrong)} WRONG, first {wrong[:3]}"))
    # 2. the audit's own negative control: one result changed by 1 must be found, and only it
    yc = Zb["y_down"].copy()
    tt, ll, rr = min(5, T - 1), 3, 100
    yc[tt, ll, rr] += 1
    neg = find_wrong(Wjob["down"], Zb["x_down"], yc)
    c_neg = neg == [(tt, ll, rr, 1)]
    S["audit_negative_control"] = c_neg
    ok &= c_neg
    log(f"  audit negative control (one result changed by +1 in a copy): {'found exactly it' if c_neg else 'NOT FOUND: ' + str(neg[:3])}")
    # 3. planted weight: exactly one wrong row in the planted run; the restored run equals the main run
    pl = json.loads(str(Zb["planted"]))
    pw = []
    for job, _ in BN.JOBS:
        pw += [(job,) + w for w in find_wrong(Wjob[job], Zb[f"px_{job}"], Zb[f"py_{job}"])]
    want = [(pl["job"], 0, pl["layer"], pl["row"], pl["delta_expected"])]
    c_pl = pw == want and pl["delta_expected"] != 0
    restored = all(np.array_equal(Zb[f"rx_{j}"], Zb[f"x_{j}"][:1]) and np.array_equal(Zb[f"ry_{j}"], Zb[f"y_{j}"][:1])
                   for j, _ in BN.JOBS)
    S["planted"] = dict(pl, found=pw[:5], caught=c_pl, restored_equal=restored)
    ok &= c_pl and restored
    log(f"  planted weight (layer {pl['layer']} {pl['job']}, engine {pl['engine']}, row {pl['row']}, input {pl['lane']}, "
        f"{pl['w_old']} -> {pl['w_new']}): " + (f"the audit finds exactly that row, off by exactly {pl['delta_expected']}"
                                                 if c_pl else f"NOT as expected: {pw[:3]}")
        + f"; restored run {'identical to the main run' if restored else 'DIFFERS'}")
    # 4. logits and tokens
    E32 = (np.fromfile(os.path.join(OUTD, "embed.bf16"), dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    E32 = E32.reshape(meta["vocab"], meta["hidden"])
    ids = [int(i) for i in Zb["ids"]]
    gen = [int(i) for i in Zb["gen"]]
    lg, hf = Zb["logits"], Zb["hfinal"]
    n0 = len(ids) - 1
    rel = [float(np.linalg.norm(lg[i] - E32 @ hf[n0 + i]) / np.linalg.norm(lg[i])) for i in range(len(gen))]
    amax = all(int(np.argmax(lg[i])) == gen[i] == int(np.argmax(E32 @ hf[n0 + i])) for i in range(len(gen)))
    c_lg = max(rel) < 1e-5 and amax
    S["logits_rel_max"], S["tokens_are_argmax"] = max(rel), amax
    ok &= c_lg
    log(f"  output layer on the ARM: logits == embedding @ final hidden state to {max(rel):.1e} (float32 order); "
        f"every token is their argmax: {'yes' if amax else 'NO'}")
    # 5. the ARM's part: replay the board's run in bitnet_np on the PC with its recorded activations and results;
    # every activation the board fed the engines must be what bitnet_np computes from the results before it
    P = dict(np.load(os.path.join(OUTD, "params.npz")))
    feed = ids + gen[:-1]
    RS, hR = replay(P, E32, feed, {j: Zb[f"x_{j}"] for j, _ in BN.JOBS},
                    lambda t, l, job, xq: Zb[f"y_{job}"][t, l].astype(np.int64))
    hrel = float(np.max(np.linalg.norm(hf - hR, axis=1) / np.linalg.norm(hR, axis=1)))
    negR = replay_negative_control(P, E32, feed, {j: Zb[f"x_{j}"] for j, _ in BN.JOBS},
                                   lambda t, l, job, xq: Zb[f"y_{job}"][t, l].astype(np.int64))
    S["replay_negative_control"] = negR
    log(f"  replay negative control (a copy with one activation moved by 2): {'caught exactly' if negR else 'NOT CAUGHT'}")
    c_rp = RS["ok"] and hrel < 1e-4 and negR
    S["replay"], S["replay_hidden_rel_max"] = RS, hrel
    ok &= c_rp
    log(f"  ARM side replayed on the PC ({RS['values']:,} int8 activations): "
        + (f"every one is what the PC computes, or a boundary case ({RS['boundary_flips']} within "
           f"{RS['max_past_half']:.1e} of x.5)" if RS["ok"] else f"WRONG activations {RS['wrong'][:3]}")
        + f"; final hidden states agree to {hrel:.1e}")
    ref = np.load(os.path.join(OUTD, "ref.npz"))
    genN = [int(i) for i in ref["genN"]]
    same = sum(a == b for a, b in zip(gen, genN))
    S.update(tokens=gen, tokens_same_as_pc=same, tokens_pc=genN)
    log(f"  tokens: {same}/{len(genN)} identical to the PC's own free run of the same code (reported, not required: "
        "a boundary case can round the other way on the other machine)")
    S["ok"] = bool(ok)
    return bool(ok), S


if __name__ == "__main__":
    if sys.argv[1:] != ["prepare"]:
        sys.exit(__doc__)
    prepare()

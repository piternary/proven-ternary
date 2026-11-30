#!/usr/bin/env python3
"""BitCPM-CANN-8B for the KV260's engines, PC side (21 Nov 2026). Data in /data/bitcpm/8b-board (BITCPM_BOARD_DATA).

    python3 bitcpm/fetch.py 8b                                                   (once: /data/bitcpm/8b, SHA-256 checked)
    PYTHONPATH=~/.local/lib/ternary-hf:~/.local/lib/ternary-demo python3 bitcpm/bc_prep.py prepare
        reference runs -> ref.npz, params.npz, embed.bf16, lm_head.bf16
    ... bc_prep.py head      int8 copy of the output layer (head_w.bin, head.npz) + the certificate on the reference
                             run's real hidden states
    ... bc_prep.py pack      eng_w5.bin (every ternary matrix of all 32 layers, 5 trits per byte, 4 engines) + meta.json

prepare:
  X  bitcpm/model.py's build_minicpm in int16 mode (Hugging Face's Llama in float32 with MiniCPM's constants folded in;
     checked here again against the literal MiniCPM forward): greedy run of the chat prompt; every int16 activation
     recorded. Its products are exact (hi/lo halves: |partial sums| <= 128 * 16384 < 2^24; checked in int64 on layer 0).
  N  bitcpm/bc_np.py (the code the board mirrors) with exact products from the same codes        - must match X
  N is checked against X by a replay (bc_np with X's int16 activations forced: each must be bc_np's own value or bc_np's
  value must lie within TOL of a rounding boundary), plus its negative control (one activation moved by 2: caught).
  TOL is in int16 steps (0.1): float32 differences between torch and numpy (summation order in RMSNorm, attention) move
  x * sx by up to ~32639 x a few ulp; a real error moves it by >= 0.5.
Engine runs (no hardware change; the milestone 8 bitstream, 2 token slots per run: here hi and lo of ONE token):
per layer qkv (4608 x 4096), o (4096 x 4096), gate_up as 2 runs of 16384 rows, down (4096 x 16384) as 2 runs of 8192
inputs (the x memory holds 8192) whose results the ARM adds. Accumulator: 128 x 8192 = 1,048,576 (limit 2,391,484)."""
import hashlib, json, os, sys, time
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bitcpm"))
sys.path.insert(0, os.path.join(HERE, "engine"))
import bc_np as F
import eng_data as D

SRC = os.path.join(os.environ.get("BITCPM_DATA", "/data/bitcpm"), "8b")
OUTD = os.environ.get("BITCPM_BOARD_DATA", "/data/bitcpm/8b-board")
N_ENG, PAGE, NGEN = 4, 4096, 20
BOS, STOP = 1, (2, 73440)                        # <s>; </s> and <|im_end|> (generation_config.json eos_token_id)
USER = "In two sentences: why do ternary weights make AI hardware cheaper?"
KMAX, GMAX = 8192, 1024                          # tern_eng5: x memory 512 chunks x 16; acc memory 1024 groups
TOL = 0.1
JM = {"qkv": "q_proj", "o": "o_proj", "gate_up": "gate_proj", "down": "down_proj"}


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(SRC, "tokenizer.json"))


def prompt_ids(tok):
    """tokenizer_config.json's chat template (one user message, add_generation_prompt) after <s> (add_bos_token)."""
    text = f"<|im_start|>user\n{USER}<|im_end|>\n<|im_start|>assistant\n"
    ids = [BOS] + tok.encode(text, add_special_tokens=False).ids
    for sp in ("<|im_start|>", "<|im_end|>"):
        if tok.token_to_id(sp) is None or ids.count(tok.token_to_id(sp)) != (2 if sp == "<|im_start|>" else 1):
            sys.exit(f"{sp} is not one token in the prompt")
    return ids


def bf16_np(t):
    """bf16 torch tensor -> float32 numpy (exact)."""
    import torch
    return (t.contiguous().view(torch.int16).numpy().view("<u2").astype(np.uint32) << 16).view(np.float32)


def np_greedy(P, prod, E, LMH, ids, ngen=NGEN):
    m = F.BitCPM(P, prod)
    feed, gen, hs = list(ids), [], []
    i = 0
    while True:
        h = m.step(E[feed[i]])
        hs.append(h)
        if i >= len(ids) - 1:
            nxt = int(np.argmax(LMH @ h))
            gen.append(nxt)
            if nxt in STOP or len(gen) == ngen:
                break
            feed.append(nxt)
        i += 1
    return gen, np.stack(hs)


def replay(P, E, feed, Xr, prod, tol=TOL):
    """bc_np over `feed` with every int16 activation forced to the recorded Xr[job][t, l]; each must be bc_np's own
    value, or bc_np's value must lie within tol of a rounding boundary next to it. Returns (stats, final hiddens)."""
    S = dict(values=0, boundary_flips=0, max_past_half=0.0, wrong=[])

    def qhook(t, l, job, a):
        own, s = F.quant16(a)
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

    m = F.BitCPM(P, prod, qhook=qhook)
    hs = [m.step(E[tok]) for tok in feed]
    S["wrong"] = S["wrong"][:10]
    S["ok"] = not S["wrong"]
    return S, np.stack(hs)


def torch_prod(model):
    """prod(l, job, x16) from the exact model's own float32 codes: S = 256 (C @ hi) + (C @ lo), exact."""
    import torch
    C = {(l, m): model.model.layers[l].get_submodule(F.PART[m]).get_submodule(m).c for l in range(F.NL) for m in F.ROWS}

    def prod(l, job, x16):
        hl = torch.from_numpy(np.stack(F.split16(x16), axis=1).astype(np.float32))      # (K, 2): hi, lo
        out = []
        for m in dict(F.JOBS)[job]:
            with torch.no_grad():
                y = (C[l, m] @ hl).numpy().astype(np.int64)
            out.append(256 * y[:, 0] + y[:, 1])
        return np.concatenate(out)
    return prod


def prepare():
    import torch
    from transformers import DynamicCache
    import model as BM
    torch.manual_seed(0)
    os.makedirs(OUTD, exist_ok=True)
    t0 = time.time()
    model, tok, info = BM.build_minicpm("8b", "int16", check=True)
    if info["token"] != info["ref_token"]:
        sys.exit("exact model and literal MiniCPM reference disagree")
    ids = prompt_ids(tok)
    print(f"  exact int16 model built and checked ({time.time() - t0:.0f} s); prompt {len(ids)} tokens: {ids}", flush=True)
    maxlen = len(ids) + NGEN
    P = {}
    for l in range(F.NL):
        lay = model.model.layers[l]
        for nm in F.NORMS:
            P[f"norm.{l}.{nm}"] = lay.get_submodule(nm).weight.detach().numpy().astype(np.float32).copy()
        P[f"m.{l}"] = np.concatenate([lay.get_submodule(F.PART[m]).get_submodule(m).m.numpy()
                                      for _, ms in F.JOBS for m in ms]).astype(np.float32)
        assert P[f"m.{l}"].shape == (F.MS,)
    P["final_norm"] = model.model.norm.weight.detach().numpy().astype(np.float32).copy()
    with torch.no_grad():
        ch, sh = model.model.rotary_emb(torch.zeros(1, 1, dtype=torch.float32), torch.arange(maxlen)[None])
    P["cos"], P["sin"] = ch[0].numpy().copy(), sh[0].numpy().copy()
    assert P["cos"].shape == (maxlen, F.HD)

    sd = BM.load_sd("8b")
    E32 = bf16_np(sd["model.embed_tokens.weight"])
    LMH = bf16_np(sd["lm_head.weight"])
    assert E32.shape == LMH.shape == (F.VOCAB, F.H)
    # the exact model's embedding is E * 12 in float32: the same as bc_np's per-row multiply
    emb12 = model.model.embed_tokens.weight.detach()[torch.tensor(ids)].numpy()
    if not np.array_equal(emb12, E32[ids] * np.float32(F.SCALE_EMB)):
        sys.exit("embedding x 12 differs from the exact model's")
    if not np.array_equal(model.lm_head.weight.detach()[:1000].numpy(), LMH[:1000] / np.float32(16)):
        sys.exit("lm_head / 16 differs from the exact model's")
    for name, fn in (("model.embed_tokens.weight", "embed.bf16"), ("lm_head.weight", "lm_head.bf16")):
        sd[name].contiguous().view(torch.int16).numpy().tofile(os.path.join(OUTD, fn))
    del sd

    xrec = {}
    Q16 = F.Q16

    def hook(mod, inp, l, m):
        a = inp[0].float()
        mx = a.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5)
        sx = mx.reciprocal() * Q16
        x16 = (a * sx).round().clamp(-Q16, Q16)
        xrec.setdefault((l, m), []).append(x16.reshape(-1, x16.shape[-1]).numpy().astype(np.int16))
    hooks = [model.model.layers[l].get_submodule(F.PART[m]).get_submodule(m).register_forward_pre_hook(
        lambda mod, inp, l=l, m=m: hook(mod, inp, l, m)) for l in range(F.NL) for m in JM.values()]
    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True)
        genX = []
        while True:
            nxt = int(out.logits[0, -1].float().argmax())
            genX.append(nxt)
            if nxt in STOP or len(genX) == NGEN:
                break
            out = model(input_ids=torch.tensor([[nxt]]), past_key_values=cache, use_cache=True)
    for hk in hooks:
        hk.remove()
    print(f"  run X (exact int16 model, Hugging Face float32): {tok.decode(genX)!r} ({time.time() - t0:.0f} s)", flush=True)
    XR = {job: np.stack([np.concatenate(xrec[l, JM[job]]) for l in range(F.NL)], axis=1) for job in JM}
    feedX = ids + genX[:-1]
    assert all(v.shape[0] == len(feedX) for v in XR.values())
    prod = torch_prod(model)
    # the float32 products are exact: layer 0, every job, last position, recomputed in int64 from int8 codes
    for job, mats in F.JOBS:
        x16 = XR[job][-1, 0]
        Wi = np.concatenate([model.model.layers[0].get_submodule(F.PART[m]).get_submodule(m).c.numpy().astype(np.int8)
                             for m in mats]).astype(np.int64)
        if not np.array_equal(prod(0, job, x16), Wi @ x16.astype(np.int64)):
            sys.exit(f"float32 product of layer 0 {job} not exact")
    print("  products exact (layer 0, every job, int64 recomputation)", flush=True)

    genN, hN = np_greedy(P, prod, E32, LMH, ids)
    print(f"  run N (bc_np, exact products):                   {tok.decode(genN)!r} ({time.time() - t0:.0f} s)",
          flush=True)
    RS, hR = replay(P, E32, feedX, XR, prod)
    tokR = [int(t) for t in (hR[len(ids) - 1:] @ LMH.T).argmax(1)]
    print(f"  replay of X's {RS['values']:,} int16 activations in bc_np: wrong {len(RS['wrong'])} {RS['wrong'][:3]}, "
          f"boundary cases {RS['boundary_flips']} (max {RS['max_past_half']:.2e} past x.5, tolerance {TOL}); tokens "
          f"from the replay == X's: {tokR == genX}", flush=True)
    Xc = {j: v[:4].copy() for j, v in XR.items()}
    v = int(Xc["o"][3, 10, 100])
    Xc["o"][3, 10, 100] = v + 2 if v <= Q16 - 2 else v - 2
    S2, _ = replay(P, E32, feedX[:4], Xc, prod)
    neg = bool(S2["wrong"] and S2["wrong"][0] == (3, 10, "o", 100, v, int(Xc["o"][3, 10, 100])))
    print(f"  replay negative control (one activation moved by 2): {'caught exactly' if neg else 'NOT CAUGHT'}", flush=True)
    ok = RS["ok"] and tokR == genX and neg
    np.savez(os.path.join(OUTD, "params.npz"), ids=np.array(ids), ngen=NGEN, stop=np.array(STOP), **P)
    np.savez(os.path.join(OUTD, "ref.npz"), ids=np.array(ids), genX=np.array(genX), genN=np.array(genN), hN=hN, hR=hR,
             **{f"xr_{j}": v for j, v in XR.items()})
    same = lambda a, b: f"{sum(x == y for x, y in zip(a, b))}/{max(len(a), len(b))}"
    print(f"  tokens: N vs X {same(genN, genX)} (reported: free runs can split on a rounding boundary)")
    print(f"PREPARE: {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return ok


def bf16_file(fn, rows=slice(None)):
    mm = np.memmap(os.path.join(OUTD, fn), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    return (np.asarray(mm[rows]).astype(np.uint32) << 16).view(np.float32)


def head():
    """int8 copy of the untied lm_head (per-row scale, engine/lm_head.py) and the certificate on every real hidden state
    of run N: candidates per position, bound held on every row, certified token == argmax of the float32 logits."""
    import lm_head as LH
    t0 = time.time()
    E = bf16_file("lm_head.bf16")
    V, K = E.shape
    q8 = np.empty((V, K), np.int8)
    parts = []
    for a in range(0, V, 16384):
        q, e, dmax, q1, M = LH.quant_rows(E[a:a + 16384])
        q8[a:a + 16384] = q
        parts.append((e, dmax, q1, M))
    e, dmax, q1, M = (np.concatenate([p[i] for p in parts]) for i in range(4))
    rows = LH.split_rows(V, N_ENG)
    q8.tofile(os.path.join(OUTD, "head_w.bin"))
    np.savez(os.path.join(OUTD, "head.npz"), e=e, dmax=dmax, q1=q1, M=M, rows=np.array(rows))
    print(f"  head_w.bin: {V} x {K} int8 ({V * K / 1e6:.1f} MB); rows per engine {rows} ({time.time() - t0:.0f} s)",
          flush=True)
    Z = np.load(os.path.join(OUTD, "ref.npz"))
    Hs = Z["hN"]
    E64 = E.astype(np.float64)
    qf = q8.astype(np.float64)
    ok, sizes = True, []
    for t in range(len(Z["ids"]) - 1, Hs.shape[0]):
        h = Hs[t]
        xq, s, rmax, h1 = LH.quant_x(h)
        S = (qf @ xq.astype(np.float64)).astype(np.int64)
        A, U, cand = LH.certify(S, e, dmax, q1, M, s, rmax, h1, K)
        held = bool((np.abs(E64 @ h.astype(np.float64) - A) <= U).all())
        tok = int(cand[int(np.argmax(LH.f32_logits(E[cand], h)))])
        full = int(np.argmax(LH.f32_logits(E, h)))
        sizes.append(len(cand))
        ok &= held and tok == full
        print(f"  position {t:2d}: {len(cand):5d} candidates; bound held on all {V} rows: {held}; certified token {tok} "
              f"== full float32 argmax {full}: {tok == full}", flush=True)
    print(f"  candidates per generated position: median {int(np.median(sizes))}, max {max(sizes)}")
    print(f"HEAD: {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return ok


def runs_of(l):
    """The 6 engine runs of layer l: (job, part, row range in the job's fused matrix, column range)."""
    gu, kd = F.RJ["gate_up"] // 2, F.FF // 2
    return ([("qkv", 0, (0, F.RJ["qkv"]), (0, F.H)), ("o", 0, (0, F.H), (0, F.H))]
            + [("gate_up", p, (p * gu, (p + 1) * gu), (0, F.H)) for p in range(2)]
            + [("down", p, (0, F.H), (p * kd, (p + 1) * kd)) for p in range(2)])


def codes(sd, l):
    """Layer l's int8 ternary codes per matrix, from the original checkpoint (bitcpm/model.py's ternary(): raises
    unless every row is 0 / +-m_r exactly)."""
    import model as BM
    return {m: BM.ternary(sd[f"model.layers.{l}.{F.PART[m]}.{m}.weight"])[0].numpy() for m in F.ROWS}


def pack():
    import pack5 as P5
    import model as BM
    t0 = time.time()
    sd = BM.load_sd("8b")
    jobs5, off, hsh, nw = [], 0, hashlib.sha256(), 0
    out = os.path.join(OUTD, "eng_w5.bin")
    with open(out + ".part", "wb") as fout:
        for l in range(F.NL):
            W = codes(sd, l)
            fused = {job: np.concatenate([W[m] for m in mats]) for job, mats in F.JOBS}
            for job, part, (r0, r1), (c0, c1) in runs_of(l):
                Wm = fused[job][r0:r1, c0:c1]
                R, K = Wm.shape
                nw += Wm.size
                if K > KMAX or K % D.L or 128 * K > 2391484:
                    sys.exit(f"layer {l} {job}.{part}: K = {K} does not fit the x memory / accumulator")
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
    meta = dict(model="openbmb/BitCPM-CANN-8B", source=json.load(open(os.path.join(SRC, "SOURCE.json"))),
                engines=N_ENG, page=PAGE, layers=F.NL, hidden=F.H, vocab=F.VOCAB, jobs5=jobs5,
                eng_w5_sha256=hsh.hexdigest(), eng_w5_bytes=off, written="21 Nov 2026")
    meta["head_rows"] = [int(r) for r in np.load(os.path.join(OUTD, "head.npz"))["rows"]]
    for fn in ("head_w.bin", "head.npz", "params.npz", "embed.bf16", "lm_head.bf16"):
        meta[fn.replace(".", "_") + "_sha256"] = P5.sha256_file(os.path.join(OUTD, fn))
    json.dump(meta, open(os.path.join(OUTD, "meta.json"), "w"), indent=1)
    print(f"PACK: eng_w5.bin {off / 1e6:.1f} MB, {nw:,} weights in {len(jobs5)} runs, every slice unpacks to its "
          f"matrix ({time.time() - t0:.0f} s)")
    return True


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("prepare", "head", "pack"):
        sys.exit(0 if globals()[cmd]() else 1)
    sys.exit(__doc__)

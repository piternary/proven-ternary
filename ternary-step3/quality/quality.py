#!/usr/bin/env python3
"""Does the 7B model answer better than the 2B one? ARC-Challenge, scored the standard way (20 Nov 2026).

    PYTHONPATH=~/.local/lib/ternary-hf:~/.local/lib/ternary-demo python3 quality/quality.py falcon|bitnet [--n N] [--time]
    ... quality/quality.py bitcpm3b-fp|bitcpm3b-int8|bitcpm3b-int16|bitcpm8b-int16 [--n N]   (BitCPM-CANN, bitcpm/model.py; 20 Nov)

Questions: allenai/ai2_arc ARC-Challenge test (1172, quality/data/arc_challenge_test.json, from the HF datasets server;
SHA-256 printed). Scoring as EleutherAI's lm-evaluation-harness task arc_challenge (zero-shot): context
"Question: {question}\\nAnswer:", each choice " {text}" scored by the sum of its tokens' log-probabilities; acc = the
highest sum is the gold answer; acc_norm = the same with each sum divided by the choice's length in characters (the
number papers usually quote). Tokens as the harness does for causal models: no special tokens, continuation = encode(
context + choice)[len(encode(context)):].
Models: Hugging Face's own model classes (Falcon: LlamaForCausalLM; BitNet: BitNetForCausalLM) in float32 with every
ternary matrix replaced by the arithmetic the KV260's engines do: xq = round(x * 127 / max|x|) per token (HF's
expression), y = W @ xq EXACTLY (integers below 2^24 in float32), then HF's scaling. So these are the board's models.
Check before scoring: the model's greedy token after the reference prompt == the stored reference run's first token.
Results: quality/out/<model>.json (per question log-likelihoods + summary).
--mc (21 Nov): multiple-choice format instead: context "Question: {q}\nA. {c1}\nB. {c2}...\nAnswer:", the model's
log-probability of " A", " B", ... as the next token (each letter must be exactly one token after the context; checked);
acc = the gold letter is the most probable. One forward pass per question. -> quality/out/<model>_mc.json."""
import json, hashlib, os, sys, time
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QD = os.path.join(HERE, "quality")
DATA = os.path.join(QD, "data", "arc_challenge_test.json")
OUT = os.path.join(QD, "out")


def build_falcon():
    import torch
    sys.path.insert(0, os.path.join(HERE, "falcon"))
    import falcon_np as F
    import model as MD
    from transformers import LlamaConfig, LlamaForCausalLM
    st = MD.LocalST()
    W, ws = MD.load_ternary(st, check_hf=False)
    P = MD.params(st, ws)
    cfg = json.load(open(os.path.join(MD.CACHE, "config.json")))
    cfg.pop("quantization_config")
    conf = LlamaConfig(**cfg)
    conf._attn_implementation = "eager"
    model = LlamaForCausalLM(conf).float().eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(torch.from_numpy(st.bf16("model.embed_tokens.weight")))
        model.lm_head.weight.copy_(torch.from_numpy(st.bf16("lm_head.weight")))
        model.model.norm.weight.copy_(torch.from_numpy(P["final_norm"]))
        for l in range(F.NL):
            for nm in F.NORMS:
                model.model.layers[l].get_submodule(nm).weight.copy_(torch.from_numpy(P[f"norm.{l}.{nm}"]))

    class Exact(torch.nn.Module):
        """HF BitLinear (Falcon): xq = round(x * ((1/max|x|) * 127)), y = (W @ xq) / (weight_scale * scale)."""
        def __init__(self, w, s):
            super().__init__()
            self.w, self.s = torch.from_numpy(w.astype(np.float32)), float(s)

        def forward(self, x):
            a = x.float()
            sc = a.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5).reciprocal() * 127
            xq = (a * sc).round().clamp(-128, 127)
            return (xq @ self.w.T) / (self.s * sc)

    for l in range(F.NL):
        for m in F.ROWS:
            setattr(model.model.layers[l].get_submodule(F.PART[m]), m, Exact(W.pop((l, m)), ws[l, m]))
    tok = MD.tokenizer()
    ref = np.load(os.path.join(HERE, "falcon", "data", "ref.npz"))
    return model, tok, [int(i) for i in ref["ids"]], int(ref["genX"][0])


def build_bitnet():
    import torch
    sys.path.insert(0, os.path.join(HERE, "engine"))
    sys.path.insert(0, os.path.join(HERE, "demo"))
    import bitnet_np as BN
    import eng_model as EM
    from transformers import BitNetConfig, BitNetForCausalLM
    from tokenizers import Tokenizer
    st = EM.LocalST()
    W, ws = EM.load_ternary(st, check_hf=False)
    P = EM.params(st, ws)
    cfg = json.load(open(os.path.join(HERE, "demo", "cache", "config.json")))
    conf = BitNetConfig(**{k: v for k, v in cfg.items() if k not in ("quantization_config", "auto_map", "architectures")})
    conf._attn_implementation = "eager"
    model = BitNetForCausalLM(conf).float().eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(torch.from_numpy(st.bf16("model.embed_tokens.weight")))
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
        model.model.norm.weight.copy_(torch.from_numpy(P["final_norm"]))
        for l in range(BN.NL):
            for nm in BN.NORMS:
                model.model.layers[l].get_submodule(nm).weight.copy_(torch.from_numpy(P[f"norm.{l}.{nm}"]))

    class Exact(torch.nn.Module):
        """HF AutoBitLinear (BitNet 2B4T): xq = round(x * (127 / max|x|)), y = (W @ xq) / scale * weight_scale."""
        def __init__(self, w, s):
            super().__init__()
            self.w, self.s = torch.from_numpy(w.astype(np.float32)), float(s)

        def forward(self, x):
            a = x.float()
            sc = a.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5).reciprocal() * 127
            xq = (a * sc).round().clamp(-128, 127)
            return (xq @ self.w.T) / sc * self.s

    for l in range(BN.NL):
        for m in BN.ROWS:
            setattr(model.model.layers[l].get_submodule(BN.PART[m]), m, Exact(W.pop((l, m)), ws[l, m]))
    tok = Tokenizer.from_file(os.path.join(HERE, "demo", "cache", "tokenizer.json"))
    ref = np.load(os.path.join(HERE, "engine", "data", "model", "ref.npz"))
    return model, tok, [int(i) for i in ref["ids"]], int(ref["genX"][0])


def build_bitcpm(name):
    """'bitcpm3b-int16' -> bitcpm/model.py build('3b', 'int16'); its own check: plain HF vs exact model, same token."""
    sys.path.insert(0, os.path.join(HERE, "bitcpm"))
    import model as BM
    which, act = name[len("bitcpm"):].split("-")
    b = BM.build_minicpm if BM.config(which).get("model_type") == "minicpm" else BM.build
    return b(which, act)


def requests(tok, q):
    ctx = f"Question: {q['question']}\nAnswer:"
    ce = tok.encode(ctx, add_special_tokens=False).ids
    out = []
    for t in q["choices"]["text"]:
        whole = tok.encode(ctx + " " + t, add_special_tokens=False).ids
        assert whole[:len(ce)] == ce, "context tokens change when a choice is appended"
        out.append((whole, len(ce)))
    return out


def mc_request(tok, q):
    L = "ABCDEFGH"[:len(q["choices"]["text"])]
    ctx = f"Question: {q['question']}\n" + "".join(f"{a}. {t}\n" for a, t in zip(L, q["choices"]["text"])) + "Answer:"
    ce = tok.encode(ctx, add_special_tokens=False).ids
    letters = []
    for a in L:
        whole = tok.encode(ctx + " " + a, add_special_tokens=False).ids
        assert whole[:len(ce)] == ce and len(whole) == len(ce) + 1, f"letter {a!r} is not one token after the context"
        letters.append(whole[-1])
    return ce, letters


def score_mc(model, reqs):
    """Log-probabilities of each request's letter tokens as the next token after its context (right-padded batch)."""
    import torch
    L = max(len(c) for c, _ in reqs)
    ids = torch.zeros(len(reqs), L, dtype=torch.long)
    mask = torch.zeros(len(reqs), L, dtype=torch.long)
    for i, (c, _) in enumerate(reqs):
        ids[i, :len(c)] = torch.tensor(c)
        mask[i, :len(c)] = 1
    with torch.no_grad():
        h = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
        out = []
        for i, (c, let) in enumerate(reqs):
            lg = model.lm_head(h[i, len(c) - 1]).double().log_softmax(-1)
            out.append([float(lg[t]) for t in let])
    return out


def main_mc(which, n, Q, raw, model, tok, t0):
    rows, acc, t1, B = [], 0, time.time(), 8
    for b in range(0, len(Q), B):
        qs = Q[b:b + B]
        reqs = [mc_request(tok, q) for q in qs]
        for q, lq in zip(qs, score_mc(model, reqs)):
            gold = q["choices"]["label"].index(q["answerKey"])
            a = int(np.argmax(lq))
            acc += a == gold
            rows.append(dict(id=q["id"], gold=gold, ll=lq, pick=a))
        if (b // B) % 25 == 0 or b + B >= len(Q):
            m = len(rows)
            el = time.time() - t1
            print(f"  {m}/{len(Q)}: mc acc {acc / m:.4f} ({el:.0f} s, ~{el / m * (len(Q) - m) / 60:.0f} min left)",
                  flush=True)
    m = len(rows)
    se = (acc / m * (1 - acc / m) / m) ** 0.5
    res = dict(model=which, task="arc_challenge test, zero-shot, multiple choice (letters)", n=m, acc=acc / m, acc_se=se,
               data_sha256=hashlib.sha256(raw).hexdigest(), seconds=round(time.time() - t0),
               date=time.strftime("%Y-%m-%d %H:%M"), rows=rows)
    json.dump(res, open(os.path.join(OUT, f"{which}_mc{'' if n is None else f'_n{n}'}.json"), "w"))
    print(f"QUALITY {which} MC: ARC-Challenge {m} questions: acc {acc / m:.4f} (+-{se:.4f}) ({time.time() - t0:.0f} s)")


def score(model, seqs):
    """Sum of log-probabilities of each sequence's continuation tokens (right-padded batch)."""
    import torch
    L = max(len(w) for w, _ in seqs)
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    mask = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, (w, _) in enumerate(seqs):
        ids[i, :len(w)] = torch.tensor(w)
        mask[i, :len(w)] = 1
    with torch.no_grad():
        h = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
        res = []
        for i, (w, c) in enumerate(seqs):
            lg = model.lm_head(h[i, c - 1:len(w) - 1]).double().log_softmax(-1)
            res.append(float(lg[torch.arange(len(w) - c), torch.tensor(w[c:])].sum()))
    return res


def main():
    import torch
    which = sys.argv[1]
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else None
    t0 = time.time()
    raw = open(DATA, "rb").read()
    Q = json.loads(raw)[:n]
    print(f"ARC-Challenge test: {len(Q)} questions (file SHA-256 {hashlib.sha256(raw).hexdigest()[:16]}...), "
          f"torch {torch.__version__}, {torch.get_num_threads()} threads", flush=True)
    if which.startswith("bitcpm"):
        model, tok, info = build_bitcpm(which)
        got, first = info["token"], info["ref_token"]
        print(f"  {which} built ({time.time() - t0:.0f} s); greedy token: exact model {got}, plain HF {first}: "
              f"{'same' if got == first else 'DIFFERENT'}", flush=True)
    else:
        model, tok, ids, first = (build_falcon if which == "falcon" else build_bitnet)()
        with torch.no_grad():
            got = int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax())
        print(f"  {which} built ({time.time() - t0:.0f} s); greedy token after the reference prompt {got}, reference "
              f"run {first}: {'same' if got == first else 'DIFFERENT'}", flush=True)
    if got != first:
        sys.exit("model check failed")
    os.makedirs(OUT, exist_ok=True)
    if "--mc" in sys.argv:
        return main_mc(which, n, Q, raw, model, tok, t0)
    rows, t1 = [], time.time()
    acc = accn = 0
    B = 4                                                   # questions per forward pass
    for b in range(0, len(Q), B):
        qs = Q[b:b + B]
        reqs = [requests(tok, q) for q in qs]
        ll = score(model, [r for rr in reqs for r in rr])
        k = 0
        for q, rr in zip(qs, reqs):
            lq = ll[k:k + len(rr)]
            k += len(rr)
            gold = q["choices"]["label"].index(q["answerKey"])
            lens = [len(t) for t in q["choices"]["text"]]
            a, an = int(np.argmax(lq)), int(np.argmax(np.array(lq) / np.array(lens)))
            acc += a == gold
            accn += an == gold
            rows.append(dict(id=q["id"], gold=gold, ll=lq, pick=a, pick_norm=an))
        if (b // B) % 25 == 0 or b + B >= len(Q):
            m = len(rows)
            el = time.time() - t1
            print(f"  {m}/{len(Q)}: acc {acc / m:.4f}, acc_norm {accn / m:.4f} ({el:.0f} s, ~{el / m * (len(Q) - m) / 60:.0f} "
                  f"min left)", flush=True)
    m = len(rows)
    se = lambda p: (p * (1 - p) / m) ** 0.5
    res = dict(model=which, task="arc_challenge test, zero-shot, lm-eval-harness format", n=m, acc=acc / m,
               acc_norm=accn / m, acc_se=se(acc / m), acc_norm_se=se(accn / m), data_sha256=hashlib.sha256(raw).hexdigest(),
               seconds=round(time.time() - t0), date=time.strftime("%Y-%m-%d %H:%M"), rows=rows)
    json.dump(res, open(os.path.join(OUT, f"{which}{'' if n is None else f'_n{n}'}.json"), "w"))
    print(f"QUALITY {which}: ARC-Challenge {m} questions: acc {acc / m:.4f} (+-{se(acc / m):.4f}), acc_norm "
          f"{accn / m:.4f} (+-{se(accn / m):.4f}) ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

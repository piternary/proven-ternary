#!/usr/bin/env python3
"""Small ternary mixture-of-experts language models vs dense ones, at equal active compute.

Question (user's idea, 17 Nov 2026): can "many small experts stored, few running" plus ternary
weights put a capable model on a small device? Four variants, same attention, same active FFN
compute per token:
  dense_fp      dense FFN, full-precision weights                       (baseline)
  dense_tern    dense FFN, BitNet b1.58 BitLinear (ternary weights, 8-bit activations)
  moe_fp        E experts, top-k routing; each expert is d_ff/k wide (expert_ff), so k active
                experts cost the same as the dense FFN; full precision
  moe_tern      the same MoE with BitLinear everywhere except the (tiny) router
Reported per variant: validation loss, active multiply-adds per token, stored parameters and
stored bits (fp: 16 bits/weight; ternary: 1.58 bits/weight + one scale per matrix).

    python3 moe.py smoke                       CPU check: tiny models, a few hundred steps
    python3 moe.py run --tokens 200e6 ...      the real experiment (GPU: Kaggle/Colab)
BitLinear follows the BitNet b1.58 recipe: weight scale = mean|W|, w_q = clip(round(W/scale),
-1, 1) * scale; activations per token scale = 127/max|x|, round, clamp [-128, 127]; straight-
through estimator for both (latent weights stay full precision during training).
"""
import argparse, json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------ ternary linear layer

class BitLinear(nn.Linear):
    """nn.Linear whose forward uses ternary weights and 8-bit activations (BitNet b1.58)."""

    def __init__(self, i, o, bias=False):
        super().__init__(i, o, bias=bias)

    @staticmethod
    def quant_weight(w):
        scale = w.abs().mean().clamp(min=1e-5)
        return (w / scale).round().clamp(-1, 1), scale             # integers in {-1,0,1}, scale

    @staticmethod
    def quant_act(x):
        scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        return (x * scale).round().clamp(-128, 127), scale          # integers, per-token scale

    def forward(self, x):
        wq, ws = self.quant_weight(self.weight)
        xq, xs = self.quant_act(x)
        w = self.weight + (wq * ws - self.weight).detach()           # straight-through estimator
        a = x + (xq / xs - x).detach()
        return F.linear(a, w, self.bias)


def make_linear(ternary):
    return BitLinear if ternary else nn.Linear


# ------------------------------------------------------------------ model

class Attention(nn.Module):
    def __init__(self, d, heads, ternary):
        super().__init__()
        L = make_linear(ternary)
        self.h = heads
        self.qkv, self.o = L(d, 3 * d, bias=False), L(d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class FFN(nn.Module):
    """ReLU^2 feed-forward (as in BitNet b1.58 2B4T)."""

    def __init__(self, d, ff, ternary):
        super().__init__()
        L = make_linear(ternary)
        self.up, self.down = L(d, ff, bias=False), L(ff, d, bias=False)

    def forward(self, x):
        return self.down(F.relu(self.up(x)).square())


class MoE(nn.Module):
    """Top-k routed experts. Router is a small full-precision linear layer (as in practice)."""

    def __init__(self, d, ff, experts, k, ternary):
        super().__init__()
        self.E, self.k = experts, k
        self.router = nn.Linear(d, experts, bias=False)
        self.experts = nn.ModuleList(FFN(d, ff, ternary) for _ in range(experts))
        self.aux = torch.zeros(())
        self.last_load = None

    def forward(self, x):
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        probs = self.router(xf).float().softmax(-1)                       # [N, E]
        topv, topi = probs.topk(self.k, dim=-1)                           # [N, k]
        topv = (topv / topv.sum(-1, keepdim=True)).to(x.dtype)
        out = torch.zeros_like(xf)
        for e in range(self.E):
            tok, slot = (topi == e).nonzero(as_tuple=True)
            if tok.numel():
                out.index_add_(0, tok, self.experts[e](xf[tok]) * topv[tok, slot, None])
        # Switch-style load-balancing loss: E * sum_e (fraction routed to e) * (mean prob of e)
        frac = F.one_hot(topi, self.E).float().sum((0, 1)) / (topi.numel())
        self.aux = self.E * (frac * probs.mean(0)).sum()
        self.last_load = frac.detach()
        return out.view(B, T, D)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, t = cfg["d"], cfg["ternary"]
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.att = Attention(d, cfg["heads"], t)
        self.ffn = (MoE(d, expert_ff(cfg), cfg["experts"], cfg["k"], t) if cfg["experts"] > 1
                    else FFN(d, cfg["ff"], t))

    def forward(self, x):
        x = x + self.att(self.n1(x))
        return x + self.ffn(self.n2(x))


def expert_ff(cfg):
    """Expert width so that k active experts cost the same as the dense FFN (equal active compute)."""
    return cfg["ff"] // cfg["k"]


class LM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg["vocab"], cfg["d"])
        self.pos = nn.Embedding(cfg["seq"], cfg["d"])
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg["layers"]))
        self.norm = nn.RMSNorm(cfg["d"])
        self.head = nn.Linear(cfg["d"], cfg["vocab"], bias=False)
        self.head.weight = self.emb.weight                                # tied, full precision
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), targets.view(-1))
        aux = sum(b.ffn.aux for b in self.blocks if isinstance(b.ffn, MoE))
        return logits, loss, aux


# ------------------------------------------------------------------ accounting

def accounting(model):
    """Stored parameters/bits and active multiply-adds per token (matrix weights only)."""
    cfg = model.cfg
    stored_bits = active_macs = stored = 0
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and name != "head":
            n = m.weight.numel()
            stored += n
            stored_bits += n * (math.log2(3) if isinstance(m, BitLinear) else 16) + (16 if isinstance(m, BitLinear) else 0)
            if ".experts." in name:
                active_macs += n * cfg["k"] / cfg["experts"]                 # k of E experts run
            else:
                active_macs += n
    emb = model.emb.weight.numel() + model.pos.weight.numel()
    return dict(matrix_params=stored, matrix_bits=stored_bits, matrix_MB=stored_bits / 8e6,
                embedding_params=emb, embedding_MB=emb * 16 / 8e6, active_macs_per_token=int(active_macs))


VARIANTS = {
    "dense_fp":   dict(ternary=False, experts=1, k=1),
    "dense_tern": dict(ternary=True, experts=1, k=1),
    "moe_fp":     dict(ternary=False, experts=8, k=2),
    "moe_tern":   dict(ternary=True, experts=8, k=2),
}


def config(variant, **over):
    c = dict(vocab=4096, d=256, heads=8, layers=6, ff=1024, seq=256)
    c.update(VARIANTS[variant])
    c.update(over)
    return c


# ------------------------------------------------------------------ data

TS = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"


def fetch(name, dest_dir="data", chunk=1 << 20):
    """Download a TinyStories file in 1 MB range requests (HF's CDN cut long single downloads)."""
    import urllib.request
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, name)
    if os.path.exists(dest):
        return dest
    def get(a, b):
        for k in range(6):
            try:
                r = urllib.request.Request(TS + name, headers={"User-Agent": "python-urllib", "Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(r, timeout=120) as f:
                    d = f.read()
                if len(d) == b - a + 1:
                    return d
            except OSError:
                pass
            time.sleep(2 * (k + 1))
        raise IOError(f"download of {name} failed at byte {a}")
    r = urllib.request.Request(TS + name, headers={"User-Agent": "python-urllib", "Range": "bytes=0-0"})
    with urllib.request.urlopen(r, timeout=60) as f:
        size = int(f.headers["Content-Range"].split("/")[1])
    from concurrent.futures import ThreadPoolExecutor
    starts = list(range(0, size, chunk))
    with open(dest + ".part", "wb") as out, ThreadPoolExecutor(8) as pool:
        for j in range(0, len(starts), 64):                    # 64 chunks in flight, written in order
            batch = starts[j:j + 64]
            for d in pool.map(lambda a: get(a, min(a + chunk, size) - 1), batch):
                out.write(d)
            print(f"  {name}: {min(batch[-1] + chunk, size) / 1e6:.0f} / {size / 1e6:.0f} MB", flush=True)
    if os.path.getsize(dest + ".part") != size:
        raise IOError(f"{name}: wrong size after download")
    os.replace(dest + ".part", dest)
    return dest


def load_tokens(path_txt, tok_path, vocab, max_chars=None):
    """Train (or load) a byte-level BPE on the text and return int16 token ids."""
    import numpy as np
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    text = open(path_txt, encoding="utf-8").read()
    if max_chars:
        text = text[:int(max_chars)]
    if os.path.exists(tok_path):
        tok = Tokenizer.from_file(tok_path)
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator([text[:20_000_000]], trainers.BpeTrainer(
            vocab_size=vocab, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        tok.save(tok_path)
    stories = text.split("<|endoftext|>")
    del text
    eot = tok.token_to_id("<|endoftext|>")
    parts = []
    for i in range(0, len(stories), 20000):
        encs = tok.encode_batch(stories[i:i + 20000])
        parts.append(np.concatenate([np.array(e.ids + [eot], dtype=np.int16) for e in encs]))
    return np.concatenate(parts), tok


def batches(data, B, T, gen, device):
    import numpy as np
    while True:
        ix = gen.integers(0, len(data) - T - 1, B)
        x = torch.from_numpy(np.stack([data[i:i + T] for i in ix]).astype("int64"))
        y = torch.from_numpy(np.stack([data[i + 1:i + T + 1] for i in ix]).astype("int64"))
        yield x.to(device), y.to(device)


# ------------------------------------------------------------------ training

def train(variant, train_ids, val_ids, tokens, B=32, lr=1.5e-3, aux_w=0.01, device="cpu", seed=0,
          log=print, eval_every=None, cfg_over=None):
    import numpy as np
    torch.manual_seed(seed)
    cfg = config(variant, **(cfg_over or {}))
    model = LM(cfg).to(device)
    T = cfg["seq"]
    steps = max(1, int(tokens // (B * T)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    gen = np.random.default_rng(seed)
    it = batches(train_ids, B, T, gen, device)
    amp = device == "cuda"
    adt = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and adt == torch.float16)
    eval_every = eval_every or max(1, steps // 10)
    hist, t0 = [], time.time()
    for s in range(1, steps + 1):
        x, y = next(it)
        with torch.autocast(device_type="cuda", dtype=adt, enabled=amp):
            _, loss, aux = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss + aux_w * aux).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if s == 50:
            log(f"  {variant:10s} speed: {50 * B * T / (time.time() - t0):,.0f} tokens/s -> "
                f"~{steps * B * T / (50 * B * T / (time.time() - t0)) / 60:.0f} min for {steps * B * T / 1e6:.0f}M tokens")
        if s % eval_every == 0 or s == steps:
            vl = evaluate(model, val_ids, B, device)
            hist.append(dict(step=s, tokens=s * B * T, train_loss=loss.item(), val_loss=vl))
            log(f"  {variant:10s} step {s:6d}/{steps}  train {loss.item():.3f}  val {vl:.3f}  ({time.time() - t0:.0f} s)")
    loads = [b.ffn.last_load.tolist() for b in model.blocks if isinstance(b.ffn, MoE)]
    return model, dict(variant=variant, cfg=cfg, steps=steps, tokens=steps * B * T, history=hist,
                       final_val_loss=hist[-1]["val_loss"], seconds=time.time() - t0,
                       expert_load_last_batch=loads, **accounting(model))


@torch.no_grad()
def evaluate(model, val_ids, B, device, n_batches=20):
    import numpy as np
    model.eval()
    gen = np.random.default_rng(1234)                                    # same batches for every model
    it = batches(val_ids, B, model.cfg["seq"], gen, device)
    tot = 0.0
    for _ in range(n_batches):
        x, y = next(it)
        adt = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type="cuda", dtype=adt, enabled=device == "cuda"):
            tot += model(x, y)[1].item()
    model.train()
    return tot / n_batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "run", "fetch"])
    ap.add_argument("--train", default="data/TinyStoriesV2-GPT4-valid.txt")
    ap.add_argument("--val", default=None, help="validation text (default: last 5%% of --train)")
    ap.add_argument("--tokens", type=float, default=None)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-chars", type=float, default=None, help="read at most this many characters of --train")
    ap.add_argument("--seed", type=int, default=0, help="training seed (model init + batch order)")
    a = ap.parse_args()
    import numpy as np
    if a.mode == "fetch":
        for n in ("TinyStoriesV2-GPT4-valid.txt", "TinyStoriesV2-GPT4-train.txt"):
            print(fetch(n))
        return
    if not os.path.exists(a.train):
        fetch(os.path.basename(a.train), os.path.dirname(a.train) or ".")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    smoke = a.mode == "smoke"
    ids, tok = load_tokens(a.train, os.path.join(a.out, "tokenizer.json"), 4096,
                           max_chars=3e6 if smoke else a.max_chars)
    if a.val:
        val_ids, _ = load_tokens(a.val, os.path.join(a.out, "tokenizer.json"), 4096)
        train_ids = ids
    else:
        cut = int(len(ids) * 0.95)
        train_ids, val_ids = ids[:cut], ids[cut:]
    print(f"device {device}; {len(train_ids):,} train tokens, {len(val_ids):,} val tokens")
    over = dict(d=64, heads=4, layers=2, ff=256, seq=64) if smoke else None
    tokens = a.tokens or (300 * 16 * 64 if smoke else 200e6)
    results = []
    for v in a.variants.split(","):
        _, r = train(v, train_ids, val_ids, tokens, B=16 if smoke else a.batch, device=device,
                     cfg_over=over, eval_every=100 if smoke else None, seed=a.seed)
        r["seed"] = a.seed
        results.append(r)
        json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(f"\n{'variant':10s} {'val loss':>9s} {'active MACs/token':>18s} {'matrix MB':>10s} {'stored params':>14s}")
    for r in results:
        print(f"{r['variant']:10s} {r['final_val_loss']:9.3f} {r['active_macs_per_token']:18,d} "
              f"{r['matrix_MB']:10.2f} {r['matrix_params']:14,d}")


if __name__ == "__main__":
    main()

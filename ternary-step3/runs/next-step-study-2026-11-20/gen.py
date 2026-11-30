# Greedy continuations of varied prompts with bitnet_np (PC, float32 products = exact integers), to measure how often
# cheap drafts (prompt lookup) would have guessed the next token. Experiment only.
import sys, os, time, json, numpy as np
sys.path.insert(0, os.path.expanduser("~/.local/lib/ternary-demo"))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # ternary-step3
sys.path.insert(0, ROOT + "/engine"); sys.path.insert(0, ROOT + "/demo")
import bitnet_np as BN, eng_model as EM, lm_head as L
from tokenizers import Tokenizer
import bitnet_demo as B
NG = int(sys.argv[1]) if len(sys.argv) > 1 else 160
tok = Tokenizer.from_str(B.cached("tokenizer.json", lambda: B.http_whole("tokenizer.json")).decode())
st = EM.LocalST()
W, ws = EM.load_ternary(st, check_hf=False)
Wf = {}
for l in range(BN.NL):
    for job, mats in BN.JOBS:
        Wf[l, job] = np.concatenate([W[l, m] for m in mats]).astype(np.float32)
del W
P = dict(np.load(os.path.join(EM.OUTD, "params.npz")))
P["cos"], P["sin"] = BN.rope_tables(512)
E = L.load_embed()
prompts = [
 "Ternary hardware can run AI with almost no multiplications.",
 "Once upon a time, in a small village by the sea, there lived an old fisherman who",
 "The French Revolution began in 1789 and",
 "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
 "Here is a recipe for a simple tomato soup. Ingredients:",
 "Question: Why is the sky blue?\nAnswer:",
 "The mitochondria is the powerhouse of the cell. In this article we explain how cells make energy, step by step.",
 "Dear hiring manager,\n\nI am writing to apply for the position of",
]
out = []
for p in prompts:
    t0 = time.time()
    ids = [128000] + tok.encode(p, add_special_tokens=False).ids
    m = BN.BitNet(P, lambda l, job, xq: np.rint(Wf[l, job] @ xq.astype(np.float32)).astype(np.int64))
    seq = list(ids); gen = []
    for i in range(len(ids) + NG - 1):
        h = m.step(E[seq[i]])
        if i >= len(ids) - 1:
            nxt = int(np.argmax(E @ h)); gen.append(nxt); seq.append(nxt)
            if nxt in EM.STOP: break
    out.append(dict(prompt=p, ids=ids, gen=gen, text=tok.decode(gen)))
    print(f"{len(gen)} tokens {time.time()-t0:.0f} s: {p[:40]!r} -> {tok.decode(gen)[:120]!r}", flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "gens.json"), "w"), indent=1)

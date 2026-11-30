# Simulate speculative decoding with 2-token passes on recorded greedy runs; cost model from milestone 8 board numbers.
import json, sys, os
G = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gens.json")))
SINGLE = 76.4          # ms: layers 44.2 + output layer 32.2 (board, 20 Nov)
PAIR_LAYERS = 51.0     # ms: one engine pass for 2 positions (prompt pairs: 25.5 per token)
HEAD = 32.2            # ms: output layer for one position (head engines 26 + certificate etc.)

def draft(seq, nmin, nmax=4):
    """Prompt lookup: longest suffix (nmax..nmin tokens) seen earlier; propose the token after its latest occurrence."""
    for n in range(nmax, nmin - 1, -1):
        if len(seq) <= n: continue
        suf = seq[-n:]
        for i in range(len(seq) - n - 1, -1, -1):
            if seq[i:i + n] == suf:
                return seq[i + n]
    return None

def run(nmin, head2):
    T = N = drafts = acc = 0
    for g in G:
        seq, gen = list(g["ids"]), g["gen"]
        i = 0                                   # gen[i] is the next token to produce
        while i < len(gen):
            d = draft(seq, nmin) if i + 1 < len(gen) else None
            if d is None:
                T += SINGLE; seq.append(gen[i]); i += 1; N += 1; continue
            drafts += 1
            # pass feeds [last known token, d]: position 1 gives gen[i]; if d == gen[i], position 2 gives gen[i+1]
            T += PAIR_LAYERS + HEAD
            if d == gen[i]:
                acc += 1; T += head2; seq += [gen[i], gen[i + 1]]; i += 2; N += 2
            else:
                seq.append(gen[i]); i += 1; N += 1
    return T / N, drafts, acc, N

tot = sum(len(g["gen"]) for g in G)
print(f"{len(G)} texts, {tot} generated tokens; no speculation: {SINGLE:.1f} ms/token = {1000/SINGLE:.2f} tok/s")
for head2, name in ((HEAD, "head engines as now (2nd output layer run only if accepted)"), (6.0, "head engine reading 2 tokens per pass")):
    print(name)
    for nmin in (1, 2, 3):
        ms, d, a, n = run(nmin, head2)
        print(f"  prompt lookup, suffix >= {nmin}: drafts {d}, accepted {a} ({a/max(d,1):.0%}); {ms:.1f} ms/token = {1000/ms:.2f} tok/s ({SINGLE/ms-1:+.0%})")

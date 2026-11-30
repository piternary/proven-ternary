#!/usr/bin/env python3
"""Repack the whole model's ternary weights for the 5-trits-per-byte engine (milestone 8, 19 Nov 2026).

    python3 engine/pack5.py          (run from ternary-step3/; ~2 min, ~3 GB RAM)

Reads engine/data/model/eng_w.bin (2 bits per weight, milestone 5; its SHA-256 must match meta.json), unpacks every
run's four engine slices back into the ternary matrix, re-splits its rows over the 4 engines in whole groups of 5
(the last group of a slice padded with zero rows), packs each slice with eng_data.pack5_weights' layout and writes
engine/data/model/eng_w5.bin (4 KB-aligned slices) + meta.json["jobs5"], "eng_w5_sha256", "eng_w5_bytes".
Every slice is unpacked again (eng_data.unpack5_weights) and must equal the matrix it came from: all 120 runs."""
import hashlib, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "engine"))
import eng_data as D

DATA = os.path.join(HERE, "engine", "data", "model")
N_ENG, PAGE = 4, 4096


def unpack2(blob, R, K):
    """Inverse of eng_data.pack_weights (2-bit codes, beat b = c*G + g, 4 x 16 tile)."""
    G, C = R // D.M, K // D.L
    by = np.frombuffer(blob, dtype=np.uint8)[:C * G * 16]
    cod = np.stack([(by >> (2 * i)) & 3 for i in range(4)], axis=-1).reshape(C, G, D.M, D.L)
    if (cod == 3).any():
        raise ValueError("invalid 2-bit code")
    w = np.where(cod == 1, 1, np.where(cod == 2, -1, 0)).astype(np.int8)
    return w.transpose(1, 2, 0, 3).reshape(R, K)


def pack5_fast(W):
    """pack5_weights with small integer types (same bytes; checked against eng_data on one run)."""
    R, K = W.shape
    G, C = R // D.M5, K // D.L
    dig = np.where(W == 1, 1, np.where(W == -1, 2, 0)).astype(np.uint8)
    dig = dig.reshape(G, D.M5, C, D.L).transpose(2, 0, 3, 1)                  # (c, g, k, m)
    by = dig[..., 0] + 3 * dig[..., 1] + 9 * dig[..., 2] + 27 * dig[..., 3] + 81 * dig[..., 4]
    return by.astype(np.uint8).tobytes(), C, G


def rows5(R, n):
    """Rows per engine: the ceil(R / 5) groups split as equally as possible; the last engine gets the remainder rows."""
    g = -(-R // D.M5)
    base, rem = divmod(g, n)
    groups = [base + (1 if k < rem else 0) for k in range(n)]
    rows = [gg * D.M5 for gg in groups]
    rows[-1] -= sum(rows) - R
    return rows, groups


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def main():
    t0 = time.time()
    mpath = os.path.join(DATA, "meta.json")
    meta = json.load(open(mpath))
    wpath = os.path.join(DATA, "eng_w.bin")
    if sha256_file(wpath) != meta["eng_w_sha256"]:
        sys.exit("eng_w.bin does not match meta.json")
    jobs5, off, hsh = [], 0, hashlib.sha256()
    out = os.path.join(DATA, "eng_w5.bin")
    nw = 0
    with open(wpath, "rb") as fin, open(out + ".part", "wb") as fout:
        for j in meta["jobs"]:
            fin.seek(j["offset"])
            blob = fin.read(j["region"] * N_ENG)
            K = j["K"]
            W = np.concatenate([unpack2(blob[e * j["region"]:(e + 1) * j["region"]], j["rows"][e], K) for e in range(N_ENG)])
            assert W.shape == (j["R"], K)
            nw += W.size
            rows, groups = rows5(j["R"], N_ENG)
            edges = np.cumsum([0] + rows)
            packs = []
            for e in range(N_ENG):
                S = np.zeros((groups[e] * D.M5, K), np.int8)
                S[:rows[e]] = W[edges[e]:edges[e + 1]]
                p = pack5_fast(S)
                if j["l"] == 0 and j["job"] == "gate_up" and p[0] != D.pack5_weights(S)[0]:
                    sys.exit("pack5_fast != eng_data.pack5_weights")
                back = D.unpack5_weights(p[0], S.shape[0], K)
                if not np.array_equal(back[:rows[e]], W[edges[e]:edges[e + 1]]) or back[rows[e]:].any():
                    sys.exit(f"layer {j['l']} {j['job']} engine {e}: 5-trit slice does not unpack to the matrix")
                packs.append(p)
            region = (max(len(p[0]) for p in packs) + PAGE - 1) // PAGE * PAGE
            blob5 = b"".join(p[0] + b"\0" * (region - len(p[0])) for p in packs)
            fout.write(blob5)
            hsh.update(blob5)
            jobs5.append(dict(l=j["l"], job=j["job"], R=j["R"], K=K, rows=rows, C=packs[0][1], G=groups,
                              region=region, offset=off, nbytes=sum(len(p[0]) for p in packs)))
            off += len(blob5)
    os.replace(out + ".part", out)
    meta["jobs5"], meta["eng_w5_sha256"], meta["eng_w5_bytes"] = jobs5, hsh.hexdigest(), off
    json.dump(meta, open(mpath + ".part", "w"), indent=1)
    os.replace(mpath + ".part", mpath)
    print(f"  eng_w5.bin {off / 1e6:.1f} MB (was {meta['eng_w_bytes'] / 1e6:.1f} MB at 2 bits): {nw:,} weights, all 120 runs "
          f"x 4 engine slices unpack to the original matrices ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

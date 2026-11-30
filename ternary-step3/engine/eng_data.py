"""Data layout of the ternary engine (shared by the PC simulation and the board script; numpy only).

Trits: 2 bits each, 00 = 0, 01 = +1, 10 = -1, least significant trit in the low bits.
Weights: beat b = c*G + g (128 bits, 16 bytes little-endian) holds W[g*M + m][c*L + k] at bit 2*(m*L + k).
x memory: chunk c = lanes c*L .. c*L+L-1, lane k at bits [2*Wt*k +: 2*Wt], as 32-bit words.
acc memory: row group g = rows g*M .. g*M+M-1, row m at bits [2*A*m +: 2*A], as 32-bit words."""
import numpy as np

M, L, WT, A = 4, 16, 6, 14            # rows x lanes per beat, activation trits, accumulator trits
XW = (2 * WT * L + 31) // 32          # 32-bit words per x chunk   (6)
AW = (2 * A * M + 31) // 32           # 32-bit words per acc group (4)
XMAX, AMAX = (3 ** WT - 1) // 2, (3 ** A - 1) // 2


def trits(v, n):
    """Balanced-ternary digits of integer array v (any shape): shape (..., n), values -1/0/1."""
    v = np.asarray(v, dtype=np.int64).copy()
    out = np.zeros(v.shape + (n,), dtype=np.int64)
    for i in range(n):
        t = ((v + 1) % 3) - 1
        out[..., i] = t
        v = (v - t) // 3
    if np.any(v != 0):
        raise ValueError(f"value does not fit in {n} trits")
    return out


def code(t):
    """trit -1/0/1 -> 2-bit code 2/0/1"""
    return np.where(t == 1, 1, np.where(t == -1, 2, 0)).astype(np.uint64)


def bits_to_words(codes, nwords):
    """codes: (..., n) 2-bit codes, trit i at bits 2i -> (..., nwords) uint32 words."""
    n = codes.shape[-1]
    words = np.zeros(codes.shape[:-1] + (nwords,), dtype=np.uint64)
    for i in range(n):
        b = 2 * i
        words[..., b // 32] |= codes[..., i] << np.uint64(b % 32)   # 2-bit codes never straddle words
    return words.astype(np.uint32)


def pack_weights(Wm):
    """Ternary matrix (R x K, R % M == 0, K % L == 0) -> bytes in beat order."""
    Wm = np.asarray(Wm, dtype=np.int64)
    R, K = Wm.shape
    G, C = R // M, K // L
    assert R == G * M and K == C * L, "matrix size must be a multiple of the tile"
    cod = code(Wm).reshape(G, M, C, L).transpose(2, 0, 1, 3).reshape(C * G, M * L)   # beat, 2-bit slot
    cod = cod.reshape(C * G, M * L // 4, 4).astype(np.uint8)
    by = cod[..., 0] | (cod[..., 1] << 2) | (cod[..., 2] << 4) | (cod[..., 3] << 6)
    return by.reshape(-1).tobytes(), C, G


def x_words(x):
    """Activations (K ints, |x| <= XMAX) -> (C, XW) uint32 words for the x memory."""
    x = np.asarray(x, dtype=np.int64)
    C = len(x) // L
    cod = code(trits(x, WT)).reshape(C, L * WT)
    return bits_to_words(cod, XW)


def acc_rows(words):
    """(G, AW) uint32 words read from the acc memory -> (G*M) row values."""
    words = np.asarray(words, dtype=np.uint64)
    G = words.shape[0]
    big = [sum(int(words[g, j]) << (32 * j) for j in range(AW)) for g in range(G)]
    out = np.zeros(G * M, dtype=np.int64)
    for g, v in enumerate(big):
        for m in range(M):
            e = (v >> (2 * A * m)) & ((1 << (2 * A)) - 1)
            s = 0
            for i in range(A):
                c = (e >> (2 * i)) & 3
                if c == 3:
                    raise ValueError(f"row {g * M + m}: invalid trit code 11 at trit {i}")
                s += (1 if c == 1 else -1 if c == 2 else 0) * 3 ** i
            out[g * M + m] = s
    return out


def reference(Wm, x):
    return np.asarray(Wm, dtype=np.int64) @ np.asarray(x, dtype=np.int64)


# ---------------------------------------------------------------- milestone 8: 5 trits per byte, 2 tokens per pass
# Engine tern_eng5 (engine/eng_shell5.v): tile M5 = 5 rows x L = 16 lanes; one 128-bit beat = 16 bytes, byte k packs
# the 5 weights W[g*5 + m][c*16 + k], m = 0..4, as sum_m code(w) * 3^m (code 0 / 1 / 2 for 0 / +1 / -1: the 2-bit
# code read as a number is the base-3 digit). Beat b = c*G + g, as before. Byte values 243..255 are invalid.
# Results: per row group, the ntok * 5 int32 values (token-major: token 0 rows 0-4, token 1 rows 0-4) padded with
# zeros to whole beats of 4: NB(ntok) = ceil(ntok * 5 / 4) beats per group.
M5, B5 = 5, 2


def pack5_weights(Wm):
    """Ternary matrix (R x K, R % 5 == 0, K % 16 == 0) -> bytes in beat order, C, G."""
    Wm = np.asarray(Wm, dtype=np.int64)
    R, K = Wm.shape
    G, C = R // M5, K // L
    assert R == G * M5 and K == C * L, "matrix size must be a multiple of the 5 x 16 tile"
    cod = code(Wm).astype(np.int64).reshape(G, M5, C, L).transpose(2, 0, 3, 1)       # (c, g, k, m)
    by = (cod * (3 ** np.arange(M5))).sum(axis=-1)                                  # (c, g, k)
    assert by.max() < 243
    return by.astype(np.uint8).reshape(-1).tobytes(), C, G


def unpack5_weights(data, R, K):
    """Inverse of pack5_weights (raises on an invalid byte)."""
    by = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    if (by >= 243).any():
        raise ValueError("invalid weight byte (>= 243)")
    G, C = R // M5, K // L
    by = by.reshape(C, G, L)
    dig = np.stack([(by // 3 ** m) % 3 for m in range(M5)], axis=-1)               # (c, g, k, m)
    w = np.where(dig == 1, 1, np.where(dig == 2, -1, 0))
    return w.transpose(1, 3, 0, 2).reshape(R, K)


def nb5(ntok):
    return (ntok * M5 + 3) // 4


def y5_rows(words, G, ntok):
    """int32 values one engine wrote (G * nb5(ntok) * 4 of them) -> (ntok, G * 5) rows."""
    w = np.asarray(words).reshape(G, nb5(ntok) * 4)[:, :ntok * M5]
    return w.reshape(G, ntok, M5).transpose(1, 0, 2).reshape(ntok, G * M5)

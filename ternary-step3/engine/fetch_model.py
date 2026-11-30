#!/usr/bin/env python3
"""Download the whole BitNet b1.58 2B4T model.safetensors (1.18 GB) once, check its SHA-256, keep it in demo/cache.

    python3 engine/fetch_model.py            (from ternary-step3/)  -> demo/cache/model.safetensors

1 MB range requests in parallel (the CDN cuts long single downloads), resumable (finished pieces are kept in
demo/cache/model.parts/). The SHA-256 is the one Hugging Face publishes for the file (X-Linked-Etag of its LFS
object); the file is only renamed into place if it matches. Written 19 Nov 2026 (engine milestone 5)."""
import hashlib, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "demo"))
import bitnet_demo as B

OUT = os.path.join(B.CACHE, "model.safetensors")
PARTS = os.path.join(B.CACHE, "model.parts")
CHUNK = 1 << 20


def published_sha256():
    """Hugging Face's SHA-256 of the file: the X-Linked-Etag header of the (not followed) redirect."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    op = urllib.request.build_opener(NoRedirect)
    req = urllib.request.Request(B.REPO + "model.safetensors", method="HEAD", headers={"User-Agent": "python-urllib"})
    try:
        r = op.open(req, timeout=60)
        h = r.headers
    except urllib.error.HTTPError as e:              # the 302 lands here
        h = e.headers
    etag = (h.get("X-Linked-Etag") or "").strip('"')
    size = int(h.get("X-Linked-Size") or 0)
    if len(etag) != 64:
        sys.exit(f"no SHA-256 published for model.safetensors (X-Linked-Etag {etag!r})")
    return etag, size


def main():
    sha, size = published_sha256()
    if os.path.exists(OUT):
        print(f"{os.path.relpath(OUT, HERE)} already there (checked when it was made)")
        return
    os.makedirs(PARTS, exist_ok=True)
    n = (size + CHUNK - 1) // CHUNK
    print(f"model.safetensors: {size:,} bytes, {n} pieces, published SHA-256 {sha[:16]}...", flush=True)

    def get(i):
        p = os.path.join(PARTS, f"{i:05d}")
        a, b = i * CHUNK, min((i + 1) * CHUNK, size) - 1
        if os.path.exists(p) and os.path.getsize(p) == b - a + 1:
            return
        data = B.http("model.safetensors", (a, b))
        open(p + ".tmp", "wb").write(data)
        os.replace(p + ".tmp", p)

    done = 0
    with ThreadPoolExecutor(8) as ex:
        for _ in ex.map(get, range(n)):
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{n}", flush=True)
    h = hashlib.sha256()
    with open(OUT + ".part", "wb") as f:
        for i in range(n):
            d = open(os.path.join(PARTS, f"{i:05d}"), "rb").read()
            h.update(d)
            f.write(d)
    if h.hexdigest() != sha or os.path.getsize(OUT + ".part") != size:
        sys.exit(f"SHA-256 MISMATCH: got {h.hexdigest()}, published {sha}; pieces kept, file not used")
    os.replace(OUT + ".part", OUT)
    for i in range(n):
        os.remove(os.path.join(PARTS, f"{i:05d}"))
    os.rmdir(PARTS)
    print(f"saved {os.path.relpath(OUT, HERE)}: SHA-256 matches the published one ({sha})")


if __name__ == "__main__":
    main()

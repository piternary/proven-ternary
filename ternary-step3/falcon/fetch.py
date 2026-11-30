#!/usr/bin/env python3
"""Download Falcon3-7B-Instruct-1.58bit (TII; Falcon LLM licence) at one pinned commit into falcon/cache/.

    python3 falcon/fetch.py          (from ternary-step3/)

Files: config.json, generation_config.json, tokenizer.json, tokenizer_config.json, special_tokens_map.json, README.md,
model.safetensors (3.27 GB). Every file's size must equal the size Hugging Face's API lists for that commit; the
safetensors file's SHA-256 must equal the LFS SHA-256 the API lists (small files are git blobs: size checked, and the
git blob SHA-1 the API lists is checked too). 1 MB range requests, 8 in parallel, resumable (pieces in
cache/model.parts/). Written 20 Nov 2026 (7B milestone 1)."""
import hashlib, json, os, sys, time, urllib.request, http.client as http_client
from concurrent.futures import ThreadPoolExecutor

MODEL = "tiiuae/Falcon3-7B-Instruct-1.58bit"
COMMIT = "84526f331403cd0ae66818d2a2da41aca072ba51"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
URL = f"https://huggingface.co/{MODEL}/resolve/{COMMIT}/"
CHUNK = 1 << 20
UA = {"User-Agent": "python-urllib"}


def api():
    r = urllib.request.urlopen(urllib.request.Request(
        f"https://huggingface.co/api/models/{MODEL}/revision/{COMMIT}?blobs=true", headers=UA), timeout=60)
    d = json.load(r)
    if d.get("sha") != COMMIT:
        sys.exit(f"API returned commit {d.get('sha')}, wanted {COMMIT}")
    return {s["rfilename"]: s for s in d["siblings"]}


_CDN = {}


def cdn_url(name, fresh=False):
    """The resolve endpoint is rate-limited for anonymous clients (many URLErrors with 8 parallel requests), so the
    signed CDN location it redirects to is fetched once (again when it expires) and the ranges go there."""
    if fresh or name not in _CDN:
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):
                return None
        try:
            urllib.request.build_opener(NoRedirect).open(
                urllib.request.Request(URL + name, method="HEAD", headers=UA), timeout=60)
            _CDN[name] = URL + name                          # no redirect: fetch from the hub directly
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307, 308):
                raise
            _CDN[name] = e.headers["Location"]
    return _CDN[name]


def http(name, rng=None, tries=8):
    h = dict(UA)
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for k in range(tries):
        try:
            u = cdn_url(name, fresh=k > 0 and k % 3 == 0) if rng else URL + name
            with urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=120) as f:
                data = f.read()
            if rng and len(data) != rng[1] - rng[0] + 1:
                raise IOError(f"range request returned {len(data)} bytes")
            return data
        except (OSError, http_client.HTTPException) as e:
            if k == tries - 1:
                raise
            print(f"  {name}: {type(e).__name__}; retrying", flush=True)
            time.sleep(2 * (k + 1))


def git_blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def fetch_big(name, size, sha256):
    out = os.path.join(CACHE, name)
    parts = os.path.join(CACHE, name + ".parts")
    os.makedirs(parts, exist_ok=True)
    n = (size + CHUNK - 1) // CHUNK
    print(f"{name}: {size:,} bytes in {n} pieces", flush=True)

    def get(i):
        p = os.path.join(parts, f"{i:05d}")
        a, b = i * CHUNK, min((i + 1) * CHUNK, size) - 1
        if os.path.exists(p) and os.path.getsize(p) == b - a + 1:
            return
        d = http(name, (a, b))
        open(p + ".tmp", "wb").write(d)
        os.replace(p + ".tmp", p)

    done = 0
    with ThreadPoolExecutor(8) as ex:
        for _ in ex.map(get, range(n)):
            done += 1
            if done % 250 == 0:
                print(f"  {done}/{n}", flush=True)
    h = hashlib.sha256()
    with open(out + ".part", "wb") as f:
        for i in range(n):
            d = open(os.path.join(parts, f"{i:05d}"), "rb").read()
            h.update(d)
            f.write(d)
    if h.hexdigest() != sha256 or os.path.getsize(out + ".part") != size:
        sys.exit(f"{name}: SHA-256 MISMATCH (got {h.hexdigest()}, listed {sha256}); pieces kept, file not used")
    os.replace(out + ".part", out)
    for i in range(n):
        os.remove(os.path.join(parts, f"{i:05d}"))
    os.rmdir(parts)
    print(f"  {name}: SHA-256 matches the listed one ({sha256[:16]}...)", flush=True)


def main():
    os.makedirs(CACHE, exist_ok=True)
    S = api()
    for name, s in sorted(S.items()):
        if name == ".gitattributes":
            continue
        out = os.path.join(CACHE, name)
        if os.path.exists(out):
            print(f"{name}: already there (checked when fetched)")
            continue
        lfs = s.get("lfs")
        if lfs:
            fetch_big(name, int(lfs["size"]), lfs["sha256"])
        else:
            d = http(name)
            if len(d) != s["size"] or git_blob_sha1(d) != s["blobId"]:
                sys.exit(f"{name}: size/blob SHA-1 differs from the API's ({len(d)} vs {s['size']})")
            open(out, "wb").write(d)
            print(f"{name}: {len(d):,} bytes, git blob SHA-1 matches", flush=True)
    json.dump(dict(model=MODEL, commit=COMMIT, files={k: (v.get("lfs") or {}).get("sha256") or v.get("blobId")
                                                      for k, v in S.items()}),
              open(os.path.join(CACHE, "SOURCE.json"), "w"), indent=1)
    print("FETCH OK")


if __name__ == "__main__":
    main()

# For each local dealignai file, fetches a 4 KiB slice from the middle of every tensor in the
# original repo's same file (HTTP range) and reports which tensors differ.
import json, os, re, struct, sys, collections, urllib.request
from concurrent.futures import ThreadPoolExecutor
ORIG = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/"
src, names = sys.argv[1], sys.argv[2:]

def signed(url):
    class NoRedir(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k): return None
    try:
        urllib.request.build_opener(NoRedir).open(urllib.request.Request(url, method="HEAD"))
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 307, 308): return urllib.parse.urljoin(url, e.headers["Location"])
        raise
    return url

def rng(url, a, n):
    for attempt in range(5):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{a+n-1}"}), timeout=60)
            return r.read()
        except Exception:
            if attempt == 4: raise

for name in names:
    path = os.path.join(src, name)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None); base = 8 + n
    url = signed(ORIG + name)
    ohdr_len = struct.unpack("<Q", rng(url, 0, 8))[0]
    if ohdr_len != n: print(name, "header size differs", n, ohdr_len)
    def check(item):
        k, v = item; a, b = v["data_offsets"]; size = b - a
        off = base + a + max(0, size // 2 - 2048); m = min(4096, size)
        with open(path, "rb") as f:
            f.seek(off); mine = f.read(m)
        return k, mine != rng(url, off, m)
    diff = collections.Counter()
    with ThreadPoolExecutor(32) as ex:
        for k, d in ex.map(check, hdr.items()):
            if d: diff[re.sub(r"\.\d+\.", ".N.", k) if ".experts." in k else k] += 1
    print(name, "tensors:", len(hdr), "differ:", dict(diff), flush=True)

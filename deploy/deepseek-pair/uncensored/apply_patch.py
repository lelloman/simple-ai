# Applies patch.json/patch.bin (from patch_layers.py write) to GGUF shards in a folder.
# Each region must hold the expected old bytes (or already the new ones); nothing is written otherwise.
import hashlib, json, os, sys
folder, pdir = sys.argv[1], sys.argv[2]
man = json.load(open(os.path.join(pdir, "patch.json")))
blob = open(os.path.join(pdir, "patch.bin"), "rb")
todo = []
for m in man:
    new = blob.read(m["size"])
    assert hashlib.sha256(new).hexdigest() == m["new_sha256"], f"patch.bin corrupt at {m['tensor']}"
    with open(os.path.join(folder, m["file"]), "rb") as f:
        f.seek(m["offset"]); cur = hashlib.sha256(f.read(m["size"])).hexdigest()
    if cur == m["new_sha256"]: continue
    assert cur == m["old_sha256"], f"{m['tensor']}: unexpected bytes in {m['file']}"
    todo.append((m, new))
for m, new in todo:
    with open(os.path.join(folder, m["file"]), "r+b") as f:
        f.seek(m["offset"]); f.write(new)
print(f"applied {len(todo)} of {len(man)} tensors")

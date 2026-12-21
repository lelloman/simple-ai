# Re-quantizes DeepSeek V4.1 Flash FP8 tensors from safetensors into the same
# GGUF types Unsloth used, with ggml's own quantizer (and Unsloth's imatrix when
# IMATRIX names it), and either compares them with Unsloth's or writes them in.
#
#   patch_layers.py check  <safetensors-dir> <layers>   compare with /m/UD-Q2_K_XL/*.gguf
#   patch_layers.py write  <safetensors-dir> <layers>   patch /out/*.gguf in place, and
#                                                       save the new bytes as /out/patch.{json,bin}
#
# <layers> is like 12-34 or 22. Tensors: attn.wo_b -> attn_output_b,
# ffn.shared_experts.w2 -> ffn_down_shexp (the two dealignai edits).
# Expects llama.cpp (with build/bin/libggml-base.so) at /w/llama.cpp; see README.md.
import ctypes, glob, hashlib, json, os, sys
import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, "/w/llama.cpp/gguf-py")
from gguf import GGUFReader, GGMLQuantizationType as Q
from gguf.quants import dequantize

TENSORS = {"attn.wo_b": "attn_output_b", "ffn.shared_experts.w2": "ffn_down_shexp"}
ggml = ctypes.CDLL("/w/llama.cpp/build/bin/libggml-base.so")
ggml.ggml_quantize_chunk.restype = ctypes.c_size_t
ggml.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]


def dequant_fp8(w: torch.Tensor, s: torch.Tensor) -> np.ndarray:
    """e4m3 weight times 2^(e8m0 - 127) per block, exact in float32."""
    out_f, in_f = w.shape
    bo, bi = -(-out_f // s.shape[0]), -(-in_f // s.shape[1])
    scale = torch.exp2(s.view(torch.uint8).float() - 127)
    scale = scale.repeat_interleave(bo, 0)[:out_f].repeat_interleave(bi, 1)[:, :in_f]
    return (w.float() * scale).numpy().astype(np.float32)


def quantize(qtype: int, x: np.ndarray, imatrix: np.ndarray | None) -> bytes:
    rows, n_per_row = x.shape
    x = np.ascontiguousarray(x, dtype=np.float32)
    dst = ctypes.create_string_buffer(x.nbytes)  # any quant type is smaller than f32
    im = None if imatrix is None else np.ascontiguousarray(imatrix, dtype=np.float32)
    n = ggml.ggml_quantize_chunk(qtype, x.ctypes.data, dst, 0, rows, n_per_row,
                                 None if im is None else im.ctypes.data)
    return dst.raw[:n]


def load_imatrix(path: str):
    if not path or not os.path.exists(path):
        return {}
    r = GGUFReader(path)
    sums = {t.name[:-len(".in_sum2")]: np.array(t.data, dtype=np.float32).reshape(-1) for t in r.tensors if t.name.endswith(".in_sum2")}
    counts = {t.name[:-len(".counts")]: float(np.array(t.data).reshape(-1)[0]) for t in r.tensors if t.name.endswith(".counts")}
    return {k: v / counts[k] for k, v in sums.items() if counts.get(k)}


def gguf_index(files):
    idx = {}
    for f in files:
        r = GGUFReader(f)
        for t in r.tensors:
            idx[t.name] = (f, int(t.data_offset), int(t.n_bytes), int(t.tensor_type))
    return idx


def main():
    mode, src, spec = sys.argv[1], sys.argv[2], sys.argv[3]
    lo, hi = (int(p) for p in (spec.split("-") + [spec])[:2])
    use_imatrix = os.environ.get("IMATRIX", "")
    imatrix = load_imatrix(use_imatrix)
    files = sorted(glob.glob("/out/*.gguf" if mode == "write" else "/m/UD-Q2_K_XL/*.gguf"))
    idx = gguf_index(files)
    weight_map = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    report = []
    manifest, blob = [], open("/out/patch.bin", "wb") if mode == "write" else None
    for layer in range(lo, hi + 1):
        for hf, gg in TENSORS.items():
            wname, sname = f"layers.{layer}.{hf}.weight", f"layers.{layer}.{hf}.scale"
            gname = f"blk.{layer}.{gg}.weight"
            with safe_open(os.path.join(src, weight_map[wname]), "pt") as f:
                x = dequant_fp8(f.get_tensor(wname), f.get_tensor(sname))
            path, off, nbytes, qtype = idx[gname]
            im = imatrix.get(gname)
            q = quantize(qtype, x, im)
            if len(q) != nbytes:
                raise SystemExit(f"{gname}: {len(q)} bytes, GGUF has {nbytes}")
            with open(path, "r+b" if mode == "write" else "rb") as fh:
                fh.seek(off)
                old = fh.read(nbytes)
                same = old == q
                if mode == "write" and not same:
                    fh.seek(off)
                    fh.write(q)
            if blob is not None:
                manifest.append({"file": os.path.basename(path), "offset": off, "size": nbytes, "tensor": gname,
                                 "old_sha256": hashlib.sha256(old).hexdigest(),
                                 "new_sha256": hashlib.sha256(q).hexdigest()})
                blob.write(q)
            diff = sum(a != b for a, b in zip(old[:1 << 20], q[:1 << 20])) / min(nbytes, 1 << 20)
            err = ""
            if mode == "check":
                rms = lambda b: float(np.sqrt(np.mean((dequantize(np.frombuffer(b, dtype=np.uint8), qtype).reshape(x.shape) - x) ** 2)))
                err = f"  rms err ours {rms(q):.3e} unsloth {rms(old):.3e}"
                if im is not None:
                    wr = lambda b: float(np.sqrt(np.mean(((dequantize(np.frombuffer(b, dtype=np.uint8), qtype).reshape(x.shape) - x) ** 2) * im[None, :]) / np.mean(im)))
                    err += f"  weighted ours {wr(q):.3e} unsloth {wr(old):.3e}"
            report.append((gname, Q(qtype).name, os.path.basename(path), same, im is not None))
            print(f"{gname:28s} {Q(qtype).name:5s} imatrix={'yes' if im is not None else 'no ':3s} "
                  f"{'IDENTICAL' if same else f'differs ({diff:.1%} of first MiB)'}"
                  f"{'  -> written' if mode == 'write' and not same else ''}{err}", flush=True)
    if blob is not None:
        blob.close(); json.dump(manifest, open("/out/patch.json", "w"), indent=1)
    print(json.dumps({"identical": sum(r[3] for r in report), "total": len(report)}))


main()

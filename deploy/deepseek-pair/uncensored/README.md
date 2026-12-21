# Uncensored DeepSeek V4.1 Flash, patched into Unsloth's UD-Q2_K_XL

[dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED)
ships only full FP8 safetensors (510 GB). Rebuilding a 2-bit GGUF from those
would mean converting and quantizing the whole model, with Unsloth's recipe
guessed. Instead, we found exactly what dealignai changed and wrote only that
into Unsloth's files.

## What dealignai changed

- 25 of its 48 safetensors files are byte-identical to `deepseek-ai/DeepSeek-V4.1-Flash-1214`
  (HF's sha256 for each file). The 23 that differ, `model-00015` to `model-00037`,
  are layers 12 to 34.
- In each of those layers exactly two tensors differ: `attn.wo_b` and
  `ffn.shared_experts.w2` (weight and scale). Every expert, the router, the norms
  and the hyper-connection tensors are unchanged. `sample_diff.py` checked this
  for every file by comparing a 4 KiB slice of every tensor with the original repo;
  a full comparison of layer 22 found the same 4 tensors.

So the edit is 46 tensors: `blk.{12..34}.attn_output_b` and
`blk.{12..34}.ffn_down_shexp`. Unsloth stores them as Q8_0 (layers 12 to 26)
and Q6_K (27 to 34).

## How the patch was made

`patch_layers.py` decodes each FP8 tensor exactly (e4m3 times 2^(e8m0-127) per
32x32 block), quantizes it with ggml's own `ggml_quantize_chunk` to the type
Unsloth used, with Unsloth's `imatrix_unsloth.gguf_file`, and writes it over
the same bytes in reflinked copies of Unsloth's shards. Offsets and sizes don't
change, so the GGUF headers stay as they are.

Our bytes aren't identical to Unsloth's even for unchanged layers, since Unsloth's
pipeline rounds slightly differently. So the check was accuracy against the exact
FP8 values on unchanged layers, ours vs Unsloth's:

| Layer, tensor | Type | RMS error, ours | RMS error, Unsloth |
| --- | --- | --- | --- |
| 22 `attn_output_b` | Q8_0 | 1.175e-4 | 1.253e-4 |
| 22 `ffn_down_shexp` | Q8_0 | 9.39e-5 | 9.69e-5 |
| 35 `attn_output_b` | Q6_K | 3.80e-4 weighted | 3.99e-4 weighted |
| 35 `ffn_down_shexp` | Q6_K | 2.46e-4 weighted | 2.53e-4 weighted |

("Weighted" is weighted by the imatrix, which is what Q6_K minimizes.)

## Redoing it

On a machine with the Unsloth model in `~/gufo-models/deepseek41-q2`, about
180 GB free and XFS or btrfs (for reflinks):

1. Download `model-00015` to `model-00037` and `model.safetensors.index.json`
   from dealignai into `~/dealign/src`, and check each file's sha256 against HF.
   Download Unsloth's `imatrix_unsloth.gguf_file` into `~/dealign`.
2. Clone llama.cpp into `~/dealign/llama.cpp` and build `ggml-base`
   (`cmake -B build -DGGML_NATIVE=OFF && cmake --build build -t ggml-base`), in a
   container with Python 3, numpy, torch (CPU), safetensors and pyyaml.
3. Reflink-copy `deepseek41-q2` to `deepseek41-q2-uncensored`, then, with this
   folder at `/t`, `~/dealign` at `/w` and the copy's `UD-Q2_K_XL` at `/out`:
   `IMATRIX=/w/imatrix_unsloth.gguf_file python3 -P /t/patch_layers.py write /w/src 12-34`
   (about 90 s). Move `patch.json` and `patch.bin` out of the model folder.
4. On the other machine: reflink-copy the folder the same way, copy `patch.*`
   over (1.2 GB) and run `apply_patch.py <copy>/UD-Q2_K_XL <patch dir>`. It
   checks every region holds the original bytes before writing.
5. Compare `sha256sum` of shards 00003 to 00005 on both machines.

On 2026-12-21 the patched shards hashed to:

```
b29ad827c9817ad783d32d073c4ed5c5a816a15ab0145c5ace783d0df74fc2ed  ...-00003-of-00007.gguf
cff6aed0c406a947f83e4912a3a14f0d8a4af9ceb21e7104da46027ff5240314  ...-00004-of-00007.gguf
92a513b80547b630f3ade622627e4384aea09eeee05da82a702d8469dd83f06a  ...-00005-of-00007.gguf
```

## License

dealignai's weights are under the DealignAI Community Model License v0.3, on
top of DeepSeek's MIT license. It allows personal and internal use, changes
and quantization, but reserves hosted inference: no serving the model to
anyone other than the licensee, free or paid, through APIs, apps or model
routers. Don't publish the patched files or `patch.bin` without its
redistribution terms (section 5).

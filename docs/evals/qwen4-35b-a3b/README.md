# Qwen4-35B-A3B vs Qwen3.6-35B-A3B — same-size replacement eval

`Qwen/Qwen4-35B-A3B` (Apache-2.0, released 2026-12-03/04) is the first open
Qwen4 model and has the same 35B-total / ~3B-active MoE shape as
Qwen3.6-35B-A3B, which we serve in two slots:

| Slot | Host / runtime | Current weights |
|---|---|---|
| `qwen3.6-35b-a3b` alias (chat) | both Halos, llama.cpp Vulkan, MTP draft | `Qwen3.6-35B-A3B-MXFP4_MOE.gguf` |
| `class:tag` | RTX 3090, vLLM, `response_format` | `Qwen3.6-35B-A3B-AWQ` (patched) |

This directory holds the harness. **Agents do not run it**: it needs the
operator on Halo/RTX and the SanCerchino eval set on homelab. Keep results
outside the repository; record the conclusion here when done.

## Things that differ from 3.6 (check first)

- **Stored size is ~57B, but only ~37B needs the GPU.** The card lists 35B
  (3B active) plus a 20.5B n-gram table ("PLE") and a 2B MTP head. The table sits
  at layer 2 only; each token reads 16 rows, keyed by the last 2–3 input tokens.
  It is a sparse lookup and offloads cheaply. vLLM's recipe keeps it in host RAM
  **by default** (20.5 GB FP8 / 41 GB BF16 of host memory). SGLang offers GPU,
  host RAM (`--ple-offload-embedding`) or NVMe mmap (`--ple-offload-backend file`,
  8 GiB resident cap). SGLang measured on an RTX PRO 6000 (NVFP4): table on GPU
  46.9 GiB at 204 tok/s; table in host RAM 27.9 GiB at 200 tok/s. GPU residency
  is therefore close to 3.6's; drop the MTP head for tagging to save more.
- **New architecture (`qwen4_moe`)**: Gated DeltaNet + Qwen Sparse Attention.
  Confirm the Halo llama.cpp build (`localhost/strix-qwen38-mtp:463c0f6`, and
  the Halogen runtime) loads it. RTX vLLM 0.29.0 almost certainly needs an
  upgrade: install it in a **separate venv**, because the summary engine shares
  the current one. Check RTX host RAM for the table (or use SGLang's NVMe mode).
- **Quantizations.** Qwen publishes only BF16 and FP8. `ggml-org/Qwen4-35B-A3B-GGUF`
  has Q4_K_M/Q6_K/Q8_0 (use these on Halo). The 3090 (Ampere) has no FP8/FP4,
  so it needs a 4-bit AWQ/GPTQ (W4A16) build with vLLM support. NVFP4 and the
  W4A8 builds in the recipes do not apply. Record repo + filename + SHA-256.
- **Built-in MTP** (1 layer, updated 2026-12-07). Our 3.6 draft head is a
  separate GGUF; whether llama.cpp uses Qwen4's MTP is unverified.
- Recommended non-thinking sampling is temperature 0.7, top_p 0.8, top_k 20,
  presence_penalty 1.5. The harness uses greedy decoding for both models so they
  are compared on equal terms.

## Part A — Halo chat (`qwen3.6-35b-a3b` alias)

Use one Halo, drained, with the runner's llama.cpp idle. Download the candidate
into a scratch directory (not `model-catalog` until accepted). Use a quant of the
same class as the incumbent (MXFP4_MOE if available, else Q4_K_M), and launch
both models with **identical flags and no draft model**, one at a time, on
port 18036. Use the deployed flags: Vulkan0, `-ngl 999`, `-fa on`, q4_0 KV,
`-b/-ub 2048`, `-t 16`, `-c 262144`, `-np 1`, `--jinja`, `--reasoning off`.
`docs/evals/qwen36-mtp-strix-halo/benchmark.py` shows the full podman command.

```bash
python3 chat_ab.py --url http://127.0.0.1:18036 --model qwen3.6-35b-a3b --out ~/qwen4-eval/chat-q36
python3 chat_ab.py --url http://127.0.0.1:18036 --model qwen4-35b-a3b   --out ~/qwen4-eval/chat-q4
```

Each run writes `summary.json` with median decode tok/s, TTFT, the long-prompt
result and 7 known-answer checks (JSON, exact echo, needle in ~17k tokens,
tool call, sampled JSON), plus `review.json`: answers to a Rust bug, Italian
summary, extraction and arithmetic prompt, for side-by-side reading. Note
peak memory and load time from the server log as well.

The HF launch blog claims Qwen4-35B-A3B is "comparable to the much larger
Qwen 3.8 Flash Next". This is unverified (the chart is an image). Running
`chat_ab.py` against the Halogen `qwen3.8-flash-next-uncensored-iq4xs` endpoint as
a third column tests that claim cheaply. Note: there is no uncensored Qwen4.

Then, if Qwen4 is worth pursuing, try MTP on Qwen4 and compare against
the deployed 3.6+MTP numbers (Halo1: 81/68/111 tok/s for code/prose/json).

## Part B — `class:tag` quality and throughput (RTX)

**Memory budget: 24 GB VRAM and 32 GB host RAM.** The GPU part (4-bit,
without the MTP head) is about the size of the 3.6 AWQ. The n-gram table is the
problem. AWQ/GPTQ normally leave embedding tables in BF16, which puts ~41 GB in
host RAM: it does **not fit**. An FP8 table (~20.5 GB) leaves ~11 GB for the OS,
the runner and vLLM, which is too tight to trust. The viable option is
**SGLang with `--ple-offload-backend file`**: the table is mmapped from local
NVMe with an 8 GiB resident cap. Rough load at the tag workload: ~5 sites/s ×
~970 tokens × 16 rows × ~4 KB ≈ 300 MB/s of random reads before page-cache hits.
This is an estimate, not a measurement; record iostat and throughput. Serving
tags from SGLang needs a tag-provider variant (SGLang's server is
OpenAI-compatible and supports `response_format` json_schema). Build that only if
the eval wins. For the eval, launch SGLang by hand on port 18100 with
`--served-model-name qwen4-tag`. First confirm SGLang loads a W4A16 Qwen4 build
on Ampere. Watch host RSS: a reload must not push the box into swap.

The vLLM route below remains valid only with a checkpoint whose table is FP8,
and with host RSS checked against the 32 GB budget.

`response_format` needs vLLM, so this runs on the RTX. Drain `gpu-server` so
the tag/summary engines are unloaded, then serve each checkpoint directly
with the tag provider's argv (from `deploy/tag/rtx.runner-overlay.toml`). No
runner or gateway config changes are needed:

```bash
VENV=/home/lelloman/.simple-ai-summary/venv   # or the separate Qwen4 venv
$VENV/bin/python scripts/simple_ai_tag_provider.py --model qwen4-tag \
  --model-path /path/to/Qwen4-35B-A3B-<quant> --port 18100 -- \
  --max-model-len 2048 --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 --enable-prefix-caching --language-model-only
```

Confirm in the vLLM log that the n-gram table is on host and not on the GPU, and
record peak VRAM and host RSS. If the GPU part still does not fit 24 GB (KV
headroom at 16 sequences), record that and run the quality half wherever vLLM
fits, with `--min-sites-per-second 0`. Run the 500 tags-v2 requests (prepared as in
`docs/tagging.md`) against each model, then compare:

```bash
SIMPLE_AI_URL=http://127.0.0.1:18100 SIMPLE_AI_API_KEY=unused \
  python3 scripts/check-tags-live.py --input tags-v2-500-requests.jsonl \
  --model qwen4-tag --output ~/qwen4-eval/tag-q4.json
# same for qwen3.6-35b-a3b-tag-awq → tag-q36.json
python3 scripts/compare-tags.py --reference tags-v2-500.jsonl \
  --allowed-tags tags-v2-taxonomy.json q36=~/qwen4-eval/tag-q36.json q4=~/qwen4-eval/tag-q4.json
```

The reference is JSONL `{"id", "tags"}` from the prior tags-v2 run.
`compare-tags.py` reports exact tag-set match and mean Jaccard against the
reference and between the runs, tags outside the taxonomy, token usage and
sample disagreements. Re-score 3.6 with this script rather than comparing to the
earlier "85%": that figure's exact definition was not recorded. Read the
disagreements: if the reference itself is wrong, agreeing with it is not a gain.

## Decision rule

Replace a slot only if Qwen4, on that slot's hardware:

- **Chat:** passes all checks, decode tok/s within ~10% of 3.6 on equal settings
  (more than that only if review answers are clearly better), fits next to the
  Halo's other residents, and is judged at least as good in `review.json`.
- **Tag:** loads on the 3090 at the tag profile and holds ≥ 4.6 sites/s at 16
  concurrent; tags-v2 agreement ≥ 3.6's on the same script; no rise in
  empty/unknown tags.

Either slot can switch independently. If Qwen4 fails only on memory, wait for
the announced Qwen4 27B/smaller sizes or an official AWQ/FP8 that fits.

## Results

### Halo1 chat, 2026-12-09 (no MTP on either side)

Run by `run-ab.sh` on halo1, one model at a time, on the same llama.cpp build:
`ghcr.io/ggml-org/llama.cpp:server-vulkan`, build 13119 (d26407674), digest
`sha256:2ea67a1546a91ea653e87dec0d15710e53d6b299cda2619e490173c28c8abc82`.
Device: RADV Strix Halo. Flags: `-ngl 999 -c 65536 -np 1 -fa on -ctk/-ctv q4_0
-b/-ub 2048 -t 16 --jinja`, thinking off, greedy decoding.

| | Qwen3.6-35B-A3B MXFP4_MOE (unsloth) | Qwen4-35B-A3B Q4_K_M (ggml-org) |
|---|---:|---:|
| Decode tok/s, median of 6 × 512 tokens | **60.0** | 47.1 (−21%) |
| Time to first token, short prompt | **0.14 s** | 0.19 s |
| 17.1k-token prompt: prefill | **12.0 s** (~1,430 tok/s) | 16.9 s (~1,010 tok/s) |
| 17.1k-token prompt: decode tok/s | **56.0** | 43.3 |
| Known-answer checks | 7/7 | 7/7 |
| Cold load (warm page cache) | 15 s | 6 s |

Speed caveats: the quantizations differ. Q4_K_M has more bits per weight
than MXFP4_MOE, and ggml-org publishes no MXFP4 build. The HF blog gives
~3.8B active parameters for Qwen4 against ~3B for 3.6. Both factors predict
a slower decode, so the gap is not purely architectural. The deployed 3.6 also
uses an MTP draft head (Halo1: 81/68/111 tok/s for code/prose/json). Qwen4+MTP
(`mtp-Qwen4-35B-A3B-Q4_0.gguf`, already downloaded) has not been measured yet.

`review.json` (four prompts; anecdotal):
- **Arithmetic:** 3.6 answered "123", then showed working that gives 143.
  Qwen4 answered 143 consistently.
- **Rust bug:** both found the empty-vector panic. 3.6 misexplained it as `v[0]`
  out of bounds (it is the `n/2 - 1` usize underflow) and returns 0.0. Qwen4
  explained it correctly and offered panic and `Option` variants. Neither
  mentioned `i64` addition overflow.
- **Italian:** both fluent. 3.6 was cleaner. Qwen4 wrote "il smart working"
  (should be "lo") and used the anglicism "overlapping".
- **Extraction:** identical and correct.

### Halo1 chat with MTP, 2026-12-09

Same build and flags as above, plus `--spec-type draft-mtp`, draft on Vulkan0
with q4_0 draft KV (`run-mtp.sh`). Qwen4 uses ggml-org's
`mtp-Qwen4-35B-A3B-Q4_0.gguf`. Qwen3.6 uses the deployed
`~/flash-next/rocmfpx/drafts/Qwen3.6-35B-A3B-MTP-q4_0.gguf`. Mean of 2 runs:

| Decode tok/s | Qwen3.6 + MTP, n=7 p=0.75 (deployed settings) | Qwen4 + MTP, n=3 (llama.cpp default) | Qwen4 + MTP, n=7 p=0.75 |
|---|---:|---:|---:|
| Code | 86.6 (79 / 94) | **88.4** | 73.6 |
| Prose | **70.9** | 69.2 | 61.6 |
| JSON | 122.7 | 103.7 | **128.3** |
| 17.1k prompt, decode | **86.0** | 77.3 | 69.2 |
| 17.1k prompt, prefill | **13.5 s** | 18.8 s | 18.9 s |
| Checks | 7/7 | 7/7 | 7/7 |

With MTP, Qwen4 at n=3 roughly ties 3.6 on code and prose. It is 15% slower on
JSON and 10% slower at long-context decode. Prefill is about 40% slower
(~1,300 against ~900 tok/s on 17k tokens), so long prompts (code agents, RAG)
wait noticeably longer. Draft length behaves differently from 3.6: n=7 helps
Qwen4 only on JSON. A per-workload sweep (n=3–5) has not been done.

Raw results are on halo1 in `~/qwen4-eval/results/`.

### Quality, 2026-12-09

`quality_set.py` has 80 items: 68 auto-scored and 12 judged blind. Each
model got 1 greedy pass and 3 sampled passes (temperature 0.7, top_p 0.8,
top_k 20, presence_penalty 1.5), thinking off, served as above with MTP
(`run-quality.sh`). `quality_selftest.py` checks that reference answers score
1 and wrong answers 0 before any run is trusted. Code runs under `bwrap` with
no network. After the first scoring, three answer keys were loosened for
**both** models: "stavano giocando" is a valid translation, "C.so" is a valid
street abbreviation, and "neutral" is accepted for the mixed price opinion.

| Category | n | Qwen3.6 greedy | Qwen3.6 sampled (range) | Qwen4 greedy | Qwen4 sampled (range) |
|---|---:|---:|---:|---:|---:|
| code (executed tests) | 16 | 100% | 96% (94–100) | 100% | 98% (94–100) |
| math | 12 | 92% | 92% | **100%** | **100%** |
| extraction | 8 | 100% | 100% | 100% | 100% |
| instruction following | 12 | 83% | 83% | **92%** | **89%** (83–92) |
| tool calls | 8 | 88% | 92% (88–100) | **100%** | **96%** (88–100) |
| Italian grammar/translation | 8 | 100% | 100% | 100% | 100% |
| long context (~7k-token register) | 4 | 50% | 67% (50–75) | **100%** | **100%** |
| **All auto-scored** | 68 | 91% | 92% (91–93) | **98%** | **97%** |

- **Qwen3.6 truncations.** Qwen3.6 lost 3 items by running out of tokens
  (768/1024): it listed every row instead of giving "brief working", even when
  it had already reached the right answer. Excluding those items, the mean over
  all passes is 95.0% for Qwen3.6 against 97.3% for Qwen4. Qwen4 never hit
  the limit.
- **Real Qwen3.6 errors:** in 3 of 4 passes it answered the EUR→JPY question
  without calling the tool; it gave one wrong long-context count (6 against 4);
  one sampled business-day bug; one semver bug.
- **Real Qwen4 errors:** one sampled pass called the weather tool for Rome
  only; one semver crash.
- **Both failed** the no-letter-"e" sentence in every pass. Both mangled
  "catalog" into "dogalog" when replacing the word cat (Qwen3.6 in all passes,
  Qwen4 in 1 of 4).
- **Verbosity.** Qwen4 used 27% fewer completion tokens on the greedy pass
  (11.7k against 16.0k). Its full pass took less wall time (3.0 against 3.5
  min) despite the lower raw decode speed.

Blind pairwise judging of the 12 open-ended prompts (greedy outputs, order
shuffled per item, judged before unblinding by Claude Opus 5.5 as the only
judge): **Qwen4 6, Qwen3.6 2, ties 4**. Position A won 4 and B won 4.
- Qwen4 won: Rust lifetimes (Qwen3.6 inverted the core rule), summary, rate
  limiting, Kotlin ViewModel (only Qwen4 caught the off-main-thread
  `setValue` crash), VPN explainer, SQLite/Postgres.
- Qwen3.6 won: code review (Qwen4 misnamed the exception), SQL window (Qwen4's
  RANK example was wrong).

Limits: 80 synthetic items, one LLM judge, thinking off only, no production
traffic.

### Conclusion (Halo chat slot)

On this evidence Qwen4-35B-A3B is better than Qwen3.6-35B-A3B at the same
size: 98% against 91% auto-scored, with gains in math, tools, instruction
following and long context, plus 6–2 blind wins. With MTP (n=3) it roughly
matches on code and prose decode and answers more tersely. It is 10–15% slower
on JSON and long-context decode, with ~40% slower prefill.

Replacing the `qwen3.6-35b-a3b` slot needs:
- a llama.cpp with `qwen4_moe` in the Halo runner image (regression-test the
  other models served by it);
- the ggml-org Q4_K_M plus the MTP Q4_0 sidecar, with `--spec-draft-n-max 3`;
- keeping the 3.6 files for rollback.

## RTX 3090 and the production swap, 2026-12-09

`run-rtx.sh` and `run-rtx-lazy.sh` ran on the RTX with the runner stopped. They use llama.cpp CUDA b13098
(commit 7b9a6d7) built with `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/gcc-12`, because CUDA 12.2 rejects gcc 13.
The model is Unsloth `UD-IQ4_XS` (32.0 GB) with its built-in MTP head. The profile follows
github.com/blonestar/Qwen4-35B-A3B-Single-RTX-3090 ("agent"): all weights on the GPU, q4_0 KV, 128K
context, `-ub 512`, MTP drafting 2 tokens.

| Decode tok/s (same harness) | Qwen3.6 MXFP4 (previous production) | Qwen4, table in RAM | Qwen4, table lazily read from NVMe |
|---|---:|---:|---:|
| code / prose / json | 141.5 / 141.6 / 141.8 | 186.1 / 172.6 / 214.9 | 185.2 / 171.4 / 213.7 |
| 17.1k prompt: prefill / decode | 5.5 s / 123.9 | 4.9 s / 171.7 | 4.9 s / 170.1 |
| peak VRAM | 22.4 GB | 21.9 GB | 21.9 GB |
| host RAM available | — | ~8 GB | ~26.5 GB |

Lazy mode (`--load-mode mmap --lazy-mode on`) costs nothing measurable here and leaves RAM to the
CPU engines, so production uses it. The file may have been partly page-cached from the previous run,
so the first requests after a cold boot can be slower.

Quality of `UD-IQ4_XS` on the same set (greedy + 1 sample): 94% / 97% auto-scored. Against the Halo
Q4_K_M it lost one code item (group ordering) and one rounding item. It is still above Qwen3.6 (91% / 92%).

**Production swap (done 2026-12-09):**
- **RTX runner `~/config.toml`** (backup `config.toml.before-qwen4-20261209T131023`):
  - `server_binary` is now `~/llama.cpp-qwen4/build/bin/llama-server`. The old `~/llama.cpp` (b9912) is kept.
  - Smoke-tested on the new build: Qwen3.8-Cyber GGUF and Embedding-8B.
  - Profile `[engines.llama_cpp.models."Qwen4-35B-A3B-UD-IQ4_XS"]`: `parallel = 1`,
    `mtp = { draft_tokens = 2 }`, `default_effort = "none"`, and the flags above in `extra_args`
    (they follow the engine-wide flags, so they win).
  - Route `aliases = ["code:fast", "qwen4-35b-a3b"]`.
  - `default_effort = "none"` is needed. The profile's `--reasoning on` overrides the global
    `--reasoning off`, so without a default, requests that omit `reasoning_effort` think.
- **Gateway:** `[models] fast = ["qwen4-35b-a3b", "Qwen4-35B-A3B-UD-IQ4_XS"]`. Edited in place to keep
  the bind-mounted inode (backup `homelab-data/simple-ai/config.toml.pre-qwen4-*`), then the container
  was restarted. Audit log: in the last 30 days nobody requested Qwen3.6 by name; only `code:fast`
  and `class:fast`.
- **Removed:** Qwen3.6 MXFP4 GGUF and MTP drafts on RTX, halo1 and halo2.
- **Kept:** `Qwen3.6-35B-A3B-AWQ`, which still serves `class:tag` (vLLM; see Part B).

## class:big traffic replayed on Qwen4, 2026-12-10

In the last 30 days, `class:big` (Halogen Flash-Next on halo2) was 99.6% one
client: pezzottify-embedding-sync. It runs a step-wise agent that matches catalog
recordings to compositions, called nightly. Each request carries the whole research
state and 6 tools, with temperature 0, thinking off and about 9k characters. 694
request bodies were still in the audit log. 60 of them, evenly spaced by size, were
replayed unchanged, one at a time, on each runner's local API: Flash-Next on halo2,
and Qwen4 UD-IQ4_XS on the RTX (the class:fast profile). Responses were not logged,
so the checks below use the prompt's own rules.

| Per 60 steps | Flash-Next (halo2) | Qwen4 Q4_K_M (halo1, same hardware) | Qwen4 UD-IQ4_XS (RTX) |
|---|---:|---:|---:|
| median / p90 latency | 4.9 s / 6.4 s | 4.7 s / 9.8 s | 1.7 s / 3.9 s |
| output tokens per step (mean) | 100 | 239 | 175 |
| reply is neither a tool call nor bare JSON | 3 | 1 | 0 |
| reply repeats a request already in `attempted_requests` | 32 | 22 | 22 |
| IDs returned without a verified pair (forbidden) | 2 | 0 | 1 |

The two models rarely picked the same action (0 identical calls). Neither
violation count is low, so the pezzottify prompt or its state could be clearer
about repeats. On the same Strix Halo hardware the two take about as long per
step: Qwen4 generates about twice as fast per token but writes about twice as much
(more tool calls batched per step), and llama.cpp reads prompts slowly on Halo.
The 3× speedup comes from the RTX, where Flash-Next (98 GB) cannot run and Qwen4
(21 GB) can. Rule-following is similar, slightly better for Qwen4; the sample
cannot show which model knows the music better. The real measure is
pezzottify's validated links per recording; an A/B run inside pezzottify should
decide a switch to `class:fast`. Throughput note: the RTX profile has 1 slot and
Halogen has 4, so concurrent clients should use `parallel` > 1 on the RTX first.

## halo1 as the class:fast fallback, 2026-12-10

- **halo1 runner:** serves only llama.cpp, with `Qwen4-35B-A3B-Q4_K_M` from a
  dedicated model folder (`~/simple-ai-llama-models`). Halogen, extraction,
  decisions and audio are disabled there, so `class:big` (98 GB) never lands next
  to the agent VMs.
  - Image `ghcr.io/ggml-org/llama.cpp:server-vulkan` b13119, pinned by digest.
  - Draft head `mtp-Qwen4-35B-A3B-Q4_0.gguf` via `-md`, 3 tokens, accepting 85–92%,
    about 100 tok/s. Cold load 7 s.
- **Gateway:** `class:fast` lists the halo1 model; `class_preferences.fast` is
  `["gpu-server", "halo"]` (the RTX first); `speculative_wake_targets.fast` is
  `["gpu-server"]`, so a class:fast request never wakes halo1.
  - 2026-12-11: `speculative_wake_targets.fast` is now `["gpu-server", "halo"]`. A class:fast
    request with both asleep wakes both and is served by the first ready (halo1 resumes in about
    6 s); the RTX gets the model loaded once it connects and takes the following requests.
- **Shared host:** the agent VMs and Qwen4 (about 25 GB) fit together in 128 GB.
  Disable `strix-halo-01` in SimpleAI before agents need the whole machine.

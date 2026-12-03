# Vision: image embeddings and faces

Two capabilities for photo libraries (for example ScT), served by runners'
`vision` engine:

- **Image embeddings**: one vector per image, plus text embeddings in the same
  space, so images can be searched by text ("a beach at sunset") or by
  similarity to another image.
- **Faces**: every face in an image with its box, landmarks and an identity
  embedding, so faces of the same person can be grouped.

Both take an image upload (JPEG, PNG, WebP, HEIC/HEIF, …). EXIF orientation is
applied before anything else, so coordinates match the image as displayed.

## Endpoints

Usual inference credentials. Models are requested by id: a model listed under
`[models].vision` is open to every caller; others need `model:specific`.
`X-Simple-AI-Max-Wait` is honoured, like the other inference endpoints
([deferred dispatch](deferred-dispatch.md)). Vision models swap with the other
models on a shared GPU, so the example config defers vision requests without
the header by default (`[deferred.class_default_wait_secs] vision = 120`);
send `X-Simple-AI-Max-Wait: 0` for an answer at once.

### `POST /v1/images/embeddings`

Multipart: `file`, and `options` = `{"model": "siglip2-base"}`.

```json
{"object": "image.embedding", "model": "siglip2-base", "embedding": [0.012, …], "dim": 768}
```

### `POST /v1/images/text-embeddings`

JSON: `{"model": "siglip2-base", "input": ["a beach at sunset", "a dog"]}`
(1-256 texts, each up to 4096 bytes).

```json
{"object": "list", "model": "siglip2-base", "dim": 768,
 "data": [{"index": 0, "embedding": […]}, {"index": 1, "embedding": […]}]}
```

All vectors are L2-normalized: the dot product of an image vector and a text
vector is their cosine similarity. Use it to rank; absolute values are small
with SigLIP (a good match may score 0.1), so compare scores rather than
applying a fixed threshold.

### `POST /v1/faces`

Multipart: `file`, and `options`:

| Option | Meaning |
|---|---|
| `model` | Face model id, for example `buffalo-l`. |
| `min_score` | Drop detections below this confidence (0-1). Default 0.5; the detector reports down to 0.3. |
| `max_faces` | Keep at most this many faces, largest first (1-1000). |

```json
{"object": "faces", "model": "buffalo-l", "width": 1280, "height": 886, "dim": 512,
 "faces": [{"bbox": [412.3, 98.1, 501.7, 214.9], "score": 0.92,
            "landmarks": [[440.1, 141.2], [475.0, 140.8], [458.3, 162.0], [444.9, 185.5], [472.6, 185.1]],
            "embedding": [0.03, …]}]}
```

- `bbox` is `[x1, y1, x2, y2]` in pixels; `landmarks` are left eye, right eye,
  nose, left and right mouth corners.
- `embedding` is L2-normalized; the dot product of two faces is their
  similarity. Different people stay low (0.22 at most between the six people
  in our test photo). ArcFace thresholds for "same person" are commonly set
  between 0.3 and 0.5: tune on your own photos before clustering.
- An image without faces returns `"faces": []`.

Errors: `400` for a missing file, invalid options, a file that is not an image,
or a model of the wrong kind (a face model on `/v1/images/embeddings`).

## Async jobs

Both are job task types, so a stored photo can get OCR, an image embedding
and faces in one job, and each model's work runs grouped instead of swapping
models per photo:

```json
{"tasks": [
  {"id": "ocr",   "type": "ocr"},
  {"id": "clip",  "type": "image.embeddings", "options": {"model": "siglip2-base"}},
  {"id": "faces", "type": "faces", "options": {"model": "buffalo-l"}}
]}
```

See [async-jobs.md](async-jobs.md).

## Default models

| Id | Kind | Model | Output | Licence |
|---|---|---|---|---|
| `siglip2-base` | `image_embedding` | open_clip `ViT-B-16-SigLIP2` / `webli` | 768 dims | Apache-2.0 |
| `buffalo-l` | `faces` | InsightFace `buffalo_l` (RetinaFace-style detector + ArcFace R50) | 512 dims | non-commercial research only |

The provider takes any open_clip model (`--open-clip-model`,
`--open-clip-pretrained`) and any InsightFace pack (`--insightface-pack`), so
other models are a config change. **InsightFace's pretrained packs may not be
used commercially**; swap the pack if that matters for your deployment.

Changing the image embedding model changes the vector space: re-embed stored
images, and do not mix vectors from different models.

## Running it

On the runner host (rtx in `scripts/configs/rtx.toml`):

1. `scripts/setup-vision.sh` builds `~/simple-ai-vision/.venv` from
   `scripts/vision-requirements.txt` and downloads both models, so the
   provider can start offline. `VISION_CPU_ONLY=1` keeps the CPU ONNX runtime.
2. `scripts/deploy-fleet.sh` uploads `simple-ai-vision-provider.py` with the
   runner.
3. Enable `[engines.vision]` in the runner config, and put `vision = "cuda:0"`
   under `[engine_resources]` when the GPU is shared with other engines.
4. On the gateway, list the model ids under `[models].vision`.

```toml
[engines.vision]
enabled = true
command = ["/home/lelloman/simple-ai-vision/.venv/bin/python", "/home/lelloman/simple-ai-vision-provider.py"]
max_loaded_models = 2
max_file_mb = 50

[[engines.vision.models]]
id = "siglip2-base"
kind = "image_embedding"
args = ["--open-clip-model", "ViT-B-16-SigLIP2", "--open-clip-pretrained", "webli", "--half"]

[[engines.vision.models]]
id = "buffalo-l"
kind = "faces"
args = ["--insightface-pack", "buffalo_l", "--insightface-root", "/home/lelloman/simple-ai-vision/insightface"]
```

Each model is its own provider process (`kind` decides which endpoints accept
it), loaded on first use and unloaded like other engines' models. The
defaults are small (about 1.5 GB of SigLIP2 weights, half that in GPU memory
with `--half`, and 0.3 GB for `buffalo_l`), so `max_loaded_models = 2` keeps
both resident together.

Mixed versions are safe: the gateway routes vision requests by model id, and
the runner advertises no new capability type, so an older gateway simply does
not offer the endpoints.

#!/usr/bin/env python3
"""SimpleAI vision provider: image embeddings (open_clip) and faces (InsightFace).

The Rust runner starts this process with:
  --model <model-id> --port <port> --kind image_embedding|faces [model args]

and talks to it over HTTP on 127.0.0.1:
  GET  /health
  POST /v1/images/embeddings       multipart: file, options {"model"}
  POST /v1/images/text-embeddings  JSON: {"model", "input": [texts]}   (image_embedding)
  POST /v1/faces                   multipart: file, options {"model", "min_score"?, "max_faces"?}

Images are decoded with Pillow after applying EXIF orientation, so coordinates
match the image as people see it. HEIC/HEIF is read when pillow-heif is
installed. Input that is not a readable image gets HTTP 400.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading
from email.parser import BytesParser
from email.policy import default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from PIL import Image, ImageOps

try:  # Optional: HEIC/HEIF photos from phones.
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover - depends on the environment
    pass

# Refuse decompression bombs well above any real photo (about 16k x 16k).
Image.MAX_IMAGE_PIXELS = 256_000_000


class BadInput(ValueError):
    """The request cannot be served: answered with HTTP 400."""


def decode_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
    except Exception as exc:  # Pillow raises many types for bad input
        raise BadInput(f"cannot read image: {exc}") from exc


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class ImageEmbedder:
    """An open_clip model: images and texts into one normalized space."""

    def __init__(self, args: argparse.Namespace) -> None:
        import open_clip
        import torch

        self.torch = torch
        self.device = pick_device(args.device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            args.open_clip_model,
            pretrained=args.open_clip_pretrained,
            device=self.device,
        )
        model.eval()
        if self.device.startswith("cuda") and args.half:
            model = model.half()
        self.dtype = next(model.parameters()).dtype
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(args.open_clip_model)

    def describe(self) -> dict[str, Any]:
        return {"device": self.device, "dtype": str(self.dtype)}

    def embed_image(self, image: Image.Image) -> np.ndarray:
        pixels = self.preprocess(image).unsqueeze(0).to(self.device, self.dtype)
        with self.torch.no_grad():
            features = self.model.encode_image(pixels)
        return l2_normalize(features.float().cpu().numpy())[0]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(texts).to(self.device)
        with self.torch.no_grad():
            features = self.model.encode_text(tokens)
        return l2_normalize(features.float().cpu().numpy())


class FaceAnalyzer:
    """InsightFace detection plus recognition (ArcFace) embeddings."""

    def __init__(self, args: argparse.Namespace) -> None:
        from insightface.app import FaceAnalysis

        device = args.device
        if device == "auto":
            import onnxruntime

            available = onnxruntime.get_available_providers()
            device = "cuda" if "CUDAExecutionProvider" in available else "cpu"
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device.startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        self.device = device
        self.min_score = args.face_min_score
        self.app = FaceAnalysis(
            name=args.insightface_pack,
            root=args.insightface_root,
            providers=providers,
            allowed_modules=["detection", "recognition"],
        )
        self.app.prepare(
            ctx_id=0 if device.startswith("cuda") else -1,
            det_size=(args.det_size, args.det_size),
            # Detect down to 0.3 so a request may ask for a lower min_score.
            det_thresh=min(self.min_score, 0.3),
        )

    def describe(self) -> dict[str, Any]:
        return {"device": self.device}

    def analyze(self, image: Image.Image, min_score: float | None, max_faces: int | None):
        # InsightFace expects BGR.
        bgr = np.asarray(image)[:, :, ::-1].copy()
        threshold = self.min_score if min_score is None else min_score
        faces = [f for f in self.app.get(bgr) if float(f.det_score) >= threshold]
        faces.sort(
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True,
        )
        if max_faces is not None:
            faces = faces[:max_faces]
        return [
            {
                "bbox": [round(float(v), 2) for v in face.bbox],
                "score": round(float(face.det_score), 4),
                "landmarks": [[round(float(x), 2), round(float(y), 2)] for x, y in face.kps]
                if face.kps is not None
                else [],
                "embedding": [float(v) for v in face.normed_embedding],
            }
            for face in faces
        ]


class Provider:
    def __init__(self, args: argparse.Namespace) -> None:
        self.model_id = args.model
        self.kind = args.kind
        # One inference at a time: the models are not shared across threads safely
        # and a single GPU gains nothing from interleaving.
        self.lock = threading.Lock()
        if self.kind == "image_embedding":
            self.backend: Any = ImageEmbedder(args)
        elif self.kind == "faces":
            self.backend = FaceAnalyzer(args)
        else:
            raise SystemExit(f"unknown --kind {self.kind}")

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "model": self.model_id, "kind": self.kind, **self.backend.describe()}

    def check_model(self, options: dict[str, Any]) -> None:
        if options.get("model") != self.model_id:
            raise BadInput(
                f"model {options.get('model')} does not match loaded model {self.model_id}"
            )

    def image_embedding(self, data: bytes, options: dict[str, Any]) -> dict[str, Any]:
        self.require("image_embedding")
        self.check_model(options)
        image = decode_image(data)
        with self.lock:
            vector = self.backend.embed_image(image)
        return {
            "object": "image.embedding",
            "model": self.model_id,
            "embedding": [float(v) for v in vector],
            "dim": int(vector.shape[0]),
        }

    def text_embeddings(self, body: dict[str, Any]) -> dict[str, Any]:
        self.require("image_embedding")
        self.check_model(body)
        texts = body.get("input")
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            raise BadInput("input must be a non-empty list of strings")
        with self.lock:
            vectors = self.backend.embed_texts(texts)
        return {
            "object": "list",
            "model": self.model_id,
            "dim": int(vectors.shape[1]),
            "data": [
                {"index": i, "embedding": [float(v) for v in vector]}
                for i, vector in enumerate(vectors)
            ],
        }

    def faces(self, data: bytes, options: dict[str, Any]) -> dict[str, Any]:
        self.require("faces")
        self.check_model(options)
        image = decode_image(data)
        with self.lock:
            faces = self.backend.analyze(image, options.get("min_score"), options.get("max_faces"))
        return {
            "object": "faces",
            "model": self.model_id,
            "width": image.width,
            "height": image.height,
            "dim": len(faces[0]["embedding"]) if faces else 512,
            "faces": faces,
        }

    def require(self, kind: str) -> None:
        if self.kind != kind:
            raise BadInput(f"{self.model_id} serves {self.kind}, not {kind}")


class Handler(BaseHTTPRequestHandler):
    provider: Provider

    def log_message(self, fmt: str, *args: Any) -> None:
        # The runner pipes stderr; per-request lines are opt-in (see the audio provider).
        if os.environ.get("SIMPLE_AI_PROVIDER_LOG_REQUESTS"):
            sys.stderr.write("%s - %s\n" % (self.log_date_time_string(), fmt % args))

    def send_json(self, status: HTTPStatus, body: dict[str, Any]) -> None:
        raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        self.send_json(HTTPStatus.OK, self.provider.health())

    def do_POST(self) -> None:
        try:
            if self.path == "/v1/images/embeddings":
                data, options = self.read_multipart()
                response = self.provider.image_embedding(data, options)
            elif self.path == "/v1/faces":
                data, options = self.read_multipart()
                response = self.provider.faces(data, options)
            elif self.path == "/v1/images/text-embeddings":
                response = self.provider.text_embeddings(self.read_json())
            else:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            self.send_json(HTTPStatus.OK, response)
        except BadInput as exc:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": {"type": "invalid_request", "message": str(exc)}})
        except Exception as exc:
            self.send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": {"type": type(exc).__name__, "message": str(exc)}},
            )

    def read_body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length", "0") or "0"))

    def read_json(self) -> dict[str, Any]:
        try:
            body = json.loads(self.read_body())
        except ValueError as exc:
            raise BadInput(f"invalid JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise BadInput("body must be a JSON object")
        return body

    def read_multipart(self) -> tuple[bytes, dict[str, Any]]:
        content_type = self.headers.get("Content-Type", "")
        header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
        message = BytesParser(policy=default).parsebytes(header + self.read_body())
        data = None
        options = None
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name == "file":
                data = part.get_payload(decode=True)
            elif name == "options":
                try:
                    options = json.loads(part.get_payload(decode=True).decode("utf-8"))
                except ValueError as exc:
                    raise BadInput(f"invalid options: {exc}") from exc
        if not data:
            raise BadInput("missing multipart file")
        if not isinstance(options, dict):
            raise BadInput("missing multipart options")
        return data, options


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--kind", required=True, choices=["image_embedding", "faces"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    image = parser.add_argument_group("image_embedding")
    image.add_argument("--open-clip-model", default="ViT-B-16-SigLIP2")
    image.add_argument("--open-clip-pretrained", default="webli")
    image.add_argument("--half", action="store_true", help="fp16 weights on CUDA")
    faces = parser.add_argument_group("faces")
    faces.add_argument("--insightface-pack", default="buffalo_l")
    faces.add_argument("--insightface-root", default=os.path.expanduser("~/.insightface"))
    faces.add_argument("--det-size", type=int, default=640)
    faces.add_argument("--face-min-score", type=float, default=0.5)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    Handler.provider = Provider(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"simple-ai-vision-provider model={args.model} kind={args.kind} "
        f"host={args.host} port={args.port} {Handler.provider.backend.describe()}",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""AI4Bharat INCLUDE 263-class ISL inference API.

The preprocessing dimensions and Transformer architecture follow the public
AI4Bharat/INCLUDE reference implementation. This API receives normalized
landmark coordinates, not camera frames or video.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertLayer

BASE_DIR = Path(__file__).resolve().parent
LABEL_PATH = BASE_DIR / "label_maps" / "label_map_include.json"
WEIGHTS_PATH = BASE_DIR / "include_no_cnn_transformer_large.pth"
WEIGHTS_URL = os.getenv(
    "INCLUDE_WEIGHTS_URL",
    "https://api.wandb.ai/files/abdur-ai4bharat/include-no-cnn/1nywb73r/augs_transformer.pth",
)
MAX_FRAMES = 169
FEATURES_PER_FRAME = 134
FRAME_WIDTH = 1920.0
FRAME_HEIGHT = 1080.0

class PositionEmbedding(nn.Module):
    def __init__(self, config: BertConfig):
        super().__init__()
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = self.position_ids[:, :x.size(1)]
        x = x + self.position_embeddings(positions)
        x = self.LayerNorm(x)
        return self.dropout(x)

class IncludeTransformer(nn.Module):
    def __init__(self, n_classes: int = 263):
        super().__init__()
        cfg = BertConfig(
            hidden_size=512,
            num_attention_heads=8,
            num_hidden_layers=4,
            max_position_embeddings=256,
            layer_norm_eps=1e-12,
            hidden_dropout_prob=0.1,
        )
        self.l1 = nn.Linear(134, 512)
        self.embedding = PositionEmbedding(cfg)
        self.layers = nn.ModuleList([BertLayer(cfg) for _ in range(4)])
        self.l2 = nn.Linear(512, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.l1(x)
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)[0]
        x = torch.max(x, dim=1).values
        x = F.dropout(x, p=0.2, training=self.training)
        return self.l2(x)

MODEL: IncludeTransformer | None = None
MODEL_ERROR: str | None = None
LABELS_BY_INDEX: dict[int, str] = {}
REQUESTS: dict[str, deque[float]] = defaultdict(deque)

app = FastAPI(title="Bridge INCLUDE ISL inference", version="0.1.0")
local_origins = ["http://localhost:8080", "http://127.0.0.1:8080"]
origins_raw = os.getenv("ALLOWED_ORIGINS")
origins = [x.strip() for x in origins_raw.split(",") if x.strip()] if origins_raw else local_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


def download_weights() -> None:
    if WEIGHTS_PATH.exists() and WEIGHTS_PATH.stat().st_size > 1024:
        return
    temp_path = WEIGHTS_PATH.with_suffix(".download")
    request = urllib.request.Request(WEIGHTS_URL, headers={"User-Agent": "Bridge-INCLUDE/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response, open(temp_path, "wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
    except Exception as exc:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise RuntimeError(f"Could not download the official INCLUDE checkpoint: {exc}") from exc
    if not temp_path.exists() or temp_path.stat().st_size < 1024:
        raise RuntimeError("The INCLUDE checkpoint download was empty or incomplete.")
    temp_path.replace(WEIGHTS_PATH)


def load_model() -> None:
    global MODEL, MODEL_ERROR, LABELS_BY_INDEX
    try:
        torch.set_num_threads(max(1, int(os.getenv("TORCH_THREADS", "2"))))
        with open(LABEL_PATH, "r", encoding="utf-8") as file:
            labels = json.load(file)
        if len(labels) != 263 or set(labels.values()) != set(range(263)):
            raise RuntimeError("The INCLUDE label map does not contain the expected 263 classes.")
        LABELS_BY_INDEX = {int(index): str(label) for label, index in labels.items()}
        download_weights()
        model = IncludeTransformer(n_classes=263)
        checkpoint = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
        state = checkpoint.get("model") if isinstance(checkpoint, dict) else None
        if not isinstance(state, dict):
            raise RuntimeError("The checkpoint does not contain the expected 'model' state dictionary.")
        model.load_state_dict(state, strict=True)
        model.eval()
        MODEL = model
        MODEL_ERROR = None
    except Exception as exc:
        MODEL = None
        MODEL_ERROR = str(exc)
        print(f"INCLUDE model could not be loaded: {MODEL_ERROR}", flush=True)


@app.on_event("startup")
def startup_event() -> None:
    load_model()


def prepare_input(frames: Any) -> torch.Tensor:
    if not isinstance(frames, list) or not (12 <= len(frames) <= MAX_FRAMES):
        raise ValueError(f"frames must contain between 12 and {MAX_FRAMES} samples.")
    clean: list[list[float]] = []
    for frame_index, frame in enumerate(frames):
        if not isinstance(frame, list) or len(frame) != FEATURES_PER_FRAME:
            raise ValueError(f"Frame {frame_index + 1} must contain exactly {FEATURES_PER_FRAME} values.")
        values: list[float] = []
        for value in frame:
            if value is None:
                values.append(float("nan"))
            elif isinstance(value, (int, float)) and np.isfinite(value):
                values.append(float(value))
            else:
                raise ValueError("Frame values must be finite numbers or null for missing landmarks.")
        clean.append(values)

    # The reference pipeline stores pose(25), hand1(21), hand2(21) as x/y pairs.
    arr = np.asarray(clean, dtype=np.float32).reshape(len(clean), 67, 2)
    frame_positions = np.arange(arr.shape[0], dtype=np.float32)
    for point in range(67):
        for axis in range(2):
            column = arr[:, point, axis]
            valid = np.isfinite(column)
            if not valid.any():
                arr[:, point, axis] = 0.0
            elif not valid.all():
                arr[:, point, axis] = np.interp(frame_positions, frame_positions[valid], column[valid])
    # Match AI4Bharat's evaluate.py scaling: x * 1920 and y * 1080.
    arr[:, :, 0] *= FRAME_WIDTH
    arr[:, :, 1] *= FRAME_HEIGHT
    data = arr.reshape(len(clean), FEATURES_PER_FRAME)
    if len(clean) < MAX_FRAMES:
        data = np.pad(data, ((0, MAX_FRAMES - len(clean)), (0, 0)), mode="constant")
    elif len(clean) > MAX_FRAMES:
        data = data[:MAX_FRAMES]
    return torch.from_numpy(data.astype(np.float32)).unsqueeze(0)


def rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    now = time.time()
    hits = REQUESTS[client]
    while hits and now - hits[0] > 60:
        hits.popleft()
    if len(hits) >= 30:
        raise HTTPException(status_code=429, detail="Temporary request limit reached. Try again in a minute.")
    hits.append(now)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ready": MODEL is not None,
        "model": "AI4Bharat INCLUDE · 263 isolated ISL word classes",
        "error": MODEL_ERROR,
    }


@app.post("/predict")
def predict(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    rate_limit(request)
    if MODEL is None:
        raise HTTPException(status_code=503, detail=MODEL_ERROR or "INCLUDE model is still loading.")
    try:
        tensor = prepare_input(payload.get("frames"))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    with torch.inference_mode():
        logits = MODEL(tensor)
        probabilities = torch.softmax(logits, dim=-1)[0]
        values, indices = torch.topk(probabilities, k=3)
    predictions = [
        {"label": LABELS_BY_INDEX[int(index)], "score": float(score)}
        for score, index in zip(values.tolist(), indices.tolist())
    ]
    return {
        "predictions": predictions,
        "model": "AI4Bharat INCLUDE",
        "classes": 263,
        "note": "Scores are raw softmax outputs, not calibrated confidence or proof of a correct translation.",
    }

"""Download AI4Bharat INCLUDE-small weights and export a browser-ready ONNX model.

Run from the project root:
    py -3.11 tools/export_include_onnx.py

The resulting file is models/include.onnx. It is loaded and run by ONNX Runtime
Web in the browser; no Python service is used by the deployed website.
"""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
CACHE = TOOLS / "cache"
WEIGHTS_PATH = CACHE / "include_no_cnn_transformer_small.pth"
OUTPUT_PATH = ROOT / "models" / "include.onnx"
WEIGHTS_URL = (
    "https://api.wandb.ai/files/abdur-ai4bharat/"
    "include-no-cnn/2kuznb3t/augs_transformer.pth"
)

sys.path.insert(0, str(TOOLS))
from model_arch import IncludeSmallTransformer  # noqa: E402


def download_weights() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    if WEIGHTS_PATH.exists() and WEIGHTS_PATH.stat().st_size > 1024:
        print(f"Using cached checkpoint: {WEIGHTS_PATH}")
        return

    temp_path = WEIGHTS_PATH.with_suffix(".download")
    request = urllib.request.Request(
        WEIGHTS_URL,
        headers={"User-Agent": "Bridge-INCLUDE-OnDevice/1.0"},
    )
    print("Downloading the official INCLUDE-small checkpoint...")
    try:
        with urllib.request.urlopen(request, timeout=180) as response, temp_path.open("wb") as output:
            total = response.headers.get("Content-Length")
            if total:
                print(f"Checkpoint size: {int(total) / (1024 * 1024):.1f} MiB")
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not download the official INCLUDE-small checkpoint. "
            "Check your internet connection and try again."
        ) from exc

    if not temp_path.exists() or temp_path.stat().st_size < 1024:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError("The checkpoint download was empty or incomplete.")
    temp_path.replace(WEIGHTS_PATH)


def main() -> int:
    print("Bridge on-device INCLUDE model exporter")
    print("Model: INCLUDE small Transformer · 263 ISL isolated-word classes")

    download_weights()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

    print("Loading checkpoint with a restricted safe-global allowlist...")
    # The official INCLUDE checkpoint includes NumPy metadata (scalar values,
    # dtypes and, depending on the NumPy version used to create it, ndarray
    # reconstruction helpers). PyTorch's restricted weights-only loader does
    # not allow these automatically. Explicitly allowlist only the standard
    # NumPy constructors/types needed for this metadata. Keep weights_only=True;
    # do NOT switch to unrestricted pickle loading.
    numpy_major = int(np.__version__.split(".", 1)[0])
    np_core = np._core if numpy_major >= 2 else np.core
    safe_numpy_globals = [
        np_core.multiarray.scalar,
        np_core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        # NumPy 1.x represents all dtype instances with np.dtype. NumPy 2.x
        # uses concrete dtype classes (for example Float32DType). Allow the
        # standard numeric dtype classes that can occur in checkpoint metadata.
        type(np.dtype(np.uint32)),
        type(np.dtype(np.int32)),
        type(np.dtype(np.int64)),
        type(np.dtype(np.float32)),
        type(np.dtype(np.float64)),
        type(np.dtype(np.bool_)),
    ]
    # De-duplicate: with NumPy 1.x the dtype entries resolve to the same class.
    safe_numpy_globals = list(dict.fromkeys(safe_numpy_globals))
    with torch.serialization.safe_globals(safe_numpy_globals):
        checkpoint = torch.load(
            WEIGHTS_PATH,
            map_location="cpu",
            weights_only=True,
        )
    state = checkpoint.get("model") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict):
        raise RuntimeError("Checkpoint did not contain the expected 'model' weights.")

    model = IncludeSmallTransformer(n_classes=263)
    model.load_state_dict(state, strict=True)
    model.eval()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, 169, 134), dtype=torch.float32)
    print("Exporting ONNX model (fixed input: [1, 169, 134])...")
    torch.onnx.export(
        model,
        dummy,
        str(OUTPUT_PATH),
        input_names=["frames"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        export_params=True,
        dynamo=False,
    )

    print("Checking ONNX graph...")
    onnx_model = onnx.load(str(OUTPUT_PATH))
    onnx.checker.check_model(onnx_model)

    print("Comparing PyTorch and ONNX Runtime outputs...")
    sample = np.random.default_rng(7).normal(
        size=(1, 169, 134)
    ).astype(np.float32)
    with torch.inference_mode():
        expected = model(torch.from_numpy(sample)).cpu().numpy()
    session = ort.InferenceSession(
        str(OUTPUT_PATH), providers=["CPUExecutionProvider"]
    )
    actual = session.run(["logits"], {"frames": sample})[0]
    max_error = float(np.max(np.abs(expected - actual)))
    if not np.allclose(expected, actual, rtol=2e-3, atol=2e-4):
        raise RuntimeError(
            f"ONNX output differs from PyTorch (maximum absolute error {max_error:.6g})."
        )

    digest = hashlib.sha256(OUTPUT_PATH.read_bytes()).hexdigest()
    size_mib = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print("\nSUCCESS")
    print(f"ONNX file: {OUTPUT_PATH}")
    print(f"Size: {size_mib:.1f} MiB")
    print(f"SHA-256: {digest}")
    print(f"PyTorch/ONNX max absolute difference: {max_error:.6g}")
    print("Next: upload models/include.onnx with the Bridge website files.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nEXPORT FAILED: {exc}", file=sys.stderr)
        raise

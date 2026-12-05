# Bridge — on-device AI4Bharat INCLUDE ISL recognition

This version removes the separate Python inference server from Sign mode. The phone browser runs the INCLUDE model locally through ONNX Runtime Web. It downloads the ONNX model once from the Bridge website and stores the binary in IndexedDB for later visits.

## What runs where

- **On the phone:** camera capture, MediaPipe hand/pose landmark extraction, sequence preprocessing, and ONNX model inference.
- **Downloaded once:** the compact INCLUDE-small ONNX model (`models/include.onnx`). The browser stores a copy in IndexedDB.
- **CDN dependencies:** ONNX Runtime Web and MediaPipe Tasks/WASM are loaded from jsDelivr/Google's MediaPipe model storage. The first load needs internet access. This version runs model inference locally, but it is not a fully self-contained offline PWA yet.
- **Other Bridge features:** `api/ask.js` remains unchanged for the existing Scene, Read, Braille, and Cash vision features. Sign mode does not call that API or upload sign frames/landmarks.

The browser tries WebGPU first when available and falls back to ONNX Runtime Web's WASM CPU backend. Android Chrome on a supported device can use WebGPU; other supported browsers can use WASM. Actual speed depends on the phone.

## Required one-time model build

The exported ONNX file is not included in this ZIP because the build requires downloading the official AI4Bharat checkpoint and executing the conversion. Build it on a Windows computer with internet access, then upload the generated binary with the site.

1. Install **Python 3.11**.
2. Extract this ZIP.
3. Double-click `tools/build_model_windows.bat` from the extracted project. It creates a local virtual environment, installs CPU PyTorch and export dependencies, downloads the official INCLUDE-small checkpoint, exports ONNX, checks the ONNX graph, and compares ONNX Runtime output with PyTorch output.
4. When it finishes successfully, confirm this file exists:

   `models/include.onnx`

5. Upload the whole project to your GitHub repository, including `models/include.onnx`. Keep `api/ask.js` inside the `api` folder.
6. Let Vercel redeploy. Open Bridge on the phone, go to **Sign**, select **Indian Sign Language**, and tap **Download model to this device**.
7. Once the model status says it is loaded, tap **Start sign tracking**, then **Start ISL sign capture**. Perform one isolated sign and tap **Stop and recognise**.

The first-time model build and the first-time phone download both need an internet connection. The Python checkpoint and the temporary export environment stay on the computer; only the ONNX model file is uploaded to your website.

### If you prefer to run the build manually

From the project root in Command Prompt:

```bat
py -3.11 -m venv .venv-include-export
.venv-include-export\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r tools\requirements-export.txt
python tools\export_include_onnx.py
```

## Model details and limitations

- This package exports AI4Bharat's **no-CNN INCLUDE-small Transformer** checkpoint, not the large checkpoint. The official repository lists both the small and large pretrained no-CNN Transformer checkpoints. The small variant has 256 hidden units and 2 Transformer layers in the published configuration; it is selected here to reduce on-device model size and work.
- Input tensor: `[1, 169, 134]` float32. Each frame is 25 pose landmarks + 21 first-hand landmarks + 21 second-hand landmarks, x/y pairs.
- Preprocessing follows the repository's evaluation shape: interpolate missing landmark coordinates over time, scale x by 1920 and y by 1080, and zero-pad to 169 frames.
- INCLUDE recognises **isolated ISL word classes**. It does not translate continuous signing, sentence grammar, or arbitrary conversations. It does not cover ASL or BSL.
- The current browser uses MediaPipe Tasks Pose/Hand Landmarkers. The upstream data was extracted with the legacy MediaPipe Solutions Pose/Hands pipeline. The landmarks have a compatible high-level layout, but this browser port has not been validated against INCLUDE's original video preprocessing or evaluated across signers. Predictions are experimental; do not rely on them for emergency, medical, legal, or other important communication.
- Displayed softmax scores are model scores, not calibrated probabilities of correctness.

## Storage and privacy

The model binary is stored in the browser's IndexedDB, under `bridge-device-models`. Use **Remove downloaded model** to delete that local copy. Clearing browser site data will also remove it. Camera images and extracted landmark sequences are processed in the browser and are not sent to an inference server by Sign mode. The site still downloads static JS/runtime/model assets from the configured website/CDNs.

## Source and attribution

Model structure, checkpoint choice and class map are based on [AI4Bharat/INCLUDE](https://github.com/AI4Bharat/INCLUDE). The repository is MIT-licensed; its license notice is in `tools/AI4BHARAT_LICENSE.txt`. The official repository's `pretrained_links.json` lists the INCLUDE-small no-CNN Transformer checkpoint used by the exporter. Please cite the INCLUDE paper as described in the upstream repository. Review upstream dataset/checkpoint terms before commercial use or redistribution.

### Checkpoint loading compatibility

The exporter keeps PyTorch's restricted `weights_only=True` checkpoint loader.
It explicitly allowlists only NumPy's scalar constructor because the official
INCLUDE checkpoint stores a NumPy scalar in its metadata. It does not switch to
unrestricted pickle loading (`weights_only=False`). If a different unsupported
checkpoint global is reported, stop and review the checkpoint provenance rather
than disabling the safety restriction blindly.

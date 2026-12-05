# Bridge · AI4Bharat INCLUDE inference service

This small FastAPI service loads the official AI4Bharat INCLUDE no-CNN Transformer checkpoint and predicts among its **263 isolated ISL word classes**.

It accepts landmark coordinates extracted in the browser by Bridge. It does not receive camera images or video.

## Local test on Windows

Install Python 3.11, then open a terminal in this `include_service` folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The first start downloads `include_no_cnn_transformer_large.pth` from the public checkpoint URL referenced by the official AI4Bharat repository. The model checkpoint is a large download and needs an internet connection. Check `http://localhost:8000/health`; it must say `"ready": true` before Bridge can connect. If the checkpoint host or link is unavailable, the health response reports the download/load error.

To serve the Bridge site locally for camera testing, open a second terminal in the project root (the folder containing `index.html` and `api/`) and run:

```powershell
py -m http.server 8080
```

Visit `http://localhost:8080`, open Sign, enter `http://localhost:8000` in the INCLUDE service URL, and press **Connect**. Both local origins are HTTP on localhost, which browsers treat as secure contexts for camera access.

## Deploying the service separately

This Python/PyTorch service is separate from the existing Vercel project. Do not put it inside Vercel's `api/` folder: the model runtime and dependencies are too large for the current lightweight Vercel function setup. For safety, the default CORS allowlist is limited to `http://localhost:8080` and `http://127.0.0.1:8080`. For a separately hosted service, set `ALLOWED_ORIGINS` to the exact Bridge website origin (for example, your Vercel URL), then enter the service's HTTPS base URL in Bridge. A hosted service may have compute quotas, sleep, queues, or charges; a free, unlimited, always-on host is not guaranteed.

## API

- `GET /health` returns model readiness.
- `POST /predict` accepts `{ "frames": [[...134 values...], ...] }` with 12–169 frames. Missing landmark coordinates are JSON `null`.
- The API responds with the top three labels and raw softmax scores. These scores are **not calibrated probabilities**.

## Feature layout

Every frame contains 134 values in this order: first 25 pose landmarks (x,y), then 21 hand1 landmarks (x,y), then 21 hand2 landmarks (x,y). When both hands are detected, this preserves MediaPipe detection order; when only one is detected, wrist proximity assigns it to the matching slot. Coordinates are normalized to the image dimensions. The API reproduces the reference evaluation scaling (x × 1920, y × 1080), interpolates missing coordinates, and pads to 169 frames.

The browser currently uses MediaPipe Tasks Pose Landmarker and Hand Landmarker. INCLUDE's published data generation code uses MediaPipe Solutions Hands and upper-body Pose. Their landmark topology is aligned for this input layout, but this port is **not yet validated** against the original preprocessing/runtime. Real-camera testing and evaluation on representative signers are required before relying on predictions.

## Privacy and safety

For this feature, Bridge processes the camera locally and sends only the 134-value landmark vectors to the configured inference service. Landmark sequences can still be biometric information; when using a remote service, they leave the device. Use a service you control and configure allowed origins. Do not rely on predictions for emergency, medical, legal, or other important communication; confirm with the signer or a qualified interpreter.

## Source and attribution

Model architecture, label mapping, checkpoint URL, feature layout and evaluation settings are based on [AI4Bharat/INCLUDE](https://github.com/AI4Bharat/INCLUDE). The upstream repository is MIT-licensed; its license text is included as `AI4BHARAT_LICENSE.txt`. Please cite the INCLUDE paper as noted in the upstream repository. Dataset and checkpoint terms should be checked before commercial use or redistribution.

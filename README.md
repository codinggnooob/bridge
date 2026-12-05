# Bridge — AI4Bharat INCLUDE integration (experimental)

This package extends the previous Bridge Sign landmark tracker with an integration for the **AI4Bharat INCLUDE 263-class isolated Indian Sign Language recognizer**.

## What changed

- Adds MediaPipe Pose Landmarker alongside the existing Hand Landmarker.
- Builds each INCLUDE frame using 25 upper-body pose points + 21 hand1 points + 21 hand2 points = 134 normalized x/y values. It follows the upstream hand ordering: first detected hand, then second detected hand; when only one hand is detected, wrist proximity assigns it to the appropriate hand slot.
- Captures up to 169 video frames for one isolated sign; the clip duration depends on camera and device frame rate.
- Sends only landmark coordinates to a separately run Python inference service; it does not upload camera video.
- Shows the top three candidate labels from the pretrained INCLUDE Transformer.
- Keeps the prior personal-example matcher as an optional, collapsible experiment.
- Includes `include_service/`, a FastAPI server that downloads the official 263-class checkpoint at first start and runs inference.

## Try locally first (no hosted API bill)

1. Follow `include_service/README.md` to install Python 3.11 dependencies and start the inference service on `http://localhost:8000`.
2. In another terminal, from this project root, run `py -m http.server 8080`.
3. Open `http://localhost:8080` in Chrome or Edge.
4. Open Sign, press **Start sign tracking**, type `http://localhost:8000` into the INCLUDE service URL, and press **Connect**.
5. When it reports the model is ready, press **Start ISL sign capture**, perform one isolated sign, then press **Stop and recognise**.

The first service start downloads the checkpoint; allow time for the download. Check `/health` before connecting. If the official checkpoint URL is unavailable, the service will report that error and predictions will not run.

## Deploy to GitHub/Vercel

Upload the contents of this folder to the existing GitHub repository, preserving `api/ask.js` in the `api` folder. Vercel continues to host the website and the existing Cloudflare vision route. The Python model service is separate and must run on a Python host. For a published Bridge HTTPS site, configure an HTTPS base URL for that service and restrict its `ALLOWED_ORIGINS` setting to the website origin.

A free, unlimited, always-on Python inference service is not guaranteed. Hugging Face's current ZeroGPU free usage has a daily quota, while other compute hosts may sleep, limit traffic, or charge. Local inference service on your own computer is the no-hosting-cost way to test first.

## Model scope and limitations

INCLUDE is an **isolated-word** recognition dataset/model, not continuous sentence translation. It does not produce ISL grammar or interpret arbitrary conversations. The 263 labels are the upstream vocabulary. Raw softmax scores are displayed as model scores, not probabilities of correctness. This integration is a port of the input pipeline to browser MediaPipe Tasks; although it uses the same 25+21+21 landmark layout and coordinate scaling as the paper implementation, it has not been validated against the upstream legacy MediaPipe Solutions extraction. Do not depend on output for important communication.

## Privacy

The browser extracts landmarks locally. Only coordinate sequences are sent to the configured INCLUDE inference service. These are still potentially biometric data. Remote service use sends these coordinates off-device. Use a service you control, restrict CORS origins, and do not expose a public model server without access controls/rate limits.

See `include_service/README.md` for the API and exact input schema. AI4Bharat's MIT license notice is included in the service folder.

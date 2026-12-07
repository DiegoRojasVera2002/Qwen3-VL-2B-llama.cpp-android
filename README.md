# PathsAI Vision: an on-device visual assistant for blind people

A phone camera, a 2B-parameter vision-language model running **locally** through llama.cpp, and a
voice that describes the surroundings in Spanish. No cloud, no PC required: the whole loop runs on
an Android phone (tested on a Galaxy S25 Ultra via Termux) or on a laptop GPU.

Part of **PathsAI**, an assistive-navigation project built at Universidad Nacional de Ingeniería
for the **Huawei ICT Competition 2025–2026 (Innovation Track)**.

![PathsAI Vision demo](./demo.png)

![llama.cpp](https://img.shields.io/badge/llama.cpp-GGUF-000000)
![Qwen3-VL](https://img.shields.io/badge/model-Qwen3--VL--2B-6E57F7)
![Android](https://img.shields.io/badge/Android-Termux-3DDC84?logo=android&logoColor=white)
![PWA](https://img.shields.io/badge/PWA-offline--ready-5A0FC8)

## How it works

```
Camera (phone or webcam)
      │  JPEG frame every ~3 s
      ▼
llama-server  ·  Qwen3-VL-2B (GGUF, Q4)  ·  OpenAI-compatible /v1/chat/completions
      │  short description in Spanish
      ▼
Web PWA (Chrome TTS)   or   paths_ai_termux.py (termux-tts-speak)
      │
      ▼
Spoken guidance: "Door on your right, two meters ahead."
```

## Choosing the model

I tested four small VLMs. The deciding factor was not benchmark scores but **whether the model
answers in Spanish** for Spanish-speaking users.

| Model | Params | Spanish | Verdict |
|---|---|---|---|
| SmolVLM-500M | 0.5B | ❌ English only | Fast, but answers in English even with Spanish prompts |
| Qwen2-VL-2B | 2B | ✅ | Good, needs a separate mmproj |
| **Qwen3-VL-2B** | 2B | ✅ | **Chosen: best quality that still fits on a phone** |
| Qwen2.5-VL-3B | 3B | ✅ | Better, but too heavy for real-time on mobile |

## What's in the repo

| File | What it does |
|---|---|
| `index.html`, `camera.html`, `sw.js`, `manifest.json` | Installable PWA: captures camera frames, calls the model, speaks the answer |
| `paths_ai_termux.py` | Android-only loop with Termux:API (camera, native TTS, wake-lock), no OpenCV needed |
| `paths_ai_mvp.py` | Desktop loop: OpenCV webcam + pyttsx3 |
| `yolo_server.py` | FastAPI endpoint with YOLO11-seg for obstacle segmentation overlays |
| `DEPLOYMENT.md` | Step-by-step setup for a CUDA laptop and for Android/Termux (Spanish) |
| `docs/SMOLVLM-TECHNICAL-NOTES.es.md` | Deep dive: VLM architecture, GGUF quantization, latency budget (Spanish) |

## Run it

**Laptop with GPU**

```bash
# 1. Start the model server (llama.cpp built with CUDA)
llama-server --hf-repo Qwen/Qwen3-VL-2B-Instruct-GGUF \
  --hf-file Qwen3VL-2B-Instruct-Q4_K_M.gguf \
  --mmproj-url https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-2B-Instruct-F16.gguf \
  --port 8080 -ngl 99 --ctx-size 4096

# 2. Serve the PWA and open http://localhost:3000
python3 -m http.server 3000
```

**Android (Termux), fully on-device**

```bash
pkg install python termux-api
# build llama.cpp in Termux, start llama-server with the same flags (no -ngl), then:
python paths_ai_termux.py --interval 3 --url http://localhost:8080
```

Full instructions, including CUDA setup on Fedora, are in [DEPLOYMENT.md](./DEPLOYMENT.md).

## What I learned

- Small VLMs are good enough for scene descriptions on a phone. **Latency (1.5–3 s per frame on CPU)
  is the bottleneck**, so the loop sends a frame every few seconds instead of streaming video.
- Quantized GGUF models plus llama.cpp's OpenAI-compatible server let the same frontend talk to a laptop
  GPU or to the phone itself without code changes.
- For accessibility products, language support is a hard requirement, not a nice-to-have.

## Stack

llama.cpp · Qwen3-VL-2B (GGUF) · Python · FastAPI · Ultralytics YOLO11 · OpenCV · Termux:API ·
vanilla JS PWA · Web Speech API

---

Built by [Diego Rojas](https://github.com/DiegoRojasVera2002) · Public domain (see LICENSE)

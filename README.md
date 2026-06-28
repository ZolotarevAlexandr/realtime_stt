# Real-Time STT Service

A local, edge-ready Speech-to-Text standalone Python service that supports dynamic model swapping within an 8 GB VRAM budget.

## Features

- **Live Partial Transcription**: Sees text appearing as you speak using a sliding-window buffer.
- **Multiple Engines**:
  - `whisper_turbo` (Whisper large-v3-turbo via faster-whisper)
  - `whisper_small` (Whisper small multilingual via faster-whisper)
  - `qwen3_asr` (Qwen3-ASR-0.6B via qwen-asr)
- **VAD (Voice Activity Detection)**: Uses Silero VAD to segment audio and reduce GPU load.
- **WebSocket Streaming**: Stream 16kHz mono 16-bit PCM audio chunks in real-time.

## Setup

### Local Setup

The portable startup path only needs Python 3.12 or 3.13 with pip available. It installs the CPU/macOS-friendly dependency set and starts with the smaller Whisper model from `settings.example.yaml`.

```bash
./run-local.sh
```

The script creates or reuses `.venv`, installs the project dependencies from `pyproject.toml`, creates `settings.yaml` from `settings.example.yaml` if needed, and starts the server.

On Linux with an NVIDIA GPU and CUDA-ready Python packages, use:

```bash
./run-local-gpu.sh
```

This installs the optional `gpu` dependency set, including `qwen-asr`.

### Using Docker

The default Docker setup runs without GPU passthrough and works on macOS or CPU-only Linux:

```bash
docker compose up --build
```

On Linux with an NVIDIA GPU, install NVIDIA Container Toolkit first, then use the GPU override:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

The `qwen3_asr` engine currently requires CUDA. Use one of the Whisper models for CPU/macOS runs.

### Manual Local Setup (Requires Python 3.12 or 3.13, CUDA)

This project uses `uv` for dependency management.

1. Install system dependencies (Linux):
   ```bash
   sudo apt-get install portaudio19-dev
   ```
2. Install dependencies:
   ```bash
   uv sync
   ```
   *(To use the test client with a microphone, you must install `portaudio19-dev` before syncing so `pyaudio` can be installed. Otherwise, you can test using WAV files).*
3. Create the configuration file:
   ```bash
   cp settings.example.yaml settings.yaml
   ```

## Usage

1. **Start the Server:**
   ```bash
   uv run python -m src
   ```

2. **Test Client:**
   ```bash
   # Test with a WAV file (no PyAudio needed)
   uv run python -m tests.tester --file test.wav --model whisper_turbo --language en
   uv run python -m tests.tester --file test.wav --model whisper_small --language auto

   # Test with live microphone (requires PyAudio)
   uv run python -m tests.tester --model whisper_turbo --language en
   ```

## API Endpoints

- `GET /status`: Returns currently loaded model and VRAM usage.
- `POST /model/select`: Switch models dynamically.
  ```json
  {
    "model_name": "whisper_small",
    "language": "auto"
  }
  ```
- `WS /ws/stream`: WebSocket endpoint for binary audio chunks.

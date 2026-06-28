import gc
import ctypes
import torch
import numpy as np
from typing import List
from faster_whisper import WhisperModel

from src.engines.base import STTEngine, TranscriptionSegment, EngineInfo


def _cuda_runtime_available() -> bool:
    if not torch.cuda.is_available():
        return False

    try:
        ctypes.CDLL("libcublas.so.12")
    except OSError as e:
        print("Falling back to CPU for Whisper.")
        return False

    print("Running model on GPU")
    return True


class WhisperEngine(STTEngine):
    engine_name = "whisper_turbo"
    model_name = "large-v3-turbo"
    vram_estimate_mb = 6000

    def __init__(self):
        self.model = None
        self._language = "en"
        self._loaded = False
        self._device = "cpu"
        self._compute_type = "int8"

    def load(self, language: str) -> None:
        self._language = language
        if _cuda_runtime_available():
            self._device = "cuda"
            self._compute_type = "float16"
        else:
            self._device = "cpu"
            self._compute_type = "int8"

        print(f"Loading {self.engine_name} ({self.model_name}) on {self._device} ({self._compute_type})...")
        self.model = WhisperModel(self.model_name, device=self._device, compute_type=self._compute_type)
        self._loaded = True

    def transcribe(self, audio: np.ndarray) -> List[TranscriptionSegment]:
        if not self._loaded or self.model is None:
            raise RuntimeError("Whisper model is not loaded.")
        
        from src.config import settings
        
        lang_code = None if self._language == "auto" else self._language
        
        # We pass initial_prompt only for the first segment (or if we don't track history)
        # For simplicity, we pass it every time as context since we chunk by silence.
        
        segments, info = self.model.transcribe(
            audio,
            language=lang_code,
            beam_size=1,  # greedy decoding for low latency
            vad_filter=False,  # we handle VAD externally
            without_timestamps=False,
            initial_prompt=settings.whisper_initial_prompt,
        )

        results = []
        for segment in segments:
            results.append(TranscriptionSegment(
                text=segment.text,
                start=segment.start,
                end=segment.end,
                is_final=False,  # Set properly by the caller based on context
                language=info.language,
            ))
        return results

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_info(self) -> EngineInfo:
        return EngineInfo(
            name=self.engine_name,
            loaded=self._loaded,
            vram_estimate_mb=self.vram_estimate_mb,
            supported_languages=["en", "ru", "fr", "de", "es", "zh", "it", "ja", "ko"],  # Not exhaustive
        )


class WhisperSmallEngine(WhisperEngine):
    engine_name = "whisper_small"
    model_name = "small"
    vram_estimate_mb = 2000

import gc
import torch
import numpy as np
from typing import List

from src.engines.base import STTEngine, TranscriptionSegment, EngineInfo


class Qwen3ASREngine(STTEngine):
    def __init__(self):
        self.model = None
        self._language = "en"
        self._loaded = False

        # Map simple ISO codes to full language names required by Qwen3-ASR
        self._lang_map = {
            "en": "English",
            "ru": "Russian",
            "fr": "French",
            "de": "German",
            "es": "Spanish",
            "zh": "Chinese",
            "it": "Italian",
            "ja": "Japanese",
            "ko": "Korean",
        }

    def load(self, language: str) -> None:
        # Resolve language name
        self._language = language

        from qwen_asr import Qwen3ASRModel

        # Load Qwen3-ASR-0.6B
        self.model = Qwen3ASRModel.from_pretrained(
            "Qwen/Qwen3-ASR-0.6B",
            dtype=torch.bfloat16,
            device_map="cuda:0",
            max_new_tokens=256,
            max_inference_batch_size=1,  # single client MVP
        )
        self._loaded = True

    def transcribe(self, audio: np.ndarray, is_final: bool = False) -> List[TranscriptionSegment]:
        if not self._loaded or self.model is None:
            raise RuntimeError("Qwen3-ASR model is not loaded.")
            
        full_lang_name = None
        if self._language != "auto":
            full_lang_name = self._lang_map.get(self._language, "English")
        
        # Transcribe expects audio tuple: (audio_array, sample_rate)
        results = self.model.transcribe(
            audio=(audio, 16000),
            language=full_lang_name,
            return_time_stamps=False, # We don't load ForcedAligner for MVP partials
        )

        # Results is a list of TranscriptionResult objects
        # Because we passed a single audio input, we get a list of 1 element
        if not results:
            return []

        res = results[0]

        # Since we don't have word-level timestamps without the Aligner, we just return one segment
        return [TranscriptionSegment(
            text=res.text,
            start=0.0,
            end=len(audio) / 16000.0,
            is_final=False,
            language=res.language,
        )]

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
            name="qwen3_asr",
            loaded=self._loaded,
            vram_estimate_mb=2000,
            supported_languages=list(self._lang_map.keys()),
        )

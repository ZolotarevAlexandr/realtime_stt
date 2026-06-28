from src.engines.whisper_engine import WhisperEngine, WhisperSmallEngine
from src.engines.qwen3_asr_engine import Qwen3ASREngine

ENGINE_REGISTRY = {
    "whisper_turbo": WhisperEngine,
    "whisper_small": WhisperSmallEngine,
    "qwen3_asr": Qwen3ASREngine,
}

"""
Gemini-based inference for contextual ads: frame sampling + audio chunking.

Public API is stable: ``from utils.inference import GeminiInfer, GeminiAudioInfer``.
"""

from .gemini_audio import GeminiAudioInfer
from .gemini_frames import GeminiInfer, Infer, extract_frames_as_bytes
from .logging_utils import log, log_queue, log_worker, restore_terminal

__all__ = [
    "Infer",
    "GeminiInfer",
    "GeminiAudioInfer",
    "extract_frames_as_bytes",
    "log",
    "log_queue",
    "log_worker",
    "restore_terminal",
]

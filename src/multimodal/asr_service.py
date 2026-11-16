"""Vietnamese Automatic Speech Recognition (ASR) service powered by PhoWhisper."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any, Literal, Optional, Tuple, Union

import numpy as np
import soundfile as sf
from loguru import logger

from src.config import Settings, get_settings


class VietnameseASRService:
    """Production-grade Vietnamese ASR service wrapping VinAI's PhoWhisper model.

    Supports Hugging Face transformers pipeline and faster-whisper backend,
    providing audio decoding, automatic resampling to 16kHz mono, and real-time factor (RTF) metrics.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        backend: Literal["transformers", "faster-whisper"] = "transformers",
    ) -> None:
        """Initialize Vietnamese speech recognition pipeline.

        Args:
            settings: Project Settings instance.
            model_name: Model identifier (defaults to settings.asr_model_name: vinai/PhoWhisper-small).
            device: Target hardware device ('cuda', 'cpu', or None for auto-detection).
            backend: Engine backend ('transformers' or 'faster-whisper').
        """
        self.settings = settings or get_settings()
        self.model_name = model_name or self.settings.asr_model_name
        self.backend = backend
        self.target_sampling_rate = 16000

        # Hardware acceleration detection
        import torch

        cuda_available = torch.cuda.is_available()
        requested_device = device or self.settings.asr_device

        if requested_device == "cuda" and cuda_available:
            self.device = "cuda"
            self.torch_dtype = torch.float16
        else:
            self.device = "cpu"
            self.torch_dtype = torch.float32
            if requested_device == "cuda" and not cuda_available:
                logger.warning("CUDA requested for ASR but unavailable. Falling back to CPU.")

        logger.info(
            f"Initializing VietnameseASRService (Model: '{self.model_name}', "
            f"Device: '{self.device}', Backend: '{self.backend}')"
        )

        self._pipeline: Optional[Any] = None
        self._faster_model: Optional[Any] = None
        self._load_model()

    def _load_model(self) -> None:
        """Load PhoWhisper model into memory."""
        t0 = time.perf_counter()
        if self.backend == "faster-whisper":
            try:
                from faster_whisper import WhisperModel

                compute_type = "float16" if self.device == "cuda" else "int8"
                logger.info(f"Loading faster-whisper model '{self.model_name}' on {self.device} ({compute_type})...")
                self._faster_model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=compute_type,
                )
                logger.info(f"faster-whisper model loaded in {(time.perf_counter() - t0):.2f}s")
                return
            except Exception as exc:
                logger.warning(
                    f"Failed to load faster-whisper ({exc}). "
                    f"Falling back to Hugging Face transformers pipeline..."
                )
                self.backend = "transformers"

        # Hugging Face transformers pipeline
        from transformers import pipeline

        try:
            logger.info(f"Loading transformers ASR pipeline for '{self.model_name}' on {self.device}...")
            self._pipeline = pipeline(
                "automatic-speech-recognition",
                model=self.model_name,
                device=self.device,
                dtype=self.torch_dtype,
            )
            logger.info(f"PhoWhisper ASR pipeline loaded successfully in {(time.perf_counter() - t0):.2f}s")
        except Exception as exc:
            logger.error(f"Critical error loading ASR model '{self.model_name}': {exc}")
            raise RuntimeError(f"Unable to initialize PhoWhisper ASR pipeline: {exc}") from exc

    def _decode_audio_waveform(
        self,
        audio_input: Union[bytes, str, Path, io.BytesIO],
    ) -> Tuple[np.ndarray, float]:
        """Decode audio data from bytes or file path into 16kHz mono float32 numpy array.

        Returns:
            Tuple[np.ndarray, float]: (waveform_16k_mono, duration_seconds)
        """
        # Resolve audio buffer / path
        if isinstance(audio_input, (str, Path)):
            audio_path = Path(audio_input)
            if not audio_path.is_file():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            raw_data, sr = sf.read(str(audio_path), dtype="float32")
        elif isinstance(audio_input, io.BytesIO):
            audio_input.seek(0)
            raw_data, sr = sf.read(audio_input, dtype="float32")
        elif isinstance(audio_input, bytes):
            if len(audio_input) == 0:
                raise ValueError("Provided audio byte buffer is empty (0 bytes).")
            buf = io.BytesIO(audio_input)
            raw_data, sr = sf.read(buf, dtype="float32")
        else:
            raise TypeError(f"Unsupported audio input type: {type(audio_input)}")

        # Convert to standard numpy ndarray
        data: np.ndarray = np.asarray(raw_data, dtype=np.float32)

        # Convert stereo / multichannel to mono
        if data.ndim > 1:
            data = np.mean(data, axis=1)

        # Calculate original duration
        duration_sec = float(len(data)) / float(sr) if sr > 0 else 0.0

        # Resample to 16,000 Hz if necessary
        if sr != self.target_sampling_rate and len(data) > 0:
            import scipy.signal

            num_target_samples = int(len(data) * self.target_sampling_rate / sr)
            resampled = scipy.signal.resample(data, num_target_samples)
            if isinstance(resampled, tuple):
                resampled = resampled[0]
            data = np.asarray(resampled, dtype=np.float32)

        data = np.asarray(data, dtype=np.float32)
        return data, duration_sec

    def transcribe(
        self,
        audio_input: Union[bytes, str, Path, io.BytesIO],
    ) -> dict[str, Any]:
        """Transcribe Vietnamese audio bytes or audio file into text with latency and RTF metrics.

        Args:
            audio_input: Raw audio bytes (WAV/FLAC/OGG), file path, or BytesIO buffer.

        Returns:
            dict containing:
                - text: Transcribed Vietnamese sentence.
                - audio_duration_sec: Length of audio in seconds.
                - inference_time_sec: Latency of model transcription in seconds.
                - rtf: Real-Time Factor (inference_time / audio_duration).
        """
        waveform, duration_sec = self._decode_audio_waveform(audio_input)

        if len(waveform) == 0 or duration_sec <= 0.001:
            logger.warning("Decoded audio waveform is empty or has zero duration.")
            return {
                "text": "",
                "audio_duration_sec": round(duration_sec, 4),
                "inference_time_sec": 0.0,
                "rtf": 0.0,
            }

        t_start = time.perf_counter()

        if self.backend == "faster-whisper" and self._faster_model is not None:
            segments, _ = self._faster_model.transcribe(
                waveform,
                language="vi",
                task="transcribe",
                beam_size=5,
            )
            transcribed_text = " ".join([seg.text.strip() for seg in segments]).strip()
        elif self._pipeline is not None:
            result = self._pipeline(
                {"raw": waveform, "sampling_rate": self.target_sampling_rate},
                generate_kwargs={"task": "transcribe", "language": "vi"},
            )
            transcribed_text = str(result.get("text", "")).strip()
        else:
            raise RuntimeError("ASR pipeline is uninitialized.")

        inference_time_sec = round(time.perf_counter() - t_start, 4)
        rtf = round(inference_time_sec / max(duration_sec, 0.001), 4)

        logger.info(
            f"Vietnamese ASR complete: '{transcribed_text[:50]}...' "
            f"(Duration: {duration_sec:.2f}s, Latency: {inference_time_sec:.3f}s, RTF: {rtf:.3f})"
        )

        return {
            "text": transcribed_text,
            "audio_duration_sec": round(duration_sec, 4),
            "inference_time_sec": inference_time_sec,
            "rtf": rtf,
        }

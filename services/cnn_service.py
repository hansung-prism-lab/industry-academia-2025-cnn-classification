import io
import subprocess
import tempfile
import shutil
import logging
from typing import Optional, Dict, Any

import torch
import numpy as np
import librosa
import soundfile as sf
from librosa.feature import melspectrogram

from src.model import SimpleCNN
from src.config import CNNConfig, default_config
from src.exceptions import (
    AudioLoadError,
    AudioProcessingError,
    ModelNotLoadedError,
    ModelLoadError,
    InferenceError,
    InvalidAudioDataError,
    FFmpegNotFoundError
)
from src.utils import log_return

logger = logging.getLogger(__name__)


class CNNService:
    """CNN 기반 음성 질환 분류 서비스"""

    ALLOWED_FORMATS = ["wav", "mp3", "m4a", "flac", "ogg"]

    def __init__(self, config: Optional[CNNConfig] = None):

        self.config = config or default_config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[SimpleCNN] = None

        logger.info(f"CNNService 초기화 완료 (device: {self.device})")

    def is_model_loaded(self) -> bool:
        """모델 로드 여부 확인"""
        return self.model is not None

    def load_model(self, ckpt_path: Optional[str] = None) -> None:

        path = ckpt_path or self.config.model.checkpoint_path

        try:
            self.model = SimpleCNN(num_classes=self.config.model.num_classes)
            state = torch.load(path, map_location=self.device, weights_only=False)

            if "state_dict" in state:
                self.model.load_state_dict(state["state_dict"])
            else:
                self.model.load_state_dict(state)

            self.model.to(self.device).eval()
            logger.info(f"모델 로드 완료: {path}")

        except FileNotFoundError:
            raise ModelLoadError(f"체크포인트 파일을 찾을 수 없습니다", path=path)
        except Exception as e:
            raise ModelLoadError("모델 로드 중 오류 발생", path=path, cause=e)

    def _convert_m4a_to_wav(self, audio_bytes: bytes) -> bytes:

        if shutil.which("ffmpeg") is None:
            raise FFmpegNotFoundError()

        try:
            proc = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", "pipe:0", "-ac", "1", "-ar", str(self.config.audio.sample_rate),
                    "-f", "wav", "pipe:1"
                ],
                input=audio_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True
            )
            return proc.stdout
        except subprocess.CalledProcessError as e:
            raise AudioProcessingError("FFmpeg 변환 실패", cause=e)

    def _load_audio(self, audio_bytes: bytes, ext: Optional[str]) -> tuple[np.ndarray, int]:

        ext = (ext or "").lower().lstrip(".")
        bio = io.BytesIO(audio_bytes)

        # soundfile로 먼저 시도
        try:
            bio.seek(0)
            y, sr = sf.read(bio, dtype="float32", always_2d=False)
            if isinstance(y, list):
                y = np.asarray(y, dtype=np.float32)
            if y.ndim == 2:
                y = y.mean(axis=1)
            return np.asarray(y, dtype=np.float32), int(sr)
        except Exception as sf_error:
            logger.debug(f"soundfile 로드 실패, librosa 시도: {sf_error}")

        # librosa로 시도
        suffix = f".{ext}" if ext else ".tmp"
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
                tmp.write(audio_bytes)
                tmp.flush()
                y, sr = librosa.load(tmp.name, sr=None, mono=True)
                if isinstance(y, list):
                    y = np.asarray(y, dtype=np.float32)
                return np.asarray(y, dtype=np.float32), int(sr)
        except Exception as e:
            raise AudioLoadError(f"오디오 로드 실패 (format: {ext})")

    def _to_mel_spectrogram(self, y: np.ndarray, sr_in: int) -> np.ndarray:

        y = np.asarray(y, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=-1).astype(np.float32, copy=False)

        if y.size == 0 or not np.isfinite(y).all():
            raise InvalidAudioDataError("빈 오디오이거나 유효하지 않은 값을 포함합니다")

        # 리샘플링
        target_sr = self.config.audio.sample_rate
        if sr_in != target_sr:
            y = librosa.resample(y, orig_sr=sr_in, target_sr=target_sr, res_type="kaiser_best")

        # Mel-spectrogram 생성
        mel = melspectrogram(
            y=y,
            sr=target_sr,
            n_fft=self.config.audio.n_fft,
            hop_length=256,
            n_mels=self.config.audio.n_mels,
            power=2.0
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)

        return mel_db

    def _pad_or_trim(self, mel: np.ndarray) -> np.ndarray:

        target_frames = self.config.audio.target_frames
        T = mel.shape[1]

        if T < target_frames:
            mel = np.pad(mel, ((0, 0), (0, target_frames - T)), mode="constant")
        elif T > target_frames:
            mel = mel[:, :target_frames]

        return mel

    def _normalize(self, mel: np.ndarray) -> np.ndarray:

        mel = np.nan_to_num(mel, nan=0.0, posinf=0.0, neginf=0.0)
        mn, mx = float(np.min(mel)), float(np.max(mel))

        if mx - mn < 1e-6:
            return np.zeros_like(mel, dtype=np.float32)

        return ((mel - mn) / (mx - mn)).astype(np.float32)

    @log_return("CNNService.infer", truncate=2000)
    def infer(self, audio_bytes: bytes, ext: Optional[str] = None) -> Dict[str, Any]:

        if not self.is_model_loaded():
            raise ModelNotLoadedError()

        try:
            y, sr_in = self._load_audio(audio_bytes, ext)

            mel = self._to_mel_spectrogram(y, sr_in)

            mel = self._pad_or_trim(mel)
            mel = self._normalize(mel)

            x = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).float().to(self.device)

            with torch.no_grad():
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

            sorted_idx = np.argsort(probs)[::-1]
            idx = sorted_idx[1] if sorted_idx[0] == 0 else sorted_idx[0]

            filtered_probs = {
                self.config.model.class_names[i]: round(float(probs[i]), 4)
                for i in range(len(self.config.model.class_names))
                if i != 0
            }

            return {
                "code": int(idx),
                "label": self.config.model.class_names[idx],
                "confidence": round(float(probs[idx]), 4),
                "probs": filtered_probs
            }

        except (AudioLoadError, InvalidAudioDataError, ModelNotLoadedError):
            raise
        except Exception as e:
            raise InferenceError("추론 중 예상치 못한 오류 발생", cause=e)

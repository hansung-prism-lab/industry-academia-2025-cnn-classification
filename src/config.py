from dataclasses import dataclass, field
from typing import List, Optional
import os


@dataclass
class AudioConfig:
    """오디오 처리 관련 설정"""
    sample_rate: int = 16000
    n_mels: int = 64
    n_fft: int = 1024
    hop_length: int = 512
    target_frames: int = 64
    fmin: int = 0
    fmax: Optional[int] = None


@dataclass
class ModelConfig:
    """모델 관련 설정"""
    num_classes: int = 4
    dropout: float = 0.3
    class_names: List[str] = field(default_factory=lambda: [
        "normal",
        "stroke",
        "brain_injury",
        "cerebral_palsy"
    ])
    checkpoint_path: str = "checkpoints/cnn_model.pth"


@dataclass
class TrainingConfig:
    """학습 관련 설정"""
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3
    test_size: float = 0.2
    random_seed: int = 42
    img_size: int = 224
    num_spec_per_class: Optional[int] = 2000


@dataclass
class CNNConfig:
    """CNN 분류기 전체 설정"""
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_env(cls) -> "CNNConfig":
        """환경변수에서 설정 로드"""
        config = cls()

        if os.getenv("CNN_SAMPLE_RATE"):
            config.audio.sample_rate = int(os.getenv("CNN_SAMPLE_RATE"))
        if os.getenv("CNN_N_MELS"):
            config.audio.n_mels = int(os.getenv("CNN_N_MELS"))
        if os.getenv("CNN_CHECKPOINT_PATH"):
            config.model.checkpoint_path = os.getenv("CNN_CHECKPOINT_PATH")
        if os.getenv("CNN_EPOCHS"):
            config.training.epochs = int(os.getenv("CNN_EPOCHS"))
        if os.getenv("CNN_BATCH_SIZE"):
            config.training.batch_size = int(os.getenv("CNN_BATCH_SIZE"))
        if os.getenv("CNN_LEARNING_RATE"):
            config.training.learning_rate = float(os.getenv("CNN_LEARNING_RATE"))

        return config


# 기본 설정 인스턴스
default_config = CNNConfig()

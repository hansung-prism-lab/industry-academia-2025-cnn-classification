#train.py
"""CNN 모델 학습 스크립트

Usage:
    python train.py --epochs 10 --batch_size 32 --lr 1e-3
"""
import argparse
import os
import logging

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data import split_dataset, build_mel_dataset, ImageDataset
from src.model import SimpleCNN
from src.training import Trainer
from src.config import CNNConfig
from src.path import SAVE_PATH

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """명령줄 인자 파싱"""
    parser = argparse.ArgumentParser(description="CNN Training Script")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--sr", type=int, default=16000, help="Sample rate for audio preprocessing")
    parser.add_argument("--num_spec", type=int, default=2000, help="Max spectrograms per class to extract")
    parser.add_argument("--img_size", type=int, default=224, help="Image size (square)")
    parser.add_argument("--early_stopping", type=int, default=None, help="Early stopping patience")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"사용 디바이스: {device}")

    # 설정 로드 및 CLI 인자로 오버라이드
    config = CNNConfig()
    config.training.epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    config.audio.sample_rate = args.sr
    config.training.num_spec_per_class = args.num_spec
    config.training.img_size = args.img_size

    # 저장 경로 생성
    os.makedirs(SAVE_PATH, exist_ok=True)

    # Mel-spectrogram 데이터셋 생성
    logger.info("Mel-spectrogram 데이터셋 생성 중...")
    counts = build_mel_dataset(
        sr=config.audio.sample_rate,
        num_spec_per_class=config.training.num_spec_per_class,
        overwrite=False
    )
    logger.info(f"데이터셋 생성 완료: {counts}")

    # 데이터 분할
    train_set, test_set, class_to_idx = split_dataset()
    num_classes = len(class_to_idx)
    logger.info(f"클래스 수: {num_classes}, 클래스 매핑: {class_to_idx}")
    logger.info(f"학습 데이터: {len(train_set)}개, 테스트 데이터: {len(test_set)}개")

    # 데이터 변환
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((config.training.img_size, config.training.img_size)),
        transforms.ToTensor(),
    ])

    # 데이터로더 생성
    train_loader = DataLoader(
        ImageDataset(train_set, transform),
        batch_size=config.training.batch_size,
        shuffle=True
    )
    test_loader = DataLoader(
        ImageDataset(test_set, transform),
        batch_size=config.training.batch_size,
        shuffle=False
    )

    # 모델 생성
    model = SimpleCNN(num_classes=num_classes)
    logger.info(f"모델 생성 완료: SimpleCNN (num_classes={num_classes})")

    # Trainer를 사용한 학습
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        learning_rate=config.training.learning_rate
    )

    save_file = os.path.join(SAVE_PATH, "cnn_model.pth")
    logger.info(f"학습 시작 (epochs={config.training.epochs})")

    results = trainer.train(
        epochs=config.training.epochs,
        save_path=save_file,
        early_stopping_patience=args.early_stopping
    )

    logger.info(f"학습 완료!")
    logger.info(f"  - 최종 학습 정확도: {results['final_train_acc']:.4f}")
    logger.info(f"  - 최종 테스트 정확도: {results['final_test_acc']:.4f}")
    logger.info(f"  - 최고 테스트 정확도: {results['best_test_acc']:.4f}")
    logger.info(f"  - 학습 에폭 수: {results['epochs_trained']}")
    logger.info(f"모델 저장 위치: {os.path.abspath(save_file)}")


if __name__ == "__main__":
    main()

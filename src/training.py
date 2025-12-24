import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple, Callable, Optional
import logging

logger = logging.getLogger(__name__)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> Tuple[float, float]:

    model.train()
    total_loss, correct = 0.0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()

    acc = correct / len(loader.dataset)
    avg_loss = total_loss / len(loader)

    return avg_loss, acc


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    """
    모델 평가 수행

    Args:
        model: 평가할 모델
        loader: 평가 데이터 로더
        criterion: 손실 함수
        device: 디바이스

    Returns:
        (평균 손실, 정확도) 튜플
    """
    model.eval()
    total_loss, correct = 0.0, 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()

    acc = correct / len(loader.dataset)
    avg_loss = total_loss / len(loader)

    return avg_loss, acc


class Trainer:
    """CNN 모델 학습기"""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        device: torch.device,
        learning_rate: float = 1e-3,
        criterion: Optional[nn.Module] = None
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        self.train_losses = []
        self.train_accs = []
        self.test_losses = []
        self.test_accs = []

    def train(
        self,
        epochs: int,
        save_path: Optional[str] = None,
        early_stopping_patience: Optional[int] = None,
        callback: Optional[Callable[[int, float, float, float, float], None]] = None
    ) -> dict:

        best_acc = 0.0
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_epoch(
                self.model, self.train_loader, self.criterion,
                self.optimizer, self.device
            )
            test_loss, test_acc = evaluate(
                self.model, self.test_loader, self.criterion, self.device
            )

            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            self.test_losses.append(test_loss)
            self.test_accs.append(test_acc)

            logger.info(
                f"[Epoch {epoch:02d}] "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}"
            )

            if callback:
                callback(epoch, train_loss, train_acc, test_loss, test_acc)

            # 최고 성능 모델 저장
            if test_acc > best_acc:
                best_acc = test_acc
                patience_counter = 0
                if save_path:
                    self._save_checkpoint(save_path, epoch, test_acc)
            else:
                patience_counter += 1

            # 조기 종료
            if early_stopping_patience and patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        return {
            "final_train_loss": self.train_losses[-1],
            "final_train_acc": self.train_accs[-1],
            "final_test_loss": self.test_losses[-1],
            "final_test_acc": self.test_accs[-1],
            "best_test_acc": best_acc,
            "epochs_trained": len(self.train_losses)
        }

    def _save_checkpoint(self, path: str, epoch: int, acc: float):
        """체크포인트 저장"""
        torch.save({
            "epoch": epoch,
            "state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "accuracy": acc
        }, path)
        logger.info(f"Model saved: {path} (acc: {acc:.4f})")

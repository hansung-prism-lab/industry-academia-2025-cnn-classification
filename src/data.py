import numpy as np
import librosa
from PIL import Image
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
try:
    from src import path as PATHS
except ImportError:
    import path as PATHS

def _class_dirs_from_values(parent_dir: Path) -> Dict[str, Path]:
    parent_dir = parent_dir.resolve()
    if not parent_dir.exists():
        return {}

    class_map: Dict[str, Path] = {}
    for k, v in PATHS.__dict__.items():
        if not isinstance(v, str):
            continue
        p = Path(v).resolve()
        if p == parent_dir:  
            continue
        try:
            rel = p.relative_to(parent_dir)
        except Exception:
            continue
        if len(rel.parts) == 1 and p.is_dir():
            class_map[p.name.lower()] = p

    for p in parent_dir.iterdir():
        if p.is_dir() and p.parent == parent_dir:
            class_map[p.name.lower()] = p

    return dict(sorted(class_map.items()))


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def _mel_to_uint8_img(mel_db: np.ndarray) -> np.ndarray:
    m = mel_db
    m_min, m_max = m.min(), m.max()
    if m_max - m_min < 1e-6:
        return np.zeros_like(m, dtype=np.uint8)
    norm = (m - m_min) / (m_max - m_min)
    img = (norm * 255.0).clip(0, 255).astype(np.uint8)
    return img

#--------------------------------------------------------
# Mel-spectrogram extraction and saving
#--------------------------------------------------------
def extract_mel_spectrogram(
    audio_path: str,
    sr: int = 16000,
    n_mels: int = 64,
    n_fft: int = 1024,
    hop_length: int = 512,
    duration: Optional[float] = None,
    fmin: int = 0,
    fmax: Optional[int] = None
) -> np.ndarray:
    y, sr = librosa.load(audio_path, sr=sr, duration=duration)
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, fmin=fmin, fmax=fmax
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db

def build_mel_dataset(
    sr: int = 16000,
    n_mels: int = 64,
    n_fft: int = 1024,
    hop_length: int = 512,
    duration: Optional[float] = None,
    fmin: int = 0,
    fmax: Optional[int] = None,
    num_spec_per_class: Optional[int] = None,
    overwrite: bool = False,
) -> Dict[str, int]:
    audio_root = Path(PATHS.AUDIO_DIR).resolve()
    mel_root = Path(PATHS.MEL_DIR).resolve()

    audio_class_dirs = _class_dirs_from_values(audio_root)
    mel_class_dirs = {cls: mel_root / cls for cls in audio_class_dirs.keys()}
    for d in mel_class_dirs.values():
        _ensure_dir(d)

    created_counts: Dict[str, int] = {cls: 0 for cls in audio_class_dirs.keys()}

    for cls, a_dir in audio_class_dirs.items():
        out_dir = mel_class_dirs[cls]
        produced = 0
        wavs = sorted(a_dir.rglob("*.wav"))
        for w in wavs:
            if num_spec_per_class is not None and produced >= num_spec_per_class:
                break
            parts = w.relative_to(a_dir).with_suffix("").parts
            flat_name = "__".join(parts) + ".png" 
            out_path = out_dir / flat_name       

            if out_path.exists() and not overwrite:
                produced += 1  
                continue
            _ensure_dir(out_path.parent)

            mel_db = extract_mel_spectrogram(
                str(w), sr=sr, n_mels=n_mels, n_fft=n_fft,
                hop_length=hop_length, duration=duration, fmin=fmin, fmax=fmax
            )
            img = _mel_to_uint8_img(mel_db)  
            from PIL import Image
            Image.fromarray(img).save(out_path)
            produced += 1

        created_counts[cls] = produced

    return created_counts

#--------------------------------------------------------
# MEL data collection and splitting
#--------------------------------------------------------
def _collect_mel_samples() -> Tuple[List[Tuple[str, int]], Dict[str, int]]:
    mel_root = Path(PATHS.MEL_DIR).resolve()
    mel_class_dirs = _class_dirs_from_values(mel_root)
    if not mel_class_dirs:
        raise RuntimeError(" ")

    class_to_idx = {name: i for i, name in enumerate(sorted(mel_class_dirs.keys()))}
    samples: List[Tuple[str, int]] = []
    for cls in sorted(mel_class_dirs.keys()):
        for p in mel_class_dirs[cls].rglob("*.png"):
            if p.is_file():
                samples.append((str(p), class_to_idx[cls]))

    if not samples:
        raise RuntimeError(" ")
    return samples, class_to_idx

def split_dataset(
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]], Dict[str, int]]:
    samples, class_to_idx = _collect_mel_samples()
    paths = [p for p, _ in samples]
    labels = [y for _, y in samples]

    train_paths, test_paths, train_labels, test_labels = train_test_split(
        paths, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    train_set = list(zip(train_paths, train_labels))
    test_set = list(zip(test_paths, test_labels))
    return train_set, test_set, class_to_idx


#--------------------------------------------------------
# Mel-spectrogram image dataset
#--------------------------------------------------------
class ImageDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
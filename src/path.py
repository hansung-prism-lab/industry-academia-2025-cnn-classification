#path.ppy
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.getenv("BASE_DIR") or os.getcwd()

DATA_DIR = os.path.join(BASE_DIR, os.getenv("DATA_DIR", "data"))
AUDIO_DIR = os.path.join(DATA_DIR, os.getenv("AUDIO_SUBDIR", "audio_data"))
MEL_DIR = os.path.join(DATA_DIR, os.getenv("MEL_SUBDIR", "mel_spectrogram"))

NORMAL_AUDIO = os.path.join(AUDIO_DIR, "normal")
STROKE_MEL_AUDIO = os.path.join(AUDIO_DIR, "stroke")
BRAIN_INJURY_AUDIO = os.path.join(AUDIO_DIR, "brain_injury")
CEREBRAL_PALSY_AUDIO = os.path.join(AUDIO_DIR, "cerebral_palsy")

NORMAL_MEL = os.path.join(MEL_DIR, "normal")
STROKE_MEL = os.path.join(MEL_DIR, "stroke")
BRAIN_INJURY = os.path.join(MEL_DIR, "brain_injury")
CEREBRAL_PALSY_MEL = os.path.join(MEL_DIR, "cerebral_palsy")

SAVE_PATH = os.path.join(BASE_DIR, os.getenv("CHECKPOINTS_DIR", "checkpoints"))

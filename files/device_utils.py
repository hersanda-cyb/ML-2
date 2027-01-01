"""Pemilihan device dan lokasi dataset, dipakai bersama oleh semua script."""
import os

import torch


def get_device(allow_mps=True):
    """CUDA (NVIDIA) -> MPS (Mac Apple Silicon) -> CPU.

    Faster R-CNN memanggil ini dengan allow_mps=False karena dukungan MPS
    untuk model deteksi belum stabil. Kalau tetap mau mencoba:
        ML_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 python 06_lab1_faster_rcnn.py
    """
    forced = os.environ.get("ML_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def voc_needs_download(root="./data"):
    """True kalau Pascal VOC 2012 belum diekstrak di folder root."""
    return not os.path.isdir(os.path.join(root, "VOCdevkit", "VOC2012", "JPEGImages"))

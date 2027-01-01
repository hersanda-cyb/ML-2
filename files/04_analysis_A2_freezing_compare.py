"""
TUGAS ANALISIS A2 - Linear Probing vs Full Fine-tuning
Modul 2: Object Detection, Segmentation, dan Transfer Learning

Jalankan: python 04_analysis_A2_freezing_compare.py
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import VOCDetection
from torch.utils.data import DataLoader, random_split, Subset
import matplotlib.pyplot as plt
from collections import defaultdict
import time

from device_utils import get_device, voc_needs_download

# ============================================================
# KONFIGURASI GLOBAL
# ============================================================
DEVICE = get_device()
NUM_CLASSES = 20
BATCH_SIZE = 32
EPOCHS = 8
LR_HEAD = 1e-3
LR_FINETUNE = 1e-4
IMG_SIZE = 224
SUBSET_SIZE = 1000
SEED = 42

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]
CLASS2IDX = {c: i for i, c in enumerate(VOC_CLASSES)}

# ============================================================
# DATASET CLASS & HELPER FUNCTIONS
# ============================================================
class VOCMultiLabel(torch.utils.data.Dataset):
    def __init__(self, root, year="2012", image_set="train", download=True, transform=None):
        self.base = VOCDetection(root=root, year=year, image_set=image_set, download=download)
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, target = self.base[idx]
        if self.transform:
            img = self.transform(img)
        label = torch.zeros(NUM_CLASSES)
        objects = target["annotation"].get("object", [])
        if isinstance(objects, dict):
            objects = [objects]
        for obj in objects:
            name = obj["name"]
            if name in CLASS2IDX:
                label[CLASS2IDX[name]] = 1.0
        return img, label

def compute_accuracy(logits, labels, threshold=0.5):
    preds = (torch.sigmoid(logits) >= threshold).float()
    # Exact match: semua label dalam satu gambar harus benar
    correct = (preds == labels).all(dim=1).sum().item()
    return correct / labels.size(0)

def train_one_epoch(model, loader, criterion, optimizer, device, frozen=False):
    # Kalau backbone di-freeze, pakai mode eval supaya statistik BatchNorm ikut beku.
    # Tanpa ini backbone tetap berubah walaupun requires_grad=False.
    model.train(not frozen)
    total_loss, total_acc, n = 0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        bs = imgs.size(0)
        total_loss += loss.item() * bs
        total_acc += compute_accuracy(logits, labels) * bs
        n += bs
    return total_loss / n, total_acc / n

def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_acc, n = 0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            bs = imgs.size(0)
            total_loss += loss.item() * bs
            total_acc += compute_accuracy(logits, labels) * bs
            n += bs
    return total_loss / n, total_acc / n

# ============================================================
# FUNGSI UTAMA (MAIN)
# ============================================================
def main():
    print(f"🖥️  Device: {DEVICE}")
    print(f"📦 Batch size: {BATCH_SIZE}, Epochs: {EPOCHS}")
    print(f"📁 Subset size: {SUBSET_SIZE} samples")

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("\n[1/4] Memuat dataset Pascal VOC 2012...")
    full_dataset = VOCMultiLabel(root="./data", year="2012", image_set="train",
                                  download=voc_needs_download(), transform=transform)

    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(full_dataset), generator=generator)[:SUBSET_SIZE].tolist()
    subset = Subset(full_dataset, indices)

    val_size = int(0.2 * SUBSET_SIZE)
    train_size = SUBSET_SIZE - val_size
    train_ds, val_ds = random_split(subset, [train_size, val_size], generator=generator)

    # pin_memory hanya berguna untuk CUDA
    use_pin = DEVICE.type == "cuda"
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=use_pin)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=use_pin)
    print(f"   Train: {train_size}, Val: {val_size}")

    results = {}

    for strategy_name, setup in [
        ("Linear Probing", {"freeze_backbone": True,  "lr": LR_HEAD}),
        ("Full Fine-tuning", {"freeze_backbone": False, "lr": LR_FINETUNE}),
    ]:
        print(f"\n[Strategi: {strategy_name}]")
        print("-" * 45)

        torch.manual_seed(SEED)  # inisialisasi dan urutan batch sama untuk kedua strategi
        model = models.resnet18(weights="DEFAULT")

        if setup["freeze_backbone"]:
            for param in model.parameters():
                param.requires_grad = False
            frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
            print(f"  ❄️  Backbone di-freeze ({frozen_params/1e6:.1f}M parameter frozen)")
        else:
            print(f"  🔥 Seluruh model dapat dilatih (full fine-tuning)")

        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        model = model.to(DEVICE)

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  📊 Parameter yang dilatih: {trainable_params:,}")

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=setup["lr"])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

        history = defaultdict(list)
        total_time = 0

        for epoch in range(1, EPOCHS + 1):
            t0 = time.time()
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE,
                                                    frozen=setup["freeze_backbone"])
            val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
            elapsed = time.time() - t0
            total_time += elapsed

            scheduler.step()
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            print(f"  Epoch [{epoch:02d}/{EPOCHS}]  Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} [{elapsed:.1f}s]")

        results[strategy_name] = {
            "history": dict(history),
            "total_time": total_time,
            "final_val_acc": history["val_acc"][-1],
            "final_val_loss": history["val_loss"][-1],
        }

    print("\n[Membuat plot perbandingan...]")
    plot_results(results)
    print("✅ Plot disimpan: A2_freezing_comparison.png")

    print("\n📊 RINGKASAN")
    print(f"{'Strategi':<20} {'Val Acc':>10} {'Val Loss':>10} {'Waktu':>10}")
    for name, r in results.items():
        print(f"{name:<20} {r['final_val_acc']:>10.4f} {r['final_val_loss']:>10.4f} {r['total_time']:>9.1f}s")


def plot_results(results):
    """Loss curve, accuracy curve, dan bar chart akurasi akhir."""
    colors = {"Linear Probing": "#2196F3", "Full Fine-tuning": "#F4511E"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle("A2: Linear Probing vs Full Fine-tuning (ResNet-18, Pascal VOC 2012)",
                 fontsize=13, fontweight="bold")

    for name, r in results.items():
        h = r["history"]
        epochs = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(epochs, h["train_loss"], "--", color=colors[name], label=f"{name} (train)")
        axes[0].plot(epochs, h["val_loss"], "-o", color=colors[name], label=f"{name} (val)")
        axes[1].plot(epochs, h["val_acc"], "-o", color=colors[name], label=name)

    axes[0].set_title("Loss")
    axes[0].set_ylabel("BCE Loss")
    axes[1].set_title("Akurasi Validasi (exact match)")
    axes[1].set_ylabel("Akurasi")
    for ax in axes[:2]:
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    names = list(results)
    bars = axes[2].bar(names, [results[n]["final_val_acc"] for n in names],
                       color=[colors[n] for n in names], width=0.5)
    axes[2].bar_label(bars, fmt="%.3f")
    axes[2].set_title("Akurasi Validasi Akhir")
    axes[2].margins(y=0.15)

    plt.tight_layout()
    plt.savefig("A2_freezing_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == '__main__':
    main()

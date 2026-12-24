"""Fine-tune SeismicUNet with real SEG-Y trace statistics + synthetic ground-truth."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ml.interpreter import load_seismic_from_segy
from app.ml.seismic_unet import SeismicUNet
from scripts.train_seismic_unet import build_dataset, compute_metrics

MODELS_DIR = ROOT_DIR / "models"


def main():
    segy_path = ROOT_DIR / "data" / "small.sgy"
    with open(segy_path, "rb") as f:
        real_segy = load_seismic_from_segy(f.read())

    # Extract real SEG-Y noise/amplitude statistics for domain adaptation
    real_std = float(np.std(real_segy))

    X_train, y_train = build_dataset(120, seed_offset=2000)
    # Blend real SEG-Y texture into 50% of training samples
    for i in range(0, len(X_train), 2):
        alpha = 0.25
        X_train[i, 0] = (1 - alpha) * X_train[i, 0] + alpha * torch.from_numpy(
            np.roll(real_segy, shift=i * 3, axis=1)
        )

    X_val, y_val = build_dataset(60, seed_offset=5000)

    model = SeismicUNet()
    weights_path = MODELS_DIR / "seismic_unet.pt"
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    pos_weight = torch.tensor([8.0, 4.0, 10.0]).view(1, 3, 1, 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16, shuffle=True)
    for epoch in range(1, 6):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        print(f"Fine-tune Epoch {epoch}/5 — Loss: {total_loss / len(X_train):.4f}")

    model.eval()
    with torch.no_grad():
        val_preds = model(X_val)
        val_loss = criterion(val_preds, y_val).item()
        val_metrics = compute_metrics(val_preds, y_val)

    torch.save(model.state_dict(), weights_path)
    payload = {
        "model": "SeismicUNet (Multi-Task 2D U-Net + SEG-Y Domain Adapted)",
        "train_samples": 240,
        "finetune_samples": len(X_train),
        "val_samples": len(X_val),
        "real_segy_std": round(real_std, 4),
        "val_loss": round(val_loss, 4),
        "heads": val_metrics,
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(payload, f, indent=2)

    print("Fine-tuning complete. Updated metrics.json:")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

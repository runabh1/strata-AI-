"""Train and validate the Multi-Task Seismic U-Net (Faults, Horizons, DHIs)."""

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

from app.ml.seismic_unet import SeismicUNet
from app.ml.synthetic_seismic import generate_seismic_sample

MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_dataset(n_samples: int, seed_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for i in range(n_samples):
        sample = generate_seismic_sample(
            height=128,
            width=128,
            seed=seed_offset + i,
            has_fault=(i % 4 != 0),
            has_dhi=(i % 3 != 0),
        )
        xs.append(sample["seismic"][None, :, :])
        mask = np.stack(
            [sample["fault_mask"], sample["horizon_mask"], sample["dhi_mask"]],
            axis=0,
        )
        ys.append(mask)
    return torch.from_numpy(np.array(xs)), torch.from_numpy(np.array(ys))


def compute_metrics(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> dict:
    probs = torch.sigmoid(preds)
    bin_preds = (probs >= threshold).float()
    names = ["faults", "horizons", "dhi_bright_spots"]
    results = {}

    for idx, name in enumerate(names):
        p = bin_preds[:, idx]
        t = targets[:, idx]
        tp = (p * t).sum().item()
        fp = (p * (1 - t)).sum().item()
        fn = ((1 - p) * t).sum().item()
        tn = ((1 - p) * (1 - t)).sum().item()

        iou = tp / (tp + fp + fn + 1e-6)
        dice = (2 * tp) / (2 * tp + fp + fn + 1e-6)
        acc = (tp + tn) / (tp + tn + fp + fn + 1e-6)
        results[name] = {
            "iou": round(iou, 4),
            "dice_f1": round(dice, 4),
            "pixel_accuracy": round(acc, 4),
        }

    return results


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("Generating training (240) and validation (60) seismic sections…")
    X_train, y_train = build_dataset(240, seed_offset=1000)
    X_val, y_val = build_dataset(60, seed_offset=5000)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SeismicUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Weight positive pixels higher since faults/horizons/DHIs are sparse
    pos_weight = torch.tensor([8.0, 4.0, 10.0], device=device).view(1, 3, 1, 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    epochs = 12
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        avg_loss = total_loss / len(X_train)
        if epoch % 3 == 0 or epoch == epochs:
            print(f"Epoch {epoch:02d}/{epochs} — Train Loss: {avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        val_preds = model(X_val.to(device)).cpu()
        val_loss = criterion(val_preds.to(device), y_val.to(device)).item()
        val_metrics = compute_metrics(val_preds, y_val)

    payload = {
        "model": "SeismicUNet (Multi-Task 2D U-Net)",
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "epochs": epochs,
        "val_loss": round(val_loss, 4),
        "heads": val_metrics,
    }

    torch.save(model.state_dict(), MODELS_DIR / "seismic_unet.pt")
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(payload, f, indent=2)

    print("Saved model to backend/models/seismic_unet.pt")
    print("Validation Metrics:", json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

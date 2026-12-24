"""Train SeismicUNet directly on Netherlands F3 SEG-Y data with physics pseudo-labels."""

import json
import sys
from pathlib import Path

import numpy as np
import segyio
import torch
import torch.nn as nn
from PIL import Image
from scipy.ndimage import sobel
from scipy.signal import hilbert
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ml.seismic_unet import SeismicUNet
from scripts.train_seismic_unet import compute_metrics

MODELS_DIR = ROOT_DIR / "models"


def load_f3_volume(segy_path: Path) -> np.ndarray:
    with segyio.open(str(segy_path), "r", ignore_geometry=True) as f:
        traces = np.stack([f.trace[i] for i in range(len(f.trace))], axis=1)
    # Normalize to [-1, 1]
    traces = traces.astype(np.float32)
    traces = (traces - traces.mean()) / (traces.std() + 1e-6)
    return np.clip(traces / 3.0, -1.0, 1.0)


def make_f3_patch_and_labels(patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Resize to 128x128
    img = Image.fromarray(((patch + 1.0) * 127.5).astype(np.uint8))
    img = img.resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0

    # Physics-based pseudo-labels on real F3 data:
    # 1. Faults: horizontal discontinuity (Sobel-x)
    gx = np.abs(sobel(arr, axis=1))
    fault_mask = (gx > np.percentile(gx, 92)).astype(np.float32)

    # 2. Horizons: strong continuous reflectors
    horizon_mask = (np.abs(arr) > np.percentile(np.abs(arr), 78)).astype(np.float32)

    # 3. DHI / Bright spots: Hilbert envelope > 95th percentile
    env = np.abs(hilbert(arr, axis=0))
    dhi_mask = (env > np.percentile(env, 95)).astype(np.float32)

    masks = np.stack([fault_mask, horizon_mask, dhi_mask], axis=0)
    return arr[None, :, :], masks


def main():
    segy_path = ROOT_DIR / "data" / "f3_netherlands.sgy"
    vol = load_f3_volume(segy_path)
    h, w = vol.shape
    print(f"Loaded F3 Netherlands volume: {h}x{w}")

    rng = np.random.default_rng(42)
    xs, ys = [], []
    n_patches = 200
    for i in range(n_patches):
        c0 = int(rng.integers(0, max(1, w - 64)))
        patch = vol[:, c0 : min(w, c0 + 64)]
        if i % 2 == 1:
            patch = np.fliplr(patch)
        x, y = make_f3_patch_and_labels(patch)
        xs.append(x)
        ys.append(y)

    X = torch.from_numpy(np.array(xs))
    Y = torch.from_numpy(np.array(ys))

    X_train, Y_train = X[:160], Y[:160]
    X_val, Y_val = X[160:], Y[160:]

    model = SeismicUNet()
    weights_path = MODELS_DIR / "seismic_unet.pt"
    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))

    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    pos_weight = torch.tensor([6.0, 3.0, 8.0]).view(1, 3, 1, 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=16, shuffle=True)
    for epoch in range(1, 9):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        if epoch % 2 == 0:
            print(f"F3 Epoch {epoch}/8 — Loss: {total_loss / len(X_train):.4f}")

    model.eval()
    with torch.no_grad():
        val_preds = model(X_val)
        val_loss = criterion(val_preds, Y_val).item()
        val_metrics = compute_metrics(val_preds, Y_val)

    torch.save(model.state_dict(), weights_path)
    payload = {
        "model": "SeismicUNet (Trained on Netherlands F3 SEG-Y)",
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "epochs": 8,
        "val_loss": round(val_loss, 4),
        "heads": val_metrics,
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(payload, f, indent=2)

    print("F3 Netherlands training complete:")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

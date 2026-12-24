"""Synthetic 2D seismic section generator with ground-truth faults, horizons, and DHIs."""

import numpy as np


def ricker_wavelet(f: float = 30.0, length: float = 0.08, dt: float = 0.002) -> np.ndarray:
    t = np.arange(-length / 2, length / 2 + dt, dt)
    pift = (np.pi * f * t) ** 2
    return (1.0 - 2.0 * pift) * np.exp(-pift)


def generate_seismic_sample(
    height: int = 128,
    width: int = 128,
    seed: int | None = None,
    has_fault: bool = True,
    has_dhi: bool = True,
) -> dict:
    """
    Generate a realistic 2D seismic section (height=time/depth, width=traces)
    along with pixel-level ground truth masks:
      - fault_mask: (H, W) float32 in {0, 1}
      - horizon_mask: (H, W) float32 in {0, 1}
      - dhi_mask: (H, W) float32 in {0, 1}
    """
    rng = np.random.default_rng(seed)

    # Base reflectivity
    reflectivity = np.zeros((height, width), dtype=np.float32)
    horizon_mask = np.zeros((height, width), dtype=np.float32)
    fault_mask = np.zeros((height, width), dtype=np.float32)
    dhi_mask = np.zeros((height, width), dtype=np.float32)

    # 4 to 6 continuous stratigraphic horizons with gentle folding
    n_horizons = rng.integers(4, 7)
    base_depths = np.sort(rng.uniform(18, height - 18, size=n_horizons))
    amp_fold = rng.uniform(3.0, 9.0)
    freq_fold = rng.uniform(1.0, 2.5)
    phase_fold = rng.uniform(0, 2 * np.pi)

    x = np.arange(width, dtype=np.float32)
    fold = amp_fold * np.sin(2 * np.pi * freq_fold * x / width + phase_fold)

    # Optional normal/reverse fault
    fault_x0 = rng.uniform(width * 0.3, width * 0.7)
    fault_slope = rng.uniform(-0.25, 0.25)
    fault_throw = rng.uniform(6.0, 14.0) * (1 if rng.random() > 0.5 else -1) if has_fault else 0.0

    for idx, d0 in enumerate(base_depths):
        rc = rng.uniform(0.4, 0.9) * (1 if idx % 2 == 0 else -1)
        for col in range(width):
            y_f = d0 + fold[col]
            fault_col = fault_x0 + fault_slope * (y_f - height / 2)
            if has_fault and col > fault_col:
                y_f += fault_throw
            yi = int(round(y_f))
            if 2 <= yi < height - 2:
                reflectivity[yi, col] += rc
                horizon_mask[yi - 1 : yi + 2, col] = 1.0

    if has_fault:
        for row in range(height):
            fx = int(round(fault_x0 + fault_slope * (row - height / 2)))
            if 2 <= fx < width - 2:
                fault_mask[row, fx - 1 : fx + 2] = 1.0

    # Optional DHI / Bright Spot anomaly along one of the horizons
    if has_dhi:
        dhi_cx = int(rng.uniform(width * 0.25, width * 0.75))
        dhi_cy = int(base_depths[len(base_depths) // 2] + fold[dhi_cx])
        dhi_rx = int(rng.uniform(10, 18))
        dhi_ry = int(rng.uniform(4, 7))
        for r in range(max(0, dhi_cy - dhi_ry), min(height, dhi_cy + dhi_ry + 1)):
            for c in range(max(0, dhi_cx - dhi_rx), min(width, dhi_cx + dhi_rx + 1)):
                if ((c - dhi_cx) / dhi_rx) ** 2 + ((r - dhi_cy) / dhi_ry) ** 2 <= 1.0:
                    dhi_mask[r, c] = 1.0
                    reflectivity[r, c] *= 2.4

    # Convolve each trace with a Ricker wavelet
    wavelet = ricker_wavelet(f=float(rng.uniform(25.0, 38.0)))
    seismic = np.zeros_like(reflectivity)
    for col in range(width):
        seismic[:, col] = np.convolve(reflectivity[:, col], wavelet, mode="same")

    # Add realistic band-limited noise
    noise = rng.normal(0, 0.08, size=(height, width)).astype(np.float32)
    seismic = seismic + noise

    # Normalize to [-1, 1]
    max_abs = np.max(np.abs(seismic)) + 1e-6
    seismic = (seismic / max_abs).astype(np.float32)

    return {
        "seismic": seismic,
        "fault_mask": fault_mask,
        "horizon_mask": horizon_mask,
        "dhi_mask": dhi_mask,
    }

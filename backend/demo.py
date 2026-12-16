"""Synthetic MRI-like phantom used by the app's demo mode.

Nothing here is patient data. It builds a simple head-shaped volume with a
spherical "lesion" so the full workflow can be explored without model weights
or real scans.
"""
import numpy as np

SIZE = 128


def _grid(n=SIZE):
    ax = np.linspace(-1, 1, n, dtype=np.float32)
    return np.meshgrid(ax, ax, ax, indexing="ij")


def _phantom(lesion_radius, seed):
    rng = np.random.default_rng(seed)
    x, y, z = _grid()
    head = (x / 0.80) ** 2 + (y / 0.92) ** 2 + (z / 0.78) ** 2 <= 1
    brain = (x / 0.70) ** 2 + (y / 0.82) ** 2 + (z / 0.68) ** 2 <= 1
    ventricles = ((x / 0.10) ** 2 + (y / 0.28) ** 2 + (z / 0.18) ** 2 <= 1)
    cx, cy, cz = 0.30, 0.18, 0.10
    r2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
    lesion = r2 <= lesion_radius ** 2
    edema = r2 <= (lesion_radius * 1.6) ** 2

    def vol(skull, wm, csf, les, ed):
        v = np.zeros_like(x)
        v[head] = skull
        v[brain] = wm
        v[ventricles & brain] = csf
        v[edema & brain] = ed
        v[lesion] = les
        v += rng.normal(0, 0.03, v.shape).astype(np.float32)
        return np.clip(v, 0, 1)

    volumes = {
        "T1": vol(0.55, 0.65, 0.15, 0.40, 0.55),
        "ADC": vol(0.20, 0.45, 0.90, 0.30, 0.60),
        "T2": vol(0.30, 0.45, 0.95, 0.70, 0.75),
        "FLAIR": vol(0.35, 0.45, 0.10, 0.85, 0.75),
    }
    return lesion.astype(np.uint8), volumes


def demo_case():
    """Return (mask_pre, volumes_pre, mask_post, volumes_post)."""
    mask_pre, vol_pre = _phantom(lesion_radius=0.16, seed=1)
    mask_post, vol_post = _phantom(lesion_radius=0.19, seed=2)
    return mask_pre, vol_pre, mask_post, vol_post

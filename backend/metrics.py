"""Tumor size and progression metrics (pure NumPy)."""
import numpy as np


def volume_mm3(mask: np.ndarray) -> float:
    return float(mask.sum())

def tumor_progression(mask_pre: np.ndarray, mask_post: np.ndarray):
    volume_pre = volume_mm3(mask_pre)
    volume_post = volume_mm3(mask_post)

    if volume_pre > 0:
        percent_change = ((volume_post - volume_pre)/volume_pre) * 100
    else:
        percent_change = 100.0 if volume_post > 0 else 0.0

    if volume_post > volume_pre:
        status = "Progression (tumor grew)"
    elif volume_post < volume_pre:
        status = "Regression (tumor shrank)"
    else:
        status = "Stable (no change)"

    difference_mask = mask_post.astype(int) - mask_pre.astype(int)

    return {
        "volume_pre": volume_pre,
        "volume_post": volume_post,
        "percent_change": percent_change,
        "status": status,
        "difference_mask": difference_mask
    }

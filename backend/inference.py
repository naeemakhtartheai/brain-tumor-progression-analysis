import os
import torch
import numpy as np

from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose,
    LoadImaged,
    Lambdad,
    Orientationd,
    Spacingd,
    ResizeD,
    ScaleIntensityRanged,
    Activations,
    AsDiscrete
)

# =====================================================
# Device
# =====================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================================
# Modalities
# =====================================================
MODALITIES = ["T1pre", "T1post", "T2", "FLAIR"]
N_MODALITIES = len(MODALITIES)

# =====================================================
# Target spatial size
# =====================================================
TARGET_SIZE = (128, 128, 128)

# =====================================================
# Preprocessing
# =====================================================
preprocess = Compose([
    LoadImaged(keys=MODALITIES, image_only=True),

    # Add channel manually (works on all MONAI versions)
    Lambdad(
        keys=MODALITIES,
        func=lambda x: np.expand_dims(x, axis=0)
    ),

    Orientationd(keys=MODALITIES, axcodes="RAS"),

    Spacingd(
        keys=MODALITIES,
        pixdim=(1.0, 1.0, 1.0),
        mode=("bilinear",) * N_MODALITIES
    ),

    ResizeD(
        keys=MODALITIES,
        spatial_size=TARGET_SIZE,
        mode=("trilinear",) * N_MODALITIES,
        align_corners=False
    ),

    ScaleIntensityRanged(
        keys=MODALITIES,
        a_min=0,
        a_max=4000,
        b_min=0.0,
        b_max=1.0,
        clip=True
    )
])

# =====================================================
# Inference
# =====================================================
def infer(model, files: dict):

    for k in MODALITIES:
        if k not in files:
            raise ValueError(f"Missing modality: {k}")
        if not os.path.exists(files[k]):
            raise FileNotFoundError(files[k])

    data = preprocess(files)

    # Stack → (1, 4, H, W, D)
    x = torch.cat(
        [torch.as_tensor(data[k]) for k in MODALITIES],
        dim=0
    )
    x = x.unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits = sliding_window_inference(
            inputs=x,
            roi_size=(96, 96, 96),
            sw_batch_size=1,
            predictor=model,
            overlap=0.5
        )

    # Post-processing (NO skimage dependency)
    prob = Activations(sigmoid=True)(logits)
    pred = AsDiscrete(threshold=0.5)(prob)

    mask = pred[0, 0].cpu().numpy().astype(np.uint8)
    return mask

# =====================================================
# Volume
# =====================================================
def volume_mm3(mask: np.ndarray) -> float:
    return float(mask.sum())

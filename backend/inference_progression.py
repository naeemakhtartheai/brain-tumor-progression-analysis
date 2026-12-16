import os
import torch
import numpy as np
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose,
    LoadImaged,
    Lambdad,
    ResizeD,
    ScaleIntensityRanged,
    Activations,
    AsDiscrete
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Channel order must match the order used in training.
MODALITIES = ["T1", "ADC", "T2", "FLAIR"]
N_MODALITIES = len(MODALITIES)
TARGET_SIZE = (128, 128, 128)

def get_preprocess_pipeline():
    return Compose([
        LoadImaged(keys=MODALITIES, image_only=True),

        # Add channel
        Lambdad(keys=MODALITIES, func=lambda x: np.expand_dims(x, axis=0)),

        # Convert to float32 and clamp
        Lambdad(keys=MODALITIES, func=lambda x: np.clip(x.astype(np.float32), 0, 4000)),

        # Resize to fixed target size
        ResizeD(
            keys=MODALITIES,
            spatial_size=TARGET_SIZE,
            mode=("trilinear",) * N_MODALITIES,
            align_corners=False
        ),

        # Scale intensity to [0,1]
        ScaleIntensityRanged(
            keys=MODALITIES,
            a_min=0,
            a_max=4000,
            b_min=0.0,
            b_max=1.0,
            clip=True
        )
    ])

preprocess = get_preprocess_pipeline()

def infer(model, files: dict):
    for k in MODALITIES:
        if k not in files:
            raise ValueError(f"Missing modality: {k}")
        if not os.path.exists(files[k]):
            raise FileNotFoundError(files[k])

    data = preprocess(files)
    x = torch.cat([torch.as_tensor(data[k]) for k in MODALITIES], dim=0)
    x = x.unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits = sliding_window_inference(
            inputs=x,
            roi_size=(96,96,96),
            sw_batch_size=1,
            predictor=model,
            overlap=0.5
        )

    prob = Activations(sigmoid=True)(logits)
    pred = AsDiscrete(threshold=0.5)(prob)
    mask = pred[0,0].cpu().numpy().astype(np.uint8)
    return mask

from backend.metrics import tumor_progression, volume_mm3  # noqa: F401,E402


def infer_with_image(model, files: dict):
    """Run segmentation and also return the preprocessed volumes for display.

    Returns (mask, volumes) where volumes maps each modality to a 3D float array
    in the same 128³ space as the mask, scaled to 0-1.
    """
    for k in MODALITIES:
        if k not in files:
            raise ValueError(f"Missing modality: {k}")
        if not os.path.exists(files[k]):
            raise FileNotFoundError(files[k])

    data = preprocess(files)
    volumes = {k: np.asarray(data[k])[0] for k in MODALITIES}
    x = torch.cat([torch.as_tensor(data[k]) for k in MODALITIES], dim=0)
    x = x.unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits = sliding_window_inference(
            inputs=x, roi_size=(96, 96, 96), sw_batch_size=1,
            predictor=model, overlap=0.5,
        )
    prob = Activations(sigmoid=True)(logits)
    pred = AsDiscrete(threshold=0.5)(prob)
    mask = pred[0, 0].cpu().numpy().astype(np.uint8)
    return mask, volumes

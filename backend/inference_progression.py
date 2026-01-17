# import os
# import torch
# import numpy as np
# from monai.inferers import sliding_window_inference
# from monai.transforms import (
#     Compose,
#     LoadImaged,
#     Lambdad,
#     Spacingd,
#     ResizeD,
#     ScaleIntensityRanged,
#     Activations,
#     AsDiscrete
# )

# # -------------------------------
# # Device
# # -------------------------------
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # -------------------------------
# # Modalities (4 for model)
# # -------------------------------
# MODALITIES = ["T1pre", "T1post", "T2", "FLAIR"]
# N_MODALITIES = len(MODALITIES)

# # -------------------------------
# # Target spatial size
# # -------------------------------
# TARGET_SIZE = (128, 128, 128)

# # -------------------------------
# # Preprocessing pipeline
# # -------------------------------
# def get_preprocess_pipeline():
#     return Compose([
#         LoadImaged(keys=MODALITIES, image_only=True),

#         # Add channel dimension
#         Lambdad(keys=MODALITIES, func=lambda x: np.expand_dims(x, axis=0)),

#         # Resample spacing to 1mm³
#         Spacingd(
#             keys=MODALITIES,
#             pixdim=(1.0, 1.0, 1.0),
#             mode=("bilinear",) * N_MODALITIES
#         ),

#         # Resize to target size
#         ResizeD(
#             keys=MODALITIES,
#             spatial_size=TARGET_SIZE,
#             mode=("trilinear",) * N_MODALITIES,
#             align_corners=False
#         ),

#         # Scale intensity
#         ScaleIntensityRanged(
#             keys=MODALITIES,
#             a_min=0,
#             a_max=4000,
#             b_min=0.0,
#             b_max=1.0,
#             clip=True
#         )
#     ])

# preprocess = get_preprocess_pipeline()

# # -------------------------------
# # Inference for one scan
# # -------------------------------
# def infer(model, files: dict):
#     # Validate files
#     for k in MODALITIES:
#         if k not in files:
#             raise ValueError(f"Missing modality: {k}")
#         if not os.path.exists(files[k]):
#             raise FileNotFoundError(files[k])

#     # Preprocess
#     try:
#         data = preprocess(files)
#     except Exception as e:
#         # Identify failing modality
#         for k in MODALITIES:
#             try:
#                 preprocess({k: files[k]})
#             except Exception as inner:
#                 raise RuntimeError(f"Error preprocessing {k}: {inner}") from e

#     # Stack → (1, 4, H, W, D)
#     x = torch.cat([torch.as_tensor(data[k]) for k in MODALITIES], dim=0)
#     x = x.unsqueeze(0).to(DEVICE)

#     # Sliding window inference
#     model.eval()
#     with torch.no_grad():
#         logits = sliding_window_inference(
#             inputs=x,
#             roi_size=(96, 96, 96),
#             sw_batch_size=1,
#             predictor=model,
#             overlap=0.5
#         )

#     # Post-process
#     prob = Activations(sigmoid=True)(logits)
#     pred = AsDiscrete(threshold=0.5)(prob)
#     mask = pred[0, 0].cpu().numpy().astype(np.uint8)
#     return mask

# # -------------------------------
# # Tumor volume
# # -------------------------------
# def volume_mm3(mask: np.ndarray) -> float:
#     return float(mask.sum())

# # -------------------------------
# # Tumor progression (pre vs post)
# # -------------------------------
# def tumor_progression(mask_pre: np.ndarray, mask_post: np.ndarray):
#     volume_pre = volume_mm3(mask_pre)
#     volume_post = volume_mm3(mask_post)

#     if volume_pre > 0:
#         percent_change = ((volume_post - volume_pre) / volume_pre) * 100
#     else:
#         percent_change = 100.0 if volume_post > 0 else 0.0

#     if volume_post > volume_pre:
#         status = "Progression (tumor grew)"
#     elif volume_post < volume_pre:
#         status = "Regression (tumor shrank)"
#     else:
#         status = "Stable (no change)"

#     difference_mask = mask_post.astype(int) - mask_pre.astype(int)

#     return {
#         "volume_pre": volume_pre,
#         "volume_post": volume_post,
#         "percent_change": percent_change,
#         "status": status,
#         "difference_mask": difference_mask
#     }





# import os
# import torch
# import numpy as np
# from monai.inferers import sliding_window_inference
# from monai.transforms import (
#     Compose,
#     LoadImaged,
#     Lambdad,
#     Spacingd,
#     ResizeD,
#     ScaleIntensityRanged,
#     Activations,
#     AsDiscrete
# )

# # -------------------------------
# # Device
# # -------------------------------
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # -------------------------------
# # Modalities (4 for model)
# # -------------------------------
# MODALITIES = ["T1pre", "T1post", "T2", "FLAIR"]
# N_MODALITIES = len(MODALITIES)

# # -------------------------------
# # Target spatial size
# # -------------------------------
# TARGET_SIZE = (128, 128, 128)

# # -------------------------------
# # Preprocessing pipeline
# # -------------------------------
# def get_preprocess_pipeline():
#     return Compose([
#         LoadImaged(keys=MODALITIES, image_only=True),

#         # Add channel dimension
#         Lambdad(keys=MODALITIES, func=lambda x: np.expand_dims(x, axis=0)),

#         # Cast to float32 to prevent intensity errors
#         Lambdad(keys=MODALITIES, func=lambda x: x.astype(np.float32)),

#         # Resample spacing to 1mm³
#         Spacingd(
#             keys=MODALITIES,
#             pixdim=(1.0, 1.0, 1.0),
#             mode=("bilinear",) * N_MODALITIES
#         ),

#         # Resize to target size
#         ResizeD(
#             keys=MODALITIES,
#             spatial_size=TARGET_SIZE,
#             mode=("trilinear",) * N_MODALITIES,
#             align_corners=False
#         ),

#         # Scale intensity to [0,1] with clipping
#         ScaleIntensityRanged(
#             keys=MODALITIES,
#             a_min=0,
#             a_max=4000,
#             b_min=0.0,
#             b_max=1.0,
#             clip=True
#         )
#     ])

# preprocess = get_preprocess_pipeline()

# # -------------------------------
# # Inference for one scan
# # -------------------------------
# def infer(model, files: dict):
#     # Validate files
#     for k in MODALITIES:
#         if k not in files:
#             raise ValueError(f"Missing modality: {k}")
#         if not os.path.exists(files[k]):
#             raise FileNotFoundError(files[k])

#     # Preprocess
#     try:
#         data = preprocess(files)
#     except Exception as e:
#         # Identify failing modality
#         for k in MODALITIES:
#             try:
#                 preprocess({k: files[k]})
#             except Exception as inner:
#                 raise RuntimeError(f"Error preprocessing {k}: {inner}") from e

#     # Stack → (1, 4, H, W, D)
#     x = torch.cat([torch.as_tensor(data[k]) for k in MODALITIES], dim=0)
#     x = x.unsqueeze(0).to(DEVICE)

#     # Sliding window inference
#     model.eval()
#     with torch.no_grad():
#         logits = sliding_window_inference(
#             inputs=x,
#             roi_size=(96, 96, 96),
#             sw_batch_size=1,
#             predictor=model,
#             overlap=0.5
#         )

#     # Post-process
#     prob = Activations(sigmoid=True)(logits)
#     pred = AsDiscrete(threshold=0.5)(prob)
#     mask = pred[0, 0].cpu().numpy().astype(np.uint8)
#     return mask

# # -------------------------------
# # Tumor volume
# # -------------------------------
# def volume_mm3(mask: np.ndarray) -> float:
#     return float(mask.sum())

# # -------------------------------
# # Tumor progression (pre vs post)
# # -------------------------------
# def tumor_progression(mask_pre: np.ndarray, mask_post: np.ndarray):
#     volume_pre = volume_mm3(mask_pre)
#     volume_post = volume_mm3(mask_post)

#     if volume_pre > 0:
#         percent_change = ((volume_post - volume_pre) / volume_pre) * 100
#     else:
#         percent_change = 100.0 if volume_post > 0 else 0.0

#     if volume_post > volume_pre:
#         status = "Progression (tumor grew)"
#     elif volume_post < volume_pre:
#         status = "Regression (tumor shrank)"
#     else:
#         status = "Stable (no change)"

#     difference_mask = mask_post.astype(int) - mask_pre.astype(int)

#     return {
#         "volume_pre": volume_pre,
#         "volume_post": volume_post,
#         "percent_change": percent_change,
#         "status": status,
#         "difference_mask": difference_mask
#     }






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

MODALITIES = ["T1pre", "T1post", "T2", "FLAIR"]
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

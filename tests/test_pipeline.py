"""Smoke tests: run with `pytest -q`."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from backend.demo import demo_case  # noqa: E402
from backend.metrics import tumor_progression  # noqa: E402
from backend.visuals import best_slice, difference, html_report, overlay  # noqa: E402


def test_demo_progression():
    mp, vp, mq, vq = demo_case()
    r = tumor_progression(mp, mq)
    assert r["volume_post"] > r["volume_pre"] and r["status"].startswith("Progression")


def test_visuals_and_report():
    mp, vp, mq, vq = demo_case()
    i = best_slice(mp, mq)
    imgs = [overlay(vp["FLAIR"], mp, i), overlay(vq["FLAIR"], mq, i), difference(vq["FLAIR"], mp, mq, i)]
    html = html_report("T-1", tumor_progression(mp, mq), *imgs, demo=True)
    assert "<html" in html and "data:image/png;base64" in html


def test_detect_modality():
    pytest.importorskip("streamlit")
    import importlib.util
    src = open(os.path.join(os.path.dirname(__file__), "..", "app.py")).read()
    ns = {}
    start = src.index("def detect_modality")
    exec(src[start:src.index("\n\n\n", start)], ns)
    d = ns["detect_modality"]
    assert d("p01_FLAIR.nii.gz") == "FLAIR" and d("p01_t1.nii") == "T1"
    assert d("p01_T2.nii.gz") == "T2" and d("adc.nii.gz") == "ADC" and d("scan.nii") is None


def test_real_inference_with_random_weights(tmp_path):
    torch = pytest.importorskip("torch")
    nib = pytest.importorskip("nibabel")
    from monai.networks.nets import UNet
    from backend.model import load_model
    from backend.inference_progression import infer_with_image

    weights = tmp_path / "w.pth"
    torch.save(UNet(spatial_dims=3, in_channels=4, out_channels=1, channels=(16, 32, 64, 128, 256),
                    strides=(2, 2, 2, 2), num_res_units=2).state_dict(), weights)
    _, vols, _, _ = demo_case()
    files = {}
    for k, v in vols.items():
        files[k] = str(tmp_path / f"{k}.nii.gz")
        nib.save(nib.Nifti1Image((v * 1000).astype(np.float32), np.eye(4)), files[k])
    mask, out = infer_with_image(load_model(str(weights)), files)
    assert mask.shape == (128, 128, 128) and set(out) == {"T1", "ADC", "T2", "FLAIR"}

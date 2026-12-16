# Brain Tumor Progression Analysis

Segment brain tumors in multi-modal MRI with a 3D U-Net, measure tumor size, and compare a patient's pre- and post-treatment scans to flag **progression**, **regression**, or **stable disease**.

> ⚠️ Research and portfolio project. Not a medical device and not validated for clinical use.

![NeuroTrack app](docs/screenshot.png)

## Highlights

- **Interactive demo mode:** explore every feature instantly on a synthetic phantom, with no scans or model weights needed.
- **Slice-by-slice viewer:** scroll any plane (axial, coronal, sagittal) and modality, with the tumor mask overlaid on the before and after scans.
- **Change map:** new tumor in red, resolved in green, unchanged in violet.
- **Tumor area per slice** chart and **patient timeline** across visits.
- **One-click report:** a polished, self-contained HTML report plus CSV measurements.

## What it does

1. You upload two MRI studies for one patient: pre-treatment and post-treatment, each with four modalities (T1, ADC, T2, FLAIR) in NIfTI format.
2. Each study is preprocessed (resized to 128×128×128, intensities scaled to 0–1) and stacked into a 4-channel volume.
3. A MONAI 3D U-Net segments the tumor with sliding-window inference (96³ patches, 50% overlap), thresholded at 0.5.
4. Tumor size is computed for both scans and compared: any increase is labelled Progression, any decrease Regression, and identical size Stable. The percent change is reported alongside.
5. Each result is stored as a visit in SQLite, and the dashboard shows the patient's history.

## Architecture

```mermaid
flowchart LR
    A[Streamlit UI<br/>upload 8 NIfTI files] --> B[Preprocess<br/>resize 128³, scale 0-1]
    B --> C[3D U-Net<br/>MONAI, 4 in / 1 out]
    C --> D[Tumor mask<br/>pre and post]
    D --> E[Volume and % change<br/>progression rule]
    E --> F[(SQLite<br/>visit history)]
    F --> A
```

| File | Role |
|---|---|
| `app.py` | Streamlit UI: patient info, uploads, results, dashboard |
| `backend/model.py` | Builds the 3D U-Net (channels 16→256, 2 residual units) and loads weights |
| `backend/inference_progression.py` | Preprocessing, sliding-window inference, volume and progression logic |
| `backend/database.py` | SQLAlchemy models for patients and visits |
| `backend/metrics.py` | Tumor volume and progression logic (pure NumPy) |
| `backend/visuals.py` | Slice overlays, change map, HTML report |
| `backend/demo.py` | Synthetic phantom for demo mode |

## Setup

Requires Python 3.10+. A CUDA GPU is optional; the app falls back to CPU.

```bash
git clone https://github.com/naeemakhtartheai/brain-tumor-progression-analysis.git
cd brain-tumor-progression-analysis
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Model weights** are not stored in git. Place the trained file at `models/best_unet_brats_binary.pth` before running.

```bash
streamlit run app.py
```

No weights yet? The app opens in **Interactive demo** mode, so you can try everything straight away.

![Report](docs/report.png)

## Input

Per visit, 8 files in `.nii` or `.nii.gz`:

| Scan | Modalities |
|---|---|
| Pre-treatment | T1, ADC, T2, FLAIR |
| Post-treatment | T1, ADC, T2, FLAIR |

The channel order must match the order the model was trained with.

## Tech

PyTorch · MONAI · NiBabel · Streamlit · Plotly · SQLAlchemy / SQLite · pandas · Pillow

## Limitations

- **Volume is a voxel count in the resized 128³ space**, not true mm³. Converting to physical volume needs the original voxel spacing.
- Scans are resized, not resampled to a common spacing or registered, so pre/post comparisons assume similar acquisition.
- Binary segmentation only (tumor vs. background); no sub-region labels.
- Any change in size flips the label; there is no tolerance band, and this is not a clinical criterion such as RANO.
- No evaluation metrics are published in this repo yet.

## Roadmap

- Resample to physical spacing and report true mm³
- Publish validation Dice scores
- Serve the model through a FastAPI endpoint with Docker

## License

MIT

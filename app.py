# # -------------------------------
# # Silence MONAI / PyTorch warnings
# # -------------------------------
# import warnings
# warnings.filterwarnings(
#     "ignore",
#     message="Using a non-tuple sequence for multidimensional indexing is deprecated",
#     category=UserWarning
# )

# # -------------------------------
# # Imports
# # -------------------------------
# import os
# import datetime
# import pandas as pd
# import streamlit as st

# from backend.model import load_model
# from backend.inference import infer, volume_mm3
# from backend.database import SessionLocal, Visit
# from backend.utils import save_uploaded_file

# # -------------------------------
# # Streamlit config
# # -------------------------------
# st.set_page_config(
#     page_title="Tumor Progression Analysis",
#     layout="wide"
# )

# # -------------------------------
# # Load model & DB
# # -------------------------------
# @st.cache_resource
# def get_model():
#     return load_model("models/best_unet_brats_binary.pth")

# model = get_model()
# db = SessionLocal()

# # -------------------------------
# # UI Header
# # -------------------------------
# st.title("🧠 Brain Tumor Progression Analysis")

# # -------------------------------
# # Sidebar: Patient Info
# # -------------------------------
# st.sidebar.header("Patient Info")

# patient_id = st.sidebar.text_input("Patient ID")
# name = st.sidebar.text_input("Name (optional)")
# age = st.sidebar.number_input("Age", 1, 120)
# gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])

# # -------------------------------
# # Upload Section
# # -------------------------------
# st.header("📤 Upload MRI Scans")

# MODALITIES = ["T1pre", "T1post", "T2", "FLAIR"]
# uploaded = {}

# for m in MODALITIES:
#     uploaded[m] = st.file_uploader(
#         m,
#         type=["nii", "nii.gz"],
#         key=m
#     )

# # -------------------------------
# # Run Analysis
# # -------------------------------
# if st.button("🚀 Run Analysis"):

#     if not patient_id.strip():
#         st.error("❌ Patient ID is required")
#         st.stop()

#     if not all(uploaded.values()):
#         st.warning("⚠️ Please upload all MRI modalities")
#         st.stop()

#     visit_date = datetime.date.today().isoformat()
#     base_dir = os.path.join("uploads", "patients", patient_id, visit_date)

#     files = {}
#     for k, v in uploaded.items():
#         files[k] = save_uploaded_file(
#             v,
#             base_dir,
#             f"{k}.nii.gz"
#         )

#     try:
#         with st.spinner("Running tumor segmentation..."):
#             mask = infer(model, files)
#             volume = volume_mm3(mask)

#         visit = Visit(
#             patient_id=patient_id,
#             visit_date=datetime.datetime.now(),
#             tumor_volume=volume,
#             percent_change=0.0,
#             status="Processed"
#         )

#         db.add(visit)
#         db.commit()

#         st.success(f"✅ Tumor Volume: **{volume:.2f} mm³**")

#     except Exception as e:
#         st.error(f"❌ Inference failed:\n{e}")

# # -------------------------------
# # Dashboard
# # -------------------------------
# st.header("📊 Patient Dashboard")

# visits = db.query(Visit).order_by(Visit.visit_date.asc()).all()

# if visits:
#     df = pd.DataFrame([{
#         "Patient ID": v.patient_id,
#         "Date": v.visit_date,
#         "Tumor Volume (mm³)": v.tumor_volume,
#         "Status": v.status
#     } for v in visits])

#     st.dataframe(df, use_container_width=True)

#     st.subheader("📈 Tumor Volume Trend")
#     st.line_chart(
#         df.set_index("Date")["Tumor Volume (mm³)"]
#     )
# else:
#     st.info("No patient records yet.")














# import warnings
# warnings.filterwarnings("ignore", category=UserWarning)

# import os
# import datetime
# import pandas as pd
# import streamlit as st

# from backend.model import load_model
# from backend.inference_progression import infer, tumor_progression
# from backend.database import SessionLocal, Visit
# from backend.utils import save_uploaded_file

# # -------------------------------
# # Streamlit config
# # -------------------------------
# st.set_page_config(page_title="Tumor Progression Analysis", layout="wide")

# # -------------------------------
# # Load model & DB
# # -------------------------------
# @st.cache_resource
# def get_model():
#     return load_model("models/best_unet_brats_binary.pth")

# model = get_model()
# db = SessionLocal()

# # -------------------------------
# # UI
# # -------------------------------
# st.title("🧠 Brain Tumor Progression Analysis")

# st.sidebar.header("Patient Info")
# patient_id = st.sidebar.text_input("Patient ID")
# name = st.sidebar.text_input("Name (optional)")
# age = st.sidebar.number_input("Age", 1, 120)
# gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])

# # -------------------------------
# # Upload Section
# # -------------------------------
# MODALITIES = ["T1pre", "T1post", "T2", "FLAIR"]

# st.subheader("Pre-treatment Scan")
# uploaded_pre = {}
# for m in MODALITIES:
#     uploaded_pre[m] = st.file_uploader(f"Pre {m}", type=["nii", "nii.gz"], key=f"pre_{m}")

# st.subheader("Post-treatment Scan")
# uploaded_post = {}
# for m in MODALITIES:
#     uploaded_post[m] = st.file_uploader(f"Post {m}", type=["nii", "nii.gz"], key=f"post_{m}")

# # -------------------------------
# # Run Analysis
# # -------------------------------
# if st.button("🚀 Run Analysis"):

#     if not patient_id.strip():
#         st.error("❌ Patient ID is required")
#         st.stop()

#     if not all(uploaded_pre.values()) or not all(uploaded_post.values()):
#         st.warning("⚠️ Please upload all 4 MRI modalities for pre and post scans")
#         st.stop()

#     visit_date = datetime.date.today().isoformat()
#     base_dir = os.path.join("uploads", "patients", patient_id, visit_date)
#     os.makedirs(base_dir, exist_ok=True)

#     # Save uploaded files
#     files_pre = {}
#     files_post = {}
#     for k in MODALITIES:
#         files_pre[k] = save_uploaded_file(uploaded_pre[k], base_dir, f"pre_{k}.nii.gz")
#         files_post[k] = save_uploaded_file(uploaded_post[k], base_dir, f"post_{k}.nii.gz")

#     try:
#         with st.spinner("Running tumor segmentation..."):
#             mask_pre = infer(model, files_pre)
#             mask_post = infer(model, files_post)

#         # Compute progression
#         result = tumor_progression(mask_pre, mask_post)

#         # Save to database
#         visit = Visit(
#             patient_id=patient_id,
#             visit_date=datetime.datetime.now(),
#             tumor_volume=result["volume_post"],
#             percent_change=result["percent_change"],
#             status=result["status"]
#         )
#         db.add(visit)
#         db.commit()

#         # Display results
#         st.success(f"✅ Tumor Volume Pre-treatment: **{result['volume_pre']:.2f} mm³**")
#         st.success(f"✅ Tumor Volume Post-treatment: **{result['volume_post']:.2f} mm³**")
#         st.info(f"📊 Percent Change: {result['percent_change']:.2f}%")
#         st.info(f"📌 Status: {result['status']}")

#         # Optional: show middle slice of difference mask
#         mid_slice = result['difference_mask'].shape[2] // 2
#         st.image(result['difference_mask'][:, :, mid_slice],
#                  caption="Difference Mask (middle slice)",
#                  use_column_width=True)

#         # Info for clinicians: T1post is included but can be ignored
#         st.info("ℹ️ T1post modality is required for the model but can be ignored clinically if needed.")

#     except Exception as e:
#         st.error(f"❌ Inference failed:\n{e}")

# # -------------------------------
# # Dashboard
# # -------------------------------
# st.header("📊 Patient Dashboard")
# visits = db.query(Visit).order_by(Visit.visit_date.asc()).all()

# if visits:
#     df = pd.DataFrame([{
#         "Patient ID": v.patient_id,
#         "Date": v.visit_date,
#         "Tumor Volume (mm³)": v.tumor_volume,
#         "Percent Change (%)": getattr(v, "percent_change", 0.0),
#         "Status": v.status
#     } for v in visits])

#     st.dataframe(df, use_container_width=True)
#     st.subheader("📈 Tumor Volume Trend")
#     st.line_chart(df.set_index("Date")["Tumor Volume (mm³)"])
# else:
#     st.info("No patient records yet.")










import os
import datetime
import streamlit as st
import pandas as pd

from backend.model import load_model
from backend.inference_progression import infer, tumor_progression
from backend.database import SessionLocal, Visit

# -------------------------------
# Helper function to save uploaded files
# -------------------------------
def save_uploaded_file(uploaded_file, save_dir, filename):
    """
    Save Streamlit uploaded file to disk and return the file path.
    """
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, filename)
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Failed to save uploaded file: {file_path}")
    
    return file_path

# -------------------------------
# Streamlit config
# -------------------------------
st.set_page_config(page_title="Tumor Progression Analysis", layout="wide")

# -------------------------------
# Load model & DB
# -------------------------------
@st.cache_resource
def get_model():
    return load_model("models/best_unet_brats_binary.pth")

model = get_model()
db = SessionLocal()

# -------------------------------
# UI Header
# -------------------------------
st.title("🧠 Brain Tumor Progression Analysis")

# -------------------------------
# Sidebar: Patient Info
# -------------------------------
st.sidebar.header("Patient Info")
patient_id = st.sidebar.text_input("Patient ID")
name = st.sidebar.text_input("Name (optional)")
age = st.sidebar.number_input("Age", 1, 120)
gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])

# -------------------------------
# Upload Section
# -------------------------------
MODALITIES = ["T1", "ADC", "T2", "FLAIR"]

st.subheader("Pre-treatment Scan")
uploaded_pre = {}
for m in MODALITIES:
    uploaded_pre[m] = st.file_uploader(f"Pre {m}", type=["nii", "nii.gz"], key=f"pre_{m}")

st.subheader("Post-treatment Scan")
uploaded_post = {}
for m in MODALITIES:
    uploaded_post[m] = st.file_uploader(f"Post {m}", type=["nii", "nii.gz"], key=f"post_{m}")

# -------------------------------
# Run Analysis
# -------------------------------
if st.button("🚀 Run Analysis"):

    if not patient_id.strip():
        st.error("❌ Patient ID is required")
        st.stop()

    if not all(uploaded_pre.values()) or not all(uploaded_post.values()):
        st.warning("⚠️ Please upload all 4 MRI modalities for pre and post scans")
        st.stop()

    # -------------------------------
    # Create directory to save uploads
    # -------------------------------
    visit_date = datetime.date.today().isoformat()
    base_dir = os.path.join("uploads", "patients", patient_id, visit_date)
    os.makedirs(base_dir, exist_ok=True)

    # -------------------------------
    # Save uploaded files to disk
    # -------------------------------
    files_pre = {}
    files_post = {}
    for k in MODALITIES:
        files_pre[k] = save_uploaded_file(uploaded_pre[k], base_dir, f"pre_{k}.nii.gz")
        files_post[k] = save_uploaded_file(uploaded_post[k], base_dir, f"post_{k}.nii.gz")

    # Optional: debug file paths
    for k in MODALITIES:
        st.write(f"{k} pre saved to: {files_pre[k]}")
        st.write(f"{k} post saved to: {files_post[k]}")

    # -------------------------------
    # Run inference
    # -------------------------------
    try:
        with st.spinner("Running tumor segmentation..."):
            mask_pre = infer(model, files_pre)
            mask_post = infer(model, files_post)

        # -------------------------------
        # Compute progression
        # -------------------------------
        result = tumor_progression(mask_pre, mask_post)

        # -------------------------------
        # Save to database
        # -------------------------------
        visit = Visit(
            patient_id=patient_id,
            visit_date=datetime.datetime.now(),
            tumor_volume=result["volume_post"],
            percent_change=result["percent_change"],
            status=result["status"]
        )
        db.add(visit)
        db.commit()

        # -------------------------------
        # Display results
        # -------------------------------
        st.success(f"✅ Tumor Volume Pre-treatment: **{result['volume_pre']:.2f} mm³**")
        st.success(f"✅ Tumor Volume Post-treatment: **{result['volume_post']:.2f} mm³**")
        st.info(f"📊 Percent Change: {result['percent_change']:.2f}%")
        st.info(f"📌 Status: {result['status']}")

        # Optional: show middle slice of difference mask
        # mid_slice = result['difference_mask'].shape[2] // 2
        # st.image(result['difference_mask'][:, :, mid_slice],
        #          caption="Difference Mask (middle slice)",
        #          use_column_width=True)
        
        
        
        
        # Optional: show middle slice of difference mask
        # mid_slice = result['difference_mask'].shape[2] // 2

        # diff_slice = result['difference_mask'][:, :, mid_slice]

        # # Map values: -1 → 0, 0 → 127, +1 → 255 (for safe visualization)
        # diff_slice_vis = ((diff_slice + 1) * 127.5).astype("uint8")

        # st.image(
        # diff_slice_vis,
        # caption="Difference Mask (middle slice)",
        # width=500
        # )


    except Exception as e:
        st.error(f"❌ Inference failed:\n{e}")

# -------------------------------
# Dashboard
# -------------------------------
st.header("📊 Patient Dashboard")
visits = db.query(Visit).order_by(Visit.visit_date.asc()).all()

if visits:
    df = pd.DataFrame([{
        "Patient ID": v.patient_id,
        "Date": v.visit_date,
        "Tumor Volume (mm³)": v.tumor_volume,
        "Percent Change (%)": getattr(v, "percent_change", 0.0),
        "Status": v.status
    } for v in visits])

    st.dataframe(df, use_container_width=True)
    # st.subheader("📈 Tumor Volume Trend")
    # st.line_chart(df.set_index("Date")["Tumor Volume (mm³)"])
else:
    st.info("No patient records yet.")

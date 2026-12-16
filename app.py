import datetime
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.database import SessionLocal, Visit, init_db
from backend.demo import demo_case
from backend.visuals import best_slice, difference, html_report, overlay

MODEL_PATH = "models/best_unet_brats_binary.pth"
MODALITIES = ["T1", "ADC", "T2", "FLAIR"]

st.set_page_config(page_title="NeuroTrack · Brain Tumor Progression", page_icon="🧠", layout="wide")
init_db()

# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1250px; }
.hero { background: radial-gradient(1200px 300px at 10% -20%, #38BDF833, transparent),
        linear-gradient(135deg, #17223A 0%, #101827 70%);
        border: 1px solid #24324F; border-radius: 20px; padding: 34px 38px; margin-bottom: 22px; }
.hero h1 { font-size: 2.3rem; margin: 0 0 6px 0; letter-spacing: -0.02em; }
.hero p { color: #94A3B8; font-size: 1.05rem; margin: 0; max-width: 760px; }
.pills { margin-top: 18px; }
.pill { display: inline-block; padding: 6px 12px; margin: 0 8px 8px 0; border-radius: 999px;
        background: #38BDF81A; border: 1px solid #38BDF855; color: #BAE6FD; font-size: 0.85rem; }
.card { background: #17223A; border: 1px solid #24324F; border-radius: 16px; padding: 18px 20px; height: 100%; }
.card .k { color: #94A3B8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: .08em; }
.card .v { font-size: 1.9rem; font-weight: 700; margin-top: 4px; }
.card .s { color: #94A3B8; font-size: 0.85rem; }
.badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 600; font-size: .9rem; }
.legend span { margin-right: 18px; font-size: .9rem; color: #CBD5E1; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
.step { color: #94A3B8; font-size: .9rem; }
.step b { color: #38BDF8; }
.disclaimer { color: #64748B; font-size: .8rem; margin-top: 30px; }
div[data-testid="stFileUploader"] section { padding: 10px; }
button[kind="primary"] { color: #0B1220 !important; font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Loading the 3D U-Net…")
def get_model():
    from backend.model import load_model  # torch is imported only when needed

    return load_model(MODEL_PATH)


def model_available():
    return os.path.exists(MODEL_PATH)


def card(label, value, sub="", color=None):
    style = f"color:{color}" if color else ""
    st.markdown(
        f"<div class='card'><div class='k'>{label}</div><div class='v' style='{style}'>{value}</div>"
        f"<div class='s'>{sub}</div></div>",
        unsafe_allow_html=True,
    )


def status_style(pc):
    if pc > 0:
        return "#F87171", "#F8717122", "Progression"
    if pc < 0:
        return "#34D399", "#34D39922", "Regression"
    return "#94A3B8", "#94A3B822", "Stable"


def detect_modality(filename):
    """Guess the MRI modality from a file name (FLAIR is checked before T1/T2)."""
    n = filename.lower()
    for key, mod in (("flair", "FLAIR"), ("adc", "ADC"), ("t2", "T2"), ("t1", "T1")):
        if key in n:
            return mod
    return None


def save_uploaded_file(uploaded_file, save_dir, filename):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path


def compute_result(mask_pre, mask_post):
    from backend.metrics import tumor_progression

    return tumor_progression(mask_pre, mask_post)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🧠 NeuroTrack")
    st.caption("Brain tumor segmentation and progression tracking from multi-modal MRI.")
    mode = st.radio(
        "Mode",
        ["✨ Interactive demo", "🩻 Analyze my scans"],
        help="The demo uses a synthetic phantom, so you can explore every feature without scans or model weights.",
    )
    st.divider()
    st.markdown("**Patient**")
    patient_id = st.text_input("Patient ID", value="DEMO-001" if mode.startswith("✨") else "")
    st.divider()
    st.markdown(
        "<span class='step'><b>Model</b> · MONAI 3D U-Net<br><b>Input</b> · T1, ADC, T2, FLAIR<br>"
        "<b>Output</b> · tumor mask, volume, change</span>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- hero
st.markdown(
    """
<div class="hero">
  <h1>See how a brain tumor is responding to treatment.</h1>
  <p>Upload a patient's MRI before and after treatment. A 3D U-Net segments the tumor in both,
     measures it, and shows exactly where it grew or shrank, slice by slice.</p>
  <div class="pills">
    <span class="pill">3D U-Net · MONAI</span><span class="pill">4 MRI modalities</span>
    <span class="pill">Slice-by-slice change map</span><span class="pill">Patient timeline</span>
    <span class="pill">One-click report</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

tab_analyze, tab_timeline, tab_how = st.tabs(["Analysis", "Patient timeline", "How it works"])

# ---------------------------------------------------------------- analysis tab
with tab_analyze:
    if mode.startswith("✨"):
        st.info("You're in demo mode: the scans below are a **synthetic phantom**, not patient data.", icon="✨")
        if st.button("Run demo analysis", type="primary", width="stretch") or "result" not in st.session_state:
            mp, vp, mq, vq = demo_case()
            st.session_state.update(
                result=compute_result(mp, mq), mask_pre=mp, mask_post=mq, vol_pre=vp, vol_post=vq,
                demo=True, pid=patient_id or "DEMO-001",
            )
    else:
        if st.session_state.get("demo"):  # leaving demo mode: drop demo results
            for k in ("result", "mask_pre", "mask_post", "vol_pre", "vol_post", "demo", "pid"):
                st.session_state.pop(k, None)
        if not model_available():
            st.warning(
                f"Model weights not found at `{MODEL_PATH}`. Add the trained file to analyze real scans, "
                "or switch to the interactive demo in the sidebar.",
                icon="⚠️",
            )
        st.markdown("Drop the **four MRI files for each scan** (T1, ADC, T2, FLAIR). Modalities are recognised "
                    "from the file names, e.g. `patient01_flair.nii.gz`.")
        c_pre, c_post = st.columns(2, gap="large")
        uploads = {}
        for col, phase, title in [(c_pre, "pre", "Before treatment"), (c_post, "post", "After treatment")]:
            with col:
                st.markdown(f"#### {title}")
                files = st.file_uploader(f"{title} files", type=["nii", "gz"], accept_multiple_files=True,
                                         key=f"{phase}_files", label_visibility="collapsed")
                found, unknown = {}, []
                for f in files or []:
                    m = detect_modality(f.name)
                    if m is None or m in found:
                        unknown.append(f.name)
                    else:
                        found[m] = f
                for m in MODALITIES:
                    uploads[(phase, m)] = found.get(m)
                st.markdown(" ".join(
                    f"<span class='pill' style='{'' if m in found else 'opacity:.35'}'>{'✓ ' if m in found else ''}{m}</span>"
                    for m in MODALITIES), unsafe_allow_html=True)
                if unknown:
                    st.warning("Couldn't tell the modality of: " + ", ".join(unknown) +
                               ". Include T1, ADC, T2 or FLAIR in each file name, one file per modality.")

        ready = all(uploads.values()) and patient_id.strip() and model_available()
        if st.button("Analyze scans", type="primary", width="stretch", disabled=not ready):
            visit_date = datetime.date.today().isoformat()
            base_dir = os.path.join("uploads", "patients", patient_id, visit_date)
            files = {"pre": {}, "post": {}}
            for (phase, m), f in uploads.items():
                files[phase][m] = save_uploaded_file(f, base_dir, f"{phase}_{m}.nii.gz")
            try:
                from backend.inference_progression import infer_with_image

                model = get_model()
                with st.status("Analyzing…", expanded=True) as status:
                    st.write("Segmenting pre-treatment scan")
                    mp, vp = infer_with_image(model, files["pre"])
                    st.write("Segmenting post-treatment scan")
                    mq, vq = infer_with_image(model, files["post"])
                    st.write("Measuring change")
                    result = compute_result(mp, mq)
                    status.update(label="Analysis complete", state="complete")
                db = SessionLocal()
                db.add(Visit(patient_id=patient_id, visit_date=datetime.datetime.now(),
                             tumor_volume=result["volume_post"], percent_change=result["percent_change"],
                             status=result["status"]))
                db.commit()
                db.close()
                st.session_state.update(result=result, mask_pre=mp, mask_post=mq, vol_pre=vp, vol_post=vq,
                                        pid=patient_id, demo=False)
            except Exception as e:  # show a friendly error instead of a traceback
                st.error(f"Analysis failed: {e}")
        elif not patient_id.strip():
            st.caption("Enter a patient ID in the sidebar to enable analysis.")

    # ------------------------------------------------------------ results
    if "result" in st.session_state:
        r = st.session_state.result
        mp, mq = st.session_state.mask_pre, st.session_state.mask_post
        vp, vq = st.session_state.vol_pre, st.session_state.vol_post
        pc = r["percent_change"]
        color, bg, label = status_style(pc)

        st.markdown("### Results")
        a, b, c, d = st.columns(4)
        with a:
            card("Before treatment", f"{r['volume_pre']:,.0f}", "tumor voxels")
        with b:
            card("After treatment", f"{r['volume_post']:,.0f}", "tumor voxels")
        with c:
            card("Change", f"{pc:+.1f}%", "relative to baseline", color)
        with d:
            card("Assessment", f"<span class='badge' style='color:{color};background:{bg}'>{label}</span>",
                 r["status"])

        st.markdown("#### Explore the scans")
        o1, o2, o3 = st.columns([2, 1, 1])
        with o2:
            modality = st.selectbox("Modality", MODALITIES, index=MODALITIES.index("FLAIR"))
        with o3:
            plane = st.selectbox("Plane", ["Axial", "Coronal", "Sagittal"])
        axis = {"Axial": 2, "Coronal": 1, "Sagittal": 0}[plane]
        default = best_slice(mp, mq, axis)
        with o1:
            idx = st.slider("Slice", 0, mp.shape[axis] - 1, default,
                            help="Starts on the slice with the most tumor.")
        show = st.toggle("Show segmentation", value=True)

        i1, i2, i3 = st.columns(3)
        img_pre = overlay(vp[modality], mp, idx, axis, show_mask=show)
        img_post = overlay(vq[modality], mq, idx, axis, show_mask=show)
        img_diff = difference(vq[modality], mp, mq, idx, axis)
        i1.image(img_pre, caption="Before treatment", width="stretch")
        i2.image(img_post, caption="After treatment", width="stretch")
        i3.image(img_diff, caption="Change map", width="stretch")
        st.markdown(
            "<p class='legend'><span><i class='dot' style='background:#38BDF8'></i>Segmented tumor</span>"
            "<span><i class='dot' style='background:#F87171'></i>New tumor</span>"
            "<span><i class='dot' style='background:#34D399'></i>Resolved</span>"
            "<span><i class='dot' style='background:#A78BFA'></i>Unchanged</span></p>",
            unsafe_allow_html=True,
        )

        area_pre = mp.sum(axis=tuple(i for i in range(3) if i != axis))
        area_post = mq.sum(axis=tuple(i for i in range(3) if i != axis))
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=area_pre, name="Before", line=dict(color="#94A3B8")))
        fig.add_trace(go.Scatter(y=area_post, name="After", line=dict(color="#38BDF8"), fill="tonexty",
                                 fillcolor="#38BDF822"))
        fig.add_vline(x=idx, line_dash="dot", line_color="#E5ECF6")
        fig.update_layout(title="Tumor area per slice", height=260, margin=dict(l=10, r=10, t=40, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          xaxis_title=f"{plane} slice", yaxis_title="voxels", legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")

        pid = st.session_state.get("pid", "patient")
        report = html_report(pid, r, overlay(vp["FLAIR"], mp, default, axis),
                             overlay(vq["FLAIR"], mq, default, axis),
                             difference(vq["FLAIR"], mp, mq, default, axis), demo=st.session_state.get("demo", False))
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download report (HTML)", report, file_name=f"report_{pid}.html",
                           mime="text/html", width="stretch")
        csv = pd.DataFrame([{"patient_id": pid, "volume_pre": r["volume_pre"], "volume_post": r["volume_post"],
                             "percent_change": pc, "status": r["status"]}]).to_csv(index=False)
        d2.download_button("⬇️ Download measurements (CSV)", csv, file_name=f"measurements_{pid}.csv",
                           mime="text/csv", width="stretch")

# ---------------------------------------------------------------- timeline tab
with tab_timeline:
    if mode.startswith("✨"):
        dates = pd.date_range(end=datetime.date.today(), periods=5, freq="45D")
        df = pd.DataFrame({"Patient ID": "DEMO-001", "Date": dates,
                           "Tumor Volume": [16500, 15200, 13100, 13400, 17000],
                           "Percent Change (%)": [0, -7.9, -13.8, 2.3, 26.9]})
        st.caption("Sample timeline for the demo patient (synthetic values).")
    else:
        db = SessionLocal()
        visits = db.query(Visit).order_by(Visit.visit_date.asc()).all()
        db.close()
        df = pd.DataFrame([{"Patient ID": v.patient_id, "Date": v.visit_date, "Tumor Volume": v.tumor_volume,
                            "Percent Change (%)": v.percent_change, "Status": v.status} for v in visits])
    if df.empty:
        st.info("No visits recorded yet. Analyze a patient's scans to start their timeline.")
    else:
        pick = st.selectbox("Patient", sorted(df["Patient ID"].unique()))
        sub = df[df["Patient ID"] == pick]
        fig = go.Figure(go.Scatter(x=sub["Date"], y=sub["Tumor Volume"], mode="lines+markers",
                                   line=dict(color="#38BDF8", width=3), marker=dict(size=10)))
        fig.update_xaxes(type="date", tickformat="%d %b %Y")
        fig.update_layout(title=f"Tumor volume over time · {pick}", height=360,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          yaxis_title="tumor voxels", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(sub, width="stretch", hide_index=True)

# ---------------------------------------------------------------- how it works
with tab_how:
    st.markdown(
        """
**1. Upload.** Four MRI modalities (T1, ADC, T2, FLAIR) for each scan, in NIfTI format.

**2. Preprocess.** Each volume is clipped, resized to 128×128×128 and scaled to 0–1, then the four are stacked as channels.

**3. Segment.** A MONAI 3D U-Net (channels 16→256, residual units) predicts a tumor mask using sliding-window inference over 96³ patches.

**4. Compare.** Tumor size is measured in both scans; the change map shows new, resolved and unchanged tumor voxel by voxel.

**5. Track.** Every analysis is saved as a visit, building a timeline per patient.
"""
    )
    st.markdown(
        "**Known limitations:** sizes are voxel counts in the resampled 128³ space (not true mm³); "
        "scans are not co-registered; binary tumor mask only; the assessment is not a clinical criterion such as RANO."
    )

st.markdown(
    "<p class='disclaimer'>Research software for education and portfolio purposes. Not a medical device and not "
    "intended for diagnosis or treatment decisions.</p>",
    unsafe_allow_html=True,
)

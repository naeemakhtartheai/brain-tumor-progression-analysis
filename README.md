🧠 Brain Tumor Progression Analysis System



A Streamlit-based medical imaging application for brain tumor progression analysis using multi-modal MRI scans and deep learning (3D U-Net with MONAI).

This system automatically segments brain tumors, computes tumor volume, and evaluates progression or regression by comparing pre-treatment and post-treatment MRI scans.

 Key Features

 Multi-modal MRI input (T1, ADC, T2, FLAIR)

 3D U-Net tumor segmentation (MONAI + PyTorch)

 Tumor volume estimation (mm³)

 Progression analysis

Progression (tumor growth)

Regression (tumor shrinkage)

Stable disease



🗄 Patient visit tracking with database





🏗 Project Structure
.
├── app.py                         # Streamlit frontend
├── backend/
│   ├── model.py                   # Model loader
│   ├── inference_progression.py   # Preprocessing & inference logic
│   └── database.py                # Database models
├── models/
│   └── best_unet_brats_binary.pth # Trained 3D U-Net model
├── uploads/
│   └── patients/                  # Uploaded MRI scans
├── requirements.txt
└── README.md

Input Data

Each patient visit requires 8 MRI files in NIfTI format:

Scan Type	Modalities
Pre-treatment	T1, ADC , T2, FLAIR
Post-treatment	T1, ADC , T2, FLAIR

✔ Supported formats: .nii, .nii.gz

⚙️ Installation
1️⃣ Clone the repository
git clone https://github.com/your-username/brain-tumor-progression.git
cd brain-tumor-progression

2️⃣ Create a virtual environment
python -m venv venv
source venv/bin/activate      # Linux / macOS
venv\Scripts\activate         # Windows

3️⃣ Install dependencies
pip install -r requirements.txt

🚀 Run the Application
streamlit run app.py


The app will open automatically in your browser.
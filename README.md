# Reliable Skin-Lesion Triage System (HAM10000)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)

An educational machine-learning screening and triage prototype for pigmented skin lesions evaluated on the **HAM10000** dataset (10,015 images, 7,470 unique physical lesions).

Developed as part of the **AI4003 Applied Machine Learning (Complex Engineering Problem)** course at the Department of Artificial Intelligence, National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad.

---

## ⚠️ Medical & Educational Disclaimer
> **IMPORTANT:** This project is an **academic research prototype only**. It is **NOT** a certified medical device (FDA/CE) and must **NEVER** be used for clinical diagnosis, medical evaluation, or treatment decisions for real patients.

---

## 🔍 Key Highlights & Features
1. **Leakage-Safe Splitting:** Strict grouping by `lesion_id` ensures multiple photographs of the same mole (~1,956 lesions have >1 image) never appear across both train and test splits.
2. **Tempered Class Weighting ($p = 0.5$):** Mitigates extreme class imbalance (`nv` is 67%, while `df` is only 1.1%) without suffering gradient destabilization seen in standard inverse-frequency weighting ($p = 1.0$).
3. **Calibrated Confidence & Selective Deferral ($\tau = 0.65$):** Achieves low Expected Calibration Error ($\text{ECE} = 0.0368$). The system safely says *"I am not sure"* when top confidence is below 0.65, referring the case to a dermatologist and boosting accuracy on retained cases to **88.07%**.
4. **Lightweight & CPU-Compliant:** Uses a compact ResNet-18 model checkpoint (**42.73 MiB**, $\le 100\text{ MB}$ limit) that executes in **~14 ms** raw CPU inference (~194 ms with Grad-CAM).
5. **Interactive Streamlit Web App:** Features single-image upload, graceful validation handling, real-time Grad-CAM saliency heatmaps, and full 7-class probability distributions.

---

## 📊 System Architecture & 3-Way Triage Rule

```
[ Uploaded Skin Lesion Image ]
              │
              ▼
   [ Preprocessing & Norm ]
              │
              ▼
    [ ResNet-18 Inference ] ───► Softmax Probabilities (7 Classes)
              │
              ├─► Top Confidence < 0.65? ──► [ DEFERRED: "Uncertain - Review by Doctor" ]
              │
              ├─► Class ∈ {mel, bcc, akiec}? ──► [ REFERRED: "High-Concern Lesion" ]
              │
              └─► Else ───────────────────► [ NOT REFERRED: "Routine Monitoring" ]
```

---

## 📂 Project Directory Structure

```text
SkinLesionTriage/
├── app/
│   ├── app.py                   # Streamlit web application
│   └── README.md                # App-specific documentation
├── data/
│   ├── processed/               # Leakage-safe grouped split CSVs (train, val, test)
│   └── raw/
│       ├── HAM10000_metadata.csv # Benchmark lesion metadata
│       └── images/              # (Ignored from git) Place HAM10000 .jpg images here
├── models/
│   ├── resnet18_ham10000.pt     # Locked final ResNet-18 triage model (42.73 MB)
│   ├── image_baseline_resnet18.pth
│   ├── metadata_baseline_rf.pkl
│   ├── multimodal_model.pth
│   └── novel_weighted_model.pth
├── reports/
│   ├── AI4003_CEP_Project_Report.pdf  # Final IEEE conference paper (4-page PDF)
│   ├── VIVA_AND_PRESENTATION_GUIDE.md # Detailed study guide & viva answers
│   └── figures/                 # Learning curves & evaluation plots
├── report_overleaf/             # Full LaTeX source ready for Overleaf upload
├── scripts/
│   └── audit_splits.py          # Verification script for split sizes & zero leakage
├── src/
│   ├── Task B/data_split.py     # Grouped train/val/test data splitter
│   ├── Task C/                  # Baselines (image, metadata, multimodal, curves)
│   ├── Task D/train_weighted_model.py # Ablation of class weighting power p
│   ├── Task E/actual_run.py     # Evaluation, ECE calibration & stress test
│   └── Task F/system_check.py   # Failure chain & dependency checks
├── requirements.txt             # Python dependencies
└── README.md
```

---

## 🚀 Quickstart & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/SkinLesionTriage.git
cd SkinLesionTriage
```

### 2. Create a Virtual Environment & Install Requirements
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Launch the Streamlit Web Application
The locked model (`models/resnet18_ham10000.pt`) is already pre-trained and included:
```bash
streamlit run app/app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser, upload any dermoscopic skin image, and test the triage decision and Grad-CAM explanations on CPU.

---

## 🧪 Reproducing Experiments & Evaluation

* **Audit Split Hygiene:**
  ```bash
  python scripts/audit_splits.py
  ```
* **Run Model Evaluation & Calibration (Task E):**
  ```bash
  python "src/Task E/actual_run.py"
  ```
* **Run System & Pipeline Checks (Task F):**
  ```bash
  python "src/Task F/system_check.py"
  ```

---

## 📄 Final Report & Documentation
* **Compiled PDF Paper:** [reports/AI4003_CEP_Project_Report.pdf](reports/AI4003_CEP_Project_Report.pdf)
* **LaTeX Source (Overleaf):** [report_overleaf/main.tex](report_overleaf/main.tex)
* **Viva & Presentation Guide:** [reports/VIVA_AND_PRESENTATION_GUIDE.md](reports/VIVA_AND_PRESENTATION_GUIDE.md)

---

## 👥 Authors
* **Jamal Nasir** (Roll No: 23i-6196)
* **Shahzeb Niaz** (Roll No: 22i-2152)

*Department of Artificial Intelligence, FAST-NUCES, Islamabad*

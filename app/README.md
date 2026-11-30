# Skin-Lesion Triage Web Application (Part G)

## Overview
This Streamlit web application serves as the front-end prototype for the **Reliable Skin-Lesion Triage System** (AI4003 Applied Machine Learning, CEP Fall 2026).

It runs **strictly on CPU** using the final locked model (`../models/resnet18_ham10000.pt`, 42.73 MiB) and applies the validation-tuned deferral threshold (`0.65`) from Task E.

## Features Implemented (Checklist for Part G)
- **Image Upload + Optional Metadata (G.i):** Users can upload any skin-lesion image and optionally enter Age, Sex, and Body Location (or leave them blank).
- **Clear Triage Output (G.ii):**
  - Predicted lesion type & confidence score
  - Probabilities for all 7 HAM10000 classes (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`)
  - Explicit 3-way decision: **REFERRED** (high-concern), **DEFERRED** (confidence < 0.65), or **NOT REFERRED** (confident benign)
  - Real-time **Grad-CAM heatmap** visual explanation
  - CPU execution latency (in milliseconds)
  - Clear educational / non-medical use disclaimer
- **Robust Error Handling & CPU Compliance (G.iii):** Rejects non-image or corrupted files gracefully without crashing and runs on CPU in ~194 ms.

## How to Run Locally
From the `SkinLesionTriage_share` folder:
```bash
.venv\Scripts\streamlit.exe run app\app.py
```
Or if using a standard Python environment:
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

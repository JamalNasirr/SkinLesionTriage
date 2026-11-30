# Complete Viva & Presentation Study Guide — Skin-Lesion Triage Project (AI4003 CEP)

This guide explains **every single part of your codebase**, **what each term means**, **why you made each design choice**, and **how to answer tough viva questions** without getting stuck.

---

## 1. The Core Problem & What Your System Actually Does

### What is the clinical problem?
Primary-care clinics don't have enough dermatologists to examine every pigmented skin spot (lesion). We built an **educational screening & triage prototype** (NOT a medical device) using the **HAM10000** dataset (`10,015` dermoscopic images + patient metadata).

### What are the 7 lesion classes?
HAM10000 has 7 classes, split into two risk groups:
* **High-Concern Group (3 classes — missing these is dangerous):**
  1. `mel` — Melanoma (`1,113` images, 11.1%)
  2. `bcc` — Basal Cell Carcinoma (`514` images, 5.1%)
  3. `akiec` — Actinic Keratoses / Bowen's Disease (`327` images, 3.3%)
* **Lower-Concern / Benign Group (4 classes):**
  4. `nv` — Melanocytic Nevi (`6,705` images, 67.0%) — *massive majority class*
  5. `bkl` — Benign Keratosis-like Lesions (`1,099` images, 11.0%)
  6. `vasc` — Vascular Lesions (`142` images, 1.4%) — *rare*
  7. `df` — Dermatofibroma (`115` images, 1.1%) — *rarest*

### How does the 3-way triage decision work? (In `app/app.py` -> `get_triage_decision`)
For every uploaded image, the model outputs 7 probabilities (via `softmax`) that sum to `1.0`. Let `top_class` be the highest-probability class and `top_conf` be its probability:
1. **If `top_conf < 0.65`** $\rightarrow$ **DEFERRED** (*"I am not sure — send to dermatologist"*).
2. **Else if `top_class` is in `{mel, bcc, akiec}`** $\rightarrow$ **REFERRED** (*"High-concern lesion — send to dermatologist"*).
3. **Else** $\rightarrow$ **NOT REFERRED** (*"Confident benign lesion — routine monitoring"*).

### Two key triage metrics (from the CEP PDF):
* **Referral Rate** = $(\text{Referred} + \text{Deferred}) / \text{All Lesions}$
  * Note: In `task_e_simple.txt`, "Refer" (`20.22%`) specifically measures the **deferral rate** (`conf < 0.65`). When you also include confident high-concern predictions (`mel`, `bcc`, `akiec` with `conf >= 0.65`), the **total clinical referral rate** is `30.87%`.
* **Referral Sensitivity** = $\text{Referred High-Concern Lesions} / \text{All High-Concern Lesions}$
  * At $\tau = 0.65$, this is **78.80%** (up from **62.66%** if you didn't defer uncertain cases).

---

## 2. File-by-File Map of Your Codebase

| File | Task | What It Does | Key Output / Saved File |
|---|---|---|---|
| `src/Task B/data_split.py` | Task B | Checks image-to-CSV match & does `GroupShuffleSplit` by `lesion_id` with `assert` leakage checks. | `data/processed/{train,val,test}_split.csv` |
| `scripts/audit_splits.py` | Task B | Prints exact split sizes, lesion overlaps (0), class distributions, and missing values. | Console audit output |
| `src/Task C/dataset.py` | Task C | PyTorch `Dataset` loading RGB images and mapping the 7 `dx` strings to indices `0..6`. | Used by Task C image scripts |
| `src/Task C/train_metadata_baseline.py` | Task C | Trains a 100-tree `RandomForestClassifier` on `age`, `sex`, `localization` using train-only preprocessing. | `models/metadata_baseline_rf.pkl` |
| `src/Task C/train_image_baseline.py` | Task C | Trains ImageNet-pretrained **ResNet-18** for 3 epochs (`Adam`, `lr=0.001`, unweighted CE). | `models/image_baseline_resnet18.pth` |
| `src/Task C/train_multimodal.py` | Task C | Fuses ResNet-18 512-d embeddings + preprocessed tabular features into a 128-unit MLP (`Dropout(0.3)`). | `models/multimodal_model.pth` |
| `src/Task C/plot_learning_curves.py` | Task C | Plots train/val accuracy & loss over epochs 1–3 and diagnoses early overfitting at Epoch 3. | `reports/figures/learning_curves.png` |
| `src/Task D/train_weighted_model.py` | Task D | Controlled ablation of class-weighting power $p \in \{0.0, 0.5, 1.0\}$ across seeds `42` and `123`. | `models/novel_weighted_model.pth`, `reports/task_d_ablation.txt` |
| `src/Task E/actual_run.py` | Task E | Trains final locked ResNet-18 (5 epochs, $p=0.5$, `AdamW`, `lr=3e-4`) on 70/15/15 grouped split; runs ECE, threshold selection, & lighting stress test. | `models/resnet18_ham10000.pt`, `reports/task_e_simple.txt` |
| `src/Task E/stress_test.py` | Task E | Reusable module for ECE, threshold picking, referral curve, and synthetic brightness/contrast stress. | Imported / standalone helper |
| `src/Task F/system_check.py` | Task F | Verifies checkpoint existence, softmax sum == 1.0, and raw `[0,1]` vs normalized tensor shift (`max_diff=0.3433`). | `reports/task_f_systems.txt` |
| `app/app.py` | Task G | CPU-only Streamlit web app with upload validation, optional metadata, 7-class probs, 3-way decision, & real-time Grad-CAM. | Interactive web UI |

---

## 3. Deep Dive: "What Is That Thing & Why Did We Do It?"

### A. Why `lesion_id` Grouping Instead of a Normal Train/Test Split? (`Task B`)
* **What happened:** HAM10000 has `10,015` images, but only `7,470` unique physical moles (`lesion_id`). `1,956` moles were photographed multiple times (up to 6 times from slightly different angles/zooms).
* **Why it matters:** A normal `train_test_split` splits by row (`image_id`), putting one photo of Mole #123 in training and another photo of Mole #123 in testing. The CNN memorizes that mole's exact shape/skin texture and scores artificially high—that's **data leakage**.
* **How we proved it didn't leak:** `GroupShuffleSplit` + Python `assert set(train['lesion_id']).isdisjoint(set(val['lesion_id']))` (and same for train-test, val-test). Overlap = **0**.

### B. Why Fit Preprocessing on Training Data Only? (`Task C.iii`)
* **What we used:**
  * For `age` (numeric): `SimpleImputer(strategy='median')` $\rightarrow$ `StandardScaler()`.
  * For `sex` & `localization` (categorical): `SimpleImputer(strategy='constant', fill_value='missing')` $\rightarrow$ `OneHotEncoder(handle_unknown='ignore')`.
* **Why train-only?** If you compute the median age or scaling mean/std across the *whole* dataset, information from the validation/test set leaks into training. Also, `handle_unknown='ignore'` ensures that if a test/app user enters a category not seen in training, the encoder outputs all zeros instead of crashing.

### C. Why Did We Pick ResNet-18 Over ResNet-50 / EfficientNet / Ensembles? (`Requirement R5`)
* **Requirement R5** says the final model must run **on a CPU only**, take **at most 1 second per lesion**, and have a **model file at most 100 MB**.
* Top ISIC 2018 challenge solutions use huge multi-CNN ensembles (>500 MB, GPU-only).
* **ResNet-18** has `11,180,103` parameters, its checkpoint (`resnet18_ham10000.pt`) is **42.73 MiB** ($\le 100\text{ MB}$), raw CPU inference takes **14.18 ms**, and full end-to-end inference + Grad-CAM in the Streamlit app takes **~194 ms** ($\le 1,000\text{ ms}$).

### D. Why Does the Final Locked Model Ignore Metadata? (`Requirement R4`)
* We *did* test metadata-only (`RandomForestClassifier`) and multimodal fusion (`MultimodalSkinModel` in `train_multimodal.py`).
* However, Requirement R4 states patient details (`age`, `sex`, `localization`) may be missing at triage time. Rigid multimodal concatenation can degrade or fail when fields are blank. By locking the final checkpoint (`resnet18_ham10000.pt`) to dermoscopic images only while keeping metadata optional in the Streamlit UI, we guarantee a **0% crash rate** and consistent predictions regardless of missing patient details.

### E. What Is Tempered Class Weighting & Why Did `p = 1.0` Fail? (`Task D` — Novel Contribution)
* **The Formula:**
  $$w_c = \left(\frac{N}{K \cdot n_c}\right)^p$$
  where $N$ = total training samples, $K = 7$ classes, and $n_c$ = samples in class $c$.
* **What the 3 values of $p$ mean:**
  * `p = 0.0` (**Unweighted**): Every class has weight `1.0`. The model focuses on `nv` (67% of data) $\rightarrow$ high accuracy (**74.00%**), low Macro-F1 (**0.3607**).
  * `p = 1.0` (**Full Inverse-Frequency**): Rare classes like `df` (1.1%) get a massive weight (~12.7x `nv`). In a short 2-epoch run, those huge gradients destabilize training $\rightarrow$ accuracy crashed to **56.40%** and Macro-F1 even dropped to **0.3240**.
  * `p = 0.5` (**Tempered / Square-Root**): Takes the square root of the inverse frequency ratio. Rare classes still get boosted (~3.5x instead of ~12.7x), without blowing up gradients $\rightarrow$ Macro-F1 jumped to **0.3969** in the 2-epoch ablation, and reached **79.84% test accuracy / 0.6122 Macro-F1** when trained for 5 epochs with `AdamW` + augmentation in `actual_run.py`.

### F. What Is ECE (Expected Calibration Error)? (`Task E` / `Requirement R3`)
* **Plain-English Meaning:** If a model says *"I am 80% sure"* across 100 images, it should be right on ~80 of them. If it's only right on 50 of them, it's overconfident (badly calibrated).
* **How it's computed (`ece_score` in `actual_run.py`):** Predictions are grouped into 10 confidence bins (`[0.0, 0.1]`, ..., `(0.9, 1.0]`). In each bin, we take $|\text{actual accuracy} - \text{average confidence}|$ weighted by the fraction of samples in that bin.
* **Our Result:** Val ECE = **0.0516**, Test ECE = **0.0368** (3.68% — beats our $\le 5\%$ target without even needing post-hoc temperature scaling!). Under heavy brightness/contrast stress, ECE worsens to **0.0622**.

### G. What Is Expected Clinical Cost `Cost(r)`? (`Requirement R2`)
* **Formula:**
  $$\text{Cost}(r) = \frac{r \cdot \text{FN} + \text{FP}}{N}$$
  where $\text{FN}$ = missed high-concern lesions (not referred), $\text{FP}$ = benign lesions unnecessarily referred, and $r$ = how many times worse a missed cancer is than an unnecessary referral.
* Because nobody knows the exact value of $r$, we tested $r \in \{5, 10, 20, 50\}$:
  * **No deferral ($\tau=0.0$):** `FN = 118, FP = 85` $\rightarrow$ `Cost(10) = 0.8361`, `Cost(20) = 1.6160`.
  * **With deferral ($\tau=0.65$):** `FN = 67, FP = 218` $\rightarrow$ `Cost(10) = 0.5869`, `Cost(20) = 1.0297`.
  * Deferring at `0.65` **lowers expected clinical cost across every single value of $r$**!

### H. What Is Grad-CAM & What Does It NOT Prove? (`Task E.iv` & `app/app.py`)
* **How it works (`compute_gradcam`):** Hooks into ResNet-18's last convolutional layer (`model.layer4[-1]`), computes the gradient of the predicted class score with respect to those `7x7` feature maps, averages the gradients spatially (Global Average Pooling) to get channel weights, takes a weighted sum of the activation maps, applies `ReLU`, and upsamples to `224x224`.
* **Why we use it:** To check for **shortcut learning** (Bissoto et al., 2019 showed CNNs can cheat by looking at rulers, ink marks, hair, or dark circular vignettes instead of the mole).
* **What it does NOT prove:** Grad-CAM only shows *where* spatially the network looked. It does **not** prove the network is using valid clinical reasoning (like asymmetry or border irregularity) or rule out subtle color/lighting biases.

### I. What Are the "One Mistake Spoils Everything" Checks? (`Task F` / `system_check.py`)
1. **Normalization mismatch:** Forgetting `transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` and feeding raw `[0, 1]` tensors shifts softmax probabilities by **`max_diff = 0.3433`**, which ruins the `0.65` threshold.
2. **Image-level splitting:** Breaking `lesion_id` grouping leaks duplicate views of the same mole into test data.
3. **Fitting preprocessing on all data:** Leaks test distribution statistics into training.

---

## 4. Tough Viva Questions & Ready-to-Use Answers

**Q1: Why are there two different split sizes in your repo (`6412/1579/2024` in Task B and `7009/1493/1513` in Task E)?**
> "In Task B/C/D we used `sklearn.model_selection.GroupShuffleSplit` twice with `test_size=0.2` (which gives 64% train, 16% val, 20% test). In Task E (`actual_run.py`), we wrote a deterministic 70/15/15 `lesion_id`-grouped split (`seed=42`) so validation and test were balanced at ~15% each (`1,493` and `1,513` images). Both splits enforce 0 `lesion_id` overlap."

**Q2: Your melanoma (`mel`) recall is only 42.44%. Isn't that dangerous?**
> "Yes—on raw predictions without deferral, 61 out of 172 melanomas were misclassified as `nv` and 31 as `bkl`. That's why we don't rely on raw argmax predictions alone: adding our $\tau=0.65$ confidence deferral catches low-confidence mistakes and raises high-concern referral sensitivity from **62.66%** to **78.80%**. Even then, this is strictly an educational prototype and not safe for real clinical use."

**Q3: Why did `Task D` only run for 2 epochs, while `Task E` ran for 5 epochs?**
> "Task D was a controlled ablation across 3 weighting powers (`0.0`, `0.5`, `1.0`) and 2 random seeds (`42`, `123` — 6 full training runs total), so we kept it at 2 epochs to compare the weighting strategies fairly on our local RTX 4050 GPU. Once `p=0.5` won on Macro-F1, we trained the final locked model in Task E for 5 epochs with `AdamW` (`lr=3e-4`) and data augmentation."

**Q4: What happens if someone uploads a `.txt` or `.pdf` file or leaves Age/Sex/Location blank in your Streamlit app?**
> "It will not crash. `validate_and_load_image()` uses `PIL.Image.verify()` inside a `try/except` block to catch `UnidentifiedImageError` and display a clean error message. Blank or non-numeric metadata is safely ignored with a warning, and because the locked model predicts from the dermoscopic image alone, triage still runs in ~194 ms on CPU."

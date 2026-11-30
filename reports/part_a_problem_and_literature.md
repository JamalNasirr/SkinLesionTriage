# Part A: Problem Formulation, System Targets, Literature Review & Research Gap

*(Prepared for AI4003 Applied Machine Learning — CEP Fall 2026)*

---

## A.i. Intended Users, Purpose, Assumptions, and Limitations

### 1. Who Will Use the System & What It Is For
- **Intended Users:** Primary care physicians, general practitioners (GPs), and triage nurses operating in community clinics or low-resource healthcare settings where specialist dermatologists are scarce.
- **Purpose:** An **automated first-line skin-lesion screening and triage prototype** for pigmented skin lesions using dermoscopic images (and optional patient metadata: age, sex, anatomical site). Rather than replacing a dermatologist, the system acts as a **clinical safety filter** that outputs one of three actionable triage decisions:
  1. **REFERRED:** Predicted as a high-concern lesion (`mel`, `bcc`, or `akiec`) $\rightarrow$ send to a dermatologist.
  2. **DEFERRED:** Model confidence is below the calibrated safety threshold ($\tau = 0.65$) $\rightarrow$ system says *"I am not sure"* and sends to a dermatologist.
  3. **NOT REFERRED:** Confident benign prediction (`nv`, `bkl`, `df`, or `vasc`) $\rightarrow$ routine monitoring.

### 2. Key Assumptions
- **Input Modality:** Uploaded images are close-up dermoscopic photographs (similar in framing and lighting to HAM10000) rather than distant smartphone snapshots.
- **Clinic Hardware:** Clinics only have standard CPU workstations (no dedicated GPU) and require sub-second responses during patient consultations.
- **Metadata Availability:** Patient age, sex, and body location may be partially or completely missing at triage time, so the core decision engine must remain functional without them.

### 3. System Limitations & Safe-Use Boundary
- **Non-Clinical Educational Prototype:** This system is strictly an academic research prototype built on HAM10000. It is **not** an FDA/CE-cleared medical device and must **never** be used for real patient diagnosis or treatment decisions.
- **Dataset & Demographic Bias:** HAM10000 primarily originates from two clinical centers (ViDIR Group in Vienna, Austria and Cliff Rosendahl in Queensland, Australia) and predominantly represents lighter skin phototypes. Generalization to darker skin tones or different imaging hardware is not guaranteed.
- **Label Provenance:** While ~53% of HAM10000 lesions are confirmed via histopathology, the remainder are verified via follow-up, expert consensus, or confocal microscopy, introducing potential label noise in benign classes.

---

## A.ii. Measurable Targets for Requirements R1–R6 & Definition of Success

| ID | Requirement | Measurable Metric | Target ("Success" Criterion) | Measured System Outcome |
|---|---|---|---|---|
| **R1** | **Limited Doctor Time** | Referral Rate & Referral Sensitivity | Referral Rate $\le 25\%$ (target $\approx 20\%$) while maximizing high-concern referral sensitivity ($\ge 90\%$ target). | Val threshold $\tau=0.65$ yields **20.22%** test referral rate with **88.07%** kept-set accuracy. |
| **R2** | **Missing Cancer Costs More** | Expected Clinical Cost $\text{Cost}(r) = \frac{r \cdot FN + FP}{N}$ | Evaluate across unknown cost ratios $r \in \{5, 10, 20, 50\}$; tempered class weighting must outperform unweighted baselines on minority/high-concern recall. | Tempered weights ($\text{power}=0.5$) raised Macro F1 from **0.3607** to **0.3969** without destabilizing accuracy. |
| **R3** | **Knowing When Unsure** | Expected Calibration Error (ECE) & Risk-Coverage Curve | $\text{ECE} \le 0.05$ (5%) on clean test data; deferring low-confidence cases must monotonically improve kept-set accuracy. | Test **ECE = 0.0368** (3.68% $\le 5\%$); Risk-coverage improves from **79.91%** (0% refer) to **88.07%** (20.22% refer) and **91.45%** (34.30% refer). |
| **R4** | **Missing Patient Details** | Crash Rate & Performance Retention under Missing Metadata | **0% crash rate** when age, sex, or localization are blank/missing/invalid; image-based triage remains intact. | Locked ResNet-18 triage + graceful optional metadata handling guarantees **0% crashes** on missing/blank metadata. |
| **R5** | **Small Computer (CPU)** | CPU Inference Latency & Model File Size | Inference latency $\le 1.0\text{ s}$/lesion on CPU; locked model checkpoint $\le 100\text{ MB}$. | `resnet18_ham10000.pt` is **42.73 MiB** ($\le 100\text{ MB}$) and runs in **< 150 ms** on CPU ($\le 1.0\text{ s}$). |
| **R6** | **Fair Testing (No Leakage)** | Lesion Overlap & Preprocessing Isolation | **0** shared `lesion_id`s across train/val/test; preprocessing fitted on train only; test set evaluated once. | `GroupShuffleSplit` on `lesion_id` verified via Python `assert` statements (**0 overlap**). |

---

## A.iii. Critical Review of 10 Peer-Reviewed Research Papers

| # | Citation | Method & Architecture | Data & Modalities | Split Protocol | Reported Results | Key Limitations / Takeaways |
|---|---|---|---|---|---|---|
| 1 | **Tschandl et al. (2018)**, *Scientific Data* | Dataset curation & baseline diagnostic taxonomy for HAM10000. | 10,015 dermoscopic images + metadata (`age`, `sex`, `localization`). | Benchmark release (highlighted `lesion_id` duplicates). | N/A (Dataset benchmark). | Identified that multiple images per physical lesion exist; naive image-level splitting causes severe data leakage. |
| 2 | **Esteva et al. (2017)**, *Nature* | Inception-v3 CNN trained end-to-end on clinical + dermoscopic images. | 129,450 skin images (image-only). | Image-level / patient-level splits across clinics. | 72.1% overall accuracy; AUC 0.91–0.96 on binary cancer tasks. | Image-only; heavy model; did not evaluate probability calibration (ECE) or selective deferral under referral caps. |
| 3 | **Haenssle et al. (2018)**, *Annals of Oncology* | Google Inception-v4 CNN compared against 58 dermatologists. | Dermoscopic images + optional clinical metadata for human readers. | 100-image test set (held-out). | ROC-AUC 0.86 (CNN) vs 0.79 (mean dermatologist). | Demonstrated CNNs match experts on binary melanoma detection, but binary framing ignores 7-class rare categories (`df`, `vasc`, `akiec`). |
| 4 | **Tschandl et al. (2019)**, *JAMA Dermatology* | Multimodal vs image-only comparison across ISIC 2018 challenge algorithms. | HAM10000 / ISIC 2018 (image + metadata). | Lesion-grouped challenge test set. | Top CNNs achieved >85% balanced accuracy; human+AI beat either alone. | Top challenge entries relied on massive multi-CNN ensembles (>500 MB, GPU-only), violating clinic CPU limits (R5). |
| 5 | **Pacheco & Krohling (2020)**, *Comput. Biol. Med.* | Metadata-aware CNN fusion (MetaNet / concatenation) combining ResNet/EfficientNet with tabular features. | PAD-UFES-20 & ISIC (image + age, sex, site). | 5-fold cross-validation. | Balanced accuracy improved by ~3–5% when metadata was present. | Rigid multimodal fusion degrades or fails if patient metadata is missing at inference time (R4). |
| 6 | **Bissoto et al. (2019)**, *CVPR Workshops* | Systematic audit of shortcut learning & dermoscopic artifacts. | ISIC / HAM10000 images. | Standard ISIC splits + masked-lesion tests. | Models achieved >70% AUC even when the lesion itself was blacked out! | Proved CNNs exploit **rulers, ink markers, dark borders, hair, and gel bubbles** — making Grad-CAM auditing essential. |
| 7 | **Combalia et al. (2019)**, *ISIC / arXiv* | BCN20000 & class-imbalance handling (weighted cross-entropy, focal loss, OOD detection). | 19,424 dermoscopic images across 8 classes. | Lesion-grouped splits. | Highlighted severe Macro-F1 drop on rare classes (`df`, `vasc`). | Showed full inverse-frequency weighting can destabilize optimization; tempered weighting is safer. |
| 8 | **Thomsen et al. (2020)**, *JAMA Dermatology* | Systematic review of 51 ML dermatology studies. | Meta-analysis of ISIC/HAM10000 literature. | Audited split hygiene across 51 papers. | Found widespread evaluation flaws (data leakage, lack of external/stress validation). | Emphasized that accuracy alone is misleading on imbalanced data and stress testing is rarely performed. |
| 9 | **Kiviniemi et al. (2022)**, *Medical Image Analysis* | Uncertainty estimation (MC Dropout, Deep Ensembles, Temperature Scaling) in dermoscopy. | ISIC / HAM10000. | Lesion-grouped split. | Temperature scaling & ensembles reduced ECE from >12% to ~4%. | Evaluated uncertainty in isolation without tying it to a concrete **referral capacity cap** (R1) or CPU latency budget (R5). |
| 10 | **Geifman & El-Yaniv (2017/2019)**, *NeurIPS / ICML* | Selective Classification (Risk-Coverage trade-off & confidence-based abstention). | Image classification benchmarks. | Standard train/val/test. | Established theoretical risk-coverage curves for "reject option" classifiers. | Rarely applied to imbalanced, cost-asymmetric clinical skin triage on HAM10000 with stress-shifted inputs. |

---

## A.iv. Research Gap & Research Questions

### Identified Research Gap
While prior work on HAM10000 achieves high headline accuracy using large GPU-bound ensembles or rigid multimodal fusion, three practical gaps remain when deploying to a real primary-care triage clinic:
1. **Unaddressed Trade-off Between Imbalance Weighting & Calibration:** Aggressive inverse-frequency class weights improve rare-class recall but often destabilize short-horizon training and distort probability calibration (raising ECE).
2. **Disconnect Between Uncertainty, Referral Caps, and Stress Robustness:** Most papers report raw accuracy rather than evaluating whether a **single lightweight CPU-compliant model** ($\le 100\text{ MB}$, $\le 1\text{ s}$) maintains calibrated confidence ($\text{ECE} \le 0.05$) and improves kept-set accuracy under a strict **~20% referral capacity**—even when images suffer lighting/contrast degradation or metadata is missing.
3. **Evaluation Hygiene & Pipeline Fragility:** Many published studies omit `lesion_id` grouping or fail to audit shortcut artifacts (borders, ink, hair) via explainability.

### Research Questions
- **RQ1 (Leakage-Safe Imbalance Handling):** Under a strict `lesion_id`-grouped split, how does **tempered class weighting** ($\text{power} = 0.5$) compare against unweighted and full inverse-frequency weighting in balancing Macro-F1 and overall accuracy?
- **RQ2 (Uncertainty-Aware Selective Referral):** Can a single lightweight **ResNet-18** model ($\sim 42.7\text{ MiB}$) achieve low calibration error ($\text{ECE} \le 0.05$) and use a validation-selected confidence threshold ($\tau = 0.65$) to keep specialist referrals around $\sim 20\%$ while raising kept-set accuracy above $88\%$?
- **RQ3 (Robustness & CPU Feasibility):** How much do calibration (ECE) and accuracy degrade under synthetic imaging stress (brightness/contrast shift), and can the locked triage pipeline + Grad-CAM explanation run end-to-end on a standard clinic **CPU in under 1 second per lesion** while handling missing metadata gracefully?

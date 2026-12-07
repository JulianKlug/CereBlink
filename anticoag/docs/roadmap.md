# Study Roadmap: Heparin vs Enoxaparin after aSAH

Propensity-controlled comparison of heparin vs enoxaparin at
thromboprophylactic doses after aneurysmal subarachnoid hemorrhage (aSAH),
using two datasets: KSSG (single-center, n≈153) and MIMIC-III (public ICU
database, n≈639).

---

## Phase 1: Manual Chart Extraction (MIMIC-III)

**Goal:** Extract the variables that are 100% missing in MIMIC structured
data but required for the propensity model.

**Scope:** 639 patients. Clinical notes are available at
`/mnt/hdd1/datasets/mimiciii_1.4/sah_subset/` organized by category
(Discharge_summary/, Radiology/, Physician/, Nursing/, etc.).

**What to extract (per patient):**

| Variable group | Key variables | Primary note source |
| --- | --- | --- |
| Clinical grades | Fisher, WFNS, Hunt-Hess, GCS | Discharge summary |
| Imaging findings | IVH, ICH, aneurysm location/size/multiplicity | Radiology (admission CT/CTA/angiography) |
| Baseline status | Pre-morbid mRS, date of ictus | Discharge summary |
| Treatment | Clipping, coiling, date of treatment, EVD, LD, cisternal drain | Discharge summary / operative notes |
| Outcomes | DCI (verified), rebleeding, ventriculitis, mRS at discharge, death | Discharge summary, corroborated by physician/nursing notes |

**Workflow per patient:**

1. Open the patient's discharge summary first — it usually covers the
   entire admission narrative
2. Cross-reference radiology reports for imaging-derived variables
3. Use physician/nursing notes only if the discharge summary is incomplete
4. Mark variables as `NA` if truly not documented — do not guess
5. Use the `comment` column for ambiguities

**Quality control:**

- A random 10% sample (≈64 patients) independently extracted by a second
  reviewer
- Inter-rater agreement: Cohen's kappa (binary), ICC (ordinal/continuous)
- Discrepancies resolved by consensus

**Time estimate:** ~15–20 minutes per patient → ~160–210 hours total
(≈4–5 full-time weeks for one person).

**Deliverable:** `mimic3/artifacts/extracted_data.csv` — one row per
patient, columns per the updated extraction target.

---

## Phase 2: Data Assembly & Harmonization

**Goal:** Merge extracted variables with existing MIMIC structured data and
harmonize with the KSSG dataset.

**Steps:**

1. **Merge extracted + structured MIMIC data** on `SUBJECT_ID`.
   Structured data provides: demographics, comorbidities, vitals, labs,
   heparin/enoxaparin doses. Extracted data provides: clinical grades,
   aneurysm characteristics, verified outcomes.

2. **Apply cohort exclusions** (same criteria as KSSG):
   - Renal failure (creatinine > 150 µmol/L / 1.70 mg/dL)
   - Therapeutic anticoagulation (heparin > 10,000 UI/24h or enoxaparin
     > 40 mg/day)
   - Patients who received both heparin and enoxaparin
   - Patients with no anticoagulant exposure

3. **Assign treatment group:** heparin vs enoxaparin, no overlap.

4. **Harmonize across sites:** variable names, units (e.g., glucose
   mmol/L vs mg/dL), coding (e.g., smoking 0/1/2 → binary),
   Fisher 1–4 scale alignment.

5. **Produce combined dataset** and updated missingness table.

**Deliverables:** `pooled/artifacts/pooled_cohort.csv`,
`pooled/artifacts/harmonization_report.md`.

---

## Phase 3: Propensity Score Analysis

### 3a. Descriptive analysis (Table 1)

- Baseline characteristics by treatment group, unweighted
- Standardized mean differences (SMD) for each covariate
- Flag imbalances (SMD > 0.1)

### 3b. Propensity score estimation

- Logistic regression: treatment ~ baseline covariates (demographics +
  comorbidities + clinical grades + admission physiology + aneurysm
  characteristics + early treatment factors)
- Assess overlap: PS distribution histogram by group
- Trim extreme weights if needed (e.g., truncate at 1st/99th percentile)

### 3c. Treatment effect estimation

Three complementary methods:

| Method | Estimand | Why include |
| --- | --- | --- |
| **IPTW** (stabilized) | ATE | Standard method |
| **Overlap weights** | ATO | More robust when PS distributions differ substantially |
| **AIPW** (doubly robust) | ATE | Valid if either PS or outcome model is correctly specified |

For each: report estimate (OR), 95% CI, covariate balance after weighting
(Love plot, target SMD < 0.1).

### 3d. Missing data handling

Multiple imputation by chained equations (MICE, M = 30) with the
"within" approach (Leyrat et al. 2019):

```
For m = 1 to 30:
  1. Impute missing covariates (PMM continuous, logistic binary)
  2. Fit propensity model on imputed data
  3. Compute weights → estimate treatment effect
Pool via Rubin's rules → final estimate + CI
```

Include the treatment indicator and outcome in the imputation model
(required for congeniality; does not cause circularity).

### 3e. Outcomes

| Outcome | Type | Model |
| --- | --- | --- |
| DCI | Binary | Weighted logistic regression → OR |
| Rebleeding | Binary | Weighted logistic regression → OR |
| mRS at discharge | Ordinal 0–6 | Weighted proportional odds → common OR |
| In-hospital mortality | Binary | Weighted logistic regression → OR |

---

## Phase 4: Sensitivity Analyses

| Analysis | Purpose |
| --- | --- |
| KSSG-only | Single-center reference (already completed) |
| MIMIC-only | Independent replication in a larger cohort |
| Pooled (KSSG + MIMIC) | Maximum power; site indicator in PS model |
| Complete-case | Robustness to MAR assumption |
| Missing-indicator | For labs where MNAR is plausible |
| Aneurysm-confirmed subgroup | Restrict to patients with confirmed aneurysmal etiology |

---

## Phase 5: Reporting

**Deliverables:**

1. CONSORT flow diagram — per site and pooled
2. Table 1 — before and after weighting, with SMDs
3. PS distribution — histogram by treatment group
4. Love plot — covariate balance before vs after weighting
5. Forest plot — effect estimates across methods and sensitivity analyses
6. Written report

---

## Checklist

- [ ] Update extraction spreadsheet with missing columns (see review)
- [ ] Write extraction guidelines for the extractor
- [ ] Pre-fill `patient_id` column with 639 MIMIC-III SUBJECT_IDs
- [ ] Manual extraction (~160–210 hours)
- [ ] Inter-rater reliability on 10% sample
- [ ] Merge extracted + structured MIMIC data
- [ ] Harmonize KSSG + MIMIC variables
- [ ] Apply exclusions, assign treatment groups
- [ ] Propensity analysis (IPTW + OW + AIPW)
- [ ] Sensitivity analyses
- [ ] Write report

# Critical Review of the Extraction Target

Review of `MIMIC_SAH_extraction_target.xlsx` against the propensity model
requirements defined in `literature_review.md` §4 and the MIMIC-III data
dictionary.

## 1. Current columns

| Column | Purpose | Status |
| --- | --- | --- |
| `patient_id` | MIMIC SUBJECT_ID | OK |
| `aSAH_yn` | Confirm SAH on chart review | OK — important verification step |
| `admission_date_time` | Cross-check with structured data | Redundant but useful for validation |
| `birthdate` | Cross-check with structured data | Redundant but useful for validation |
| `sex` | Cross-check with structured data | Redundant but useful for validation |
| `Date_ictus` | Ictus date → derive time-to-treatment | **Critical addition** (100% missing in MIMIC structured) |
| `initial_GCS` | Cross-check with CHARTEVENTS-derived GCS | Redundant (1.1% missing), useful for validation |
| `fischer` | Modified Fisher grade | **Critical addition** (100% missing in MIMIC structured) |
| `wfns` | WFNS grade | **Critical addition** (currently derived from GCS; chart-review value is more accurate) |
| `hunt_hess` | Hunt-Hess grade | Same as WFNS — chart-review value preferred over GCS derivation |
| `mrs_pre` | Pre-morbid mRS | **Critical addition** (100% missing in MIMIC structured) |
| `location` | Aneurysm location (anterior/posterior) | **Critical addition** (100% missing in MIMIC structured) |
| `clipping` | Clipping procedure | Redundant (available via ICD-9), useful for validation |
| `coiling` | Coiling procedure | Redundant (available via ICD-9), useful for validation |
| `EVD_yn` | EVD placement | Redundant (available via ICD-9), useful for validation |
| `LD_yn` | Lumbar drain | New — not in current propensity model but clinically relevant |
| `cisternal_drain_yn` | Cisternal drain | New — not in current propensity model but clinically relevant |
| `DCI_yn` | DCI (chart-verified) | **Critical** — replaces unreliable ICD-9 proxy |
| `DCI_date_time_list` | DCI dates | Useful for temporal analysis |
| `DCI_criteria_used` | DCI criteria documentation | Good for reproducibility |
| `intracerebral_bleed_yn` | ICH during stay | **Critical addition** (100% missing in structured) |
| `intracerebral_bleed__date_time_list` | ICH dates | Useful for timing |
| `extra_axial_bleed_yn` | Extra-axial bleeding | New complication variable |
| `ventriculitis` | Ventriculitis | New complication variable |
| `ventriculitis_date_time` | Ventriculitis dates | Timing info |
| `death_in_hosp` | In-hospital death | Redundant (available structured), useful for validation |
| `death_time` | Time of death | Useful refinement |
| `comment` | Free text | Good |

## 2. Missing variables — must add

The following variables are required for the propensity model (per the
literature review §4) and are 100% missing in MIMIC structured data.
They **can** be extracted from radiology reports and discharge summaries.

| Variable to add | Why critical | Where to find in notes |
| --- | --- | --- |
| **`aneurysm_size_mm`** | SAHIT component; influences treatment complexity and anticoag timing | CTA / angiography radiology reports |
| **`multiple_aneurysms_yn`** | Affects treatment decision and bleeding risk profile | CTA / angiography radiology reports |
| **`IVH_yn`** | Independent DCI predictor (Claassen 2001); needed for propensity model | Admission CT radiology reports |
| **`rebleeding_yn`** | Key safety outcome — recurrent SAH after initial securing; distinct from ICH (`intracerebral_bleed_yn`) | Repeat imaging reports + discharge summaries |
| **`rebleeding_date_time`** | Timing of rebleeding events | Repeat imaging reports |
| **`mRS_discharge`** | Primary functional outcome | Discharge summaries (functional status section) |
| **`Date_treatment`** | Date of clipping/coiling — combined with `Date_ictus` yields time-to-treatment without mental arithmetic by the extractor | Operative notes / discharge summaries |

## 3. Recommended additions — nice to have

| Variable | Rationale |
| --- | --- |
| `aneurysm_artery` | Specific artery name (not just anterior/posterior) for subgroup analyses |
| `hydrocephalus_yn` | Broader than EVD — some patients have hydrocephalus managed conservatively |
| `vasospasm_yn` | Angiographic vasospasm (distinct from clinical DCI) — common secondary endpoint |
| `vasospasm_date_time` | Timing of vasospasm |

## 4. Variables NOT worth extracting manually

| Variable | Reason to skip |
| --- | --- |
| BMI / weight / height | Rarely documented in MIMIC notes; unreliable yield |
| Cardiovascular disease details | Too heterogeneous in free text; low yield |
| Admission physiology (MAP, HR, labs) | Already available in structured MIMIC data (CHARTEVENTS, LABEVENTS) with <5% missingness |
| mRS at 1 year | Not available in hospital records (requires outpatient follow-up) |

## 5. Recommended final column list

```
patient_id, aSAH_yn, admission_date_time, birthdate, sex,
Date_ictus, initial_GCS, fischer, wfns, hunt_hess, mrs_pre,
location, aneurysm_size_mm, multiple_aneurysms_yn,       ← ADD
IVH_yn,                                                   ← ADD
clipping, coiling, Date_treatment,                         ← ADD
EVD_yn, LD_yn, cisternal_drain_yn,
DCI_yn, DCI_date_time_list, DCI_criteria_used,
rebleeding_yn, rebleeding_date_time,                       ← ADD
intracerebral_bleed_yn, intracerebral_bleed__date_time_list,
extra_axial_bleed_yn,
ventriculitis, ventriculitis_date_time,
mRS_discharge,                                             ← ADD
death_in_hosp, death_time,
comment
```

This adds 8 columns to the current 28, for a total of 36.

## 6. Notes on cross-check variables

Several columns in the extraction target duplicate structured MIMIC data
(sex, GCS, clipping, coiling, EVD, death). This is deliberate: manual
extraction serves as validation. Where structured and extracted values
disagree, the discrepancy should be flagged in the `comment` column and
resolved during quality control.

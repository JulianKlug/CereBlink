"""
MIMIC-III anticoagulant administrations for the aSAH cohort.

One row per administration (or charted infusion interval) of any anticoagulant.

Sources
-------
    INPUTEVENTS_MV  (MetaVision ICU, 2008-2012)  start/end time, amount, rate
    INPUTEVENTS_CV  (CareVue ICU, 2001-2008)     hourly charted amount + rate
    PRESCRIPTIONS   (hospital-wide orders)       start/end DATE only, no
                                                 frequency -> order, not
                                                 confirmed administration

    CareVue only charts IV drugs: SC heparin / enoxaparin / warfarin of
    CareVue patients exist in PRESCRIPTIONS only.

Excluded: catheter flushes, locks, dwells, CRRT/dialysis priming, diluted
heparin carrier fluids (e.g. ".45NS + 1:1 Heparin").

Output: artifacts/anticoagulant_administrations.csv
"""

import os
import re
from enum import Enum
from pathlib import Path

import pandas as pd

DATA_DIR = "/mnt/hdd1/datasets/mimiciii_1.4"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
COHORT_PATH = ARTIFACTS_DIR / "cohort.csv"
OUTPUT_PATH = ARTIFACTS_DIR / "anticoagulant_administrations.csv"

CHUNK_SIZE = 2_000_000


class Source(str, Enum):
    MV = "INPUTEVENTS_MV"
    CV = "INPUTEVENTS_CV"
    RX = "PRESCRIPTIONS"


# Generic drug names used in the output
HEPARIN = "heparin"
ENOXAPARIN = "enoxaparin"
WARFARIN = "warfarin"
ARGATROBAN = "argatroban"
BIVALIRUDIN = "bivalirudin"
LEPIRUDIN = "lepirudin"
FONDAPARINUX = "fondaparinux"
DABIGATRAN = "dabigatran"
DALTEPARIN = "dalteparin"

MV_ITEMIDS = {
    225975: HEPARIN,        # Heparin Sodium (Prophylaxis), SC
    225152: HEPARIN,        # Heparin Sodium, IV drip / bolus
    225906: ENOXAPARIN,
    225913: WARFARIN,
    225147: ARGATROBAN,
    225148: BIVALIRUDIN,
    225908: FONDAPARINUX,
    221892: LEPIRUDIN,
}

CV_ITEMIDS = {
    30025: HEPARIN,
    30173: ARGATROBAN,
    30174: BIVALIRUDIN,
    42513: BIVALIRUDIN,     # "bivalirudin gtt"
    30177: LEPIRUDIN,
}

# MetaVision: superseded order rows, not real administrations
MV_STATUS_REWRITTEN = "Rewritten"

# PRESCRIPTIONS: drug name pattern -> generic name (first match wins)
RX_DRUG_PATTERNS = [
    (r"enoxaparin|lovenox", ENOXAPARIN),
    (r"dalteparin|fragmin", DALTEPARIN),
    (r"fondaparinux|arixtra", FONDAPARINUX),
    (r"heparin", HEPARIN),
    (r"warfarin|coumadin|jantoven", WARFARIN),
    (r"argatroban", ARGATROBAN),
    (r"bivalirudin|angiomax", BIVALIRUDIN),
    (r"lepirudin|refludan", LEPIRUDIN),
    (r"dabigatran|pradaxa", DABIGATRAN),
]

# Line maintenance / circuit heparin, not patient anticoagulation
RX_EXCLUDED_DRUG = r"flush|lock|dwell|crrt|priming|dialysis"
RX_EXCLUDED_ROUTES = {"DWELL", "LOCK", "DIALYS", "TP", "IP"}

OUTPUT_COLUMNS = [
    "patient_id", "hadm_id", "drug_name",
    "dose", "dose_unit", "rate", "rate_unit",
    "start_time", "end_time", "route", "source",
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def read_filtered(fname, usecols, hadm_ids, row_filter=None):
    """Stream a gzipped MIMIC table, keep cohort rows (and optional filter)."""
    path = os.path.join(DATA_DIR, fname)
    chunks = []

    for chunk in pd.read_csv(path, compression="gzip", chunksize=CHUNK_SIZE,
                             usecols=usecols, low_memory=False):
        chunk = chunk[chunk["HADM_ID"].isin(hadm_ids)]
        if row_filter is not None:
            chunk = chunk[row_filter(chunk)]
        if chunk.empty:
            continue
        chunks.append(chunk)

    if not chunks:
        return pd.DataFrame(columns=usecols)
    return pd.concat(chunks, ignore_index=True)


# ---------------------------------------------------------------------------
# Per-source extraction
# ---------------------------------------------------------------------------
def extract_mv(hadm_ids):
    """MetaVision: each row already has start/end time."""
    usecols = ["SUBJECT_ID", "HADM_ID", "ITEMID", "STARTTIME", "ENDTIME",
               "AMOUNT", "AMOUNTUOM", "RATE", "RATEUOM",
               "ORDERCATEGORYNAME", "STATUSDESCRIPTION"]
    df = read_filtered("INPUTEVENTS_MV.csv.gz", usecols, hadm_ids,
                       lambda c: c["ITEMID"].isin(MV_ITEMIDS))
    df = df[df["STATUSDESCRIPTION"] != MV_STATUS_REWRITTEN]

    return pd.DataFrame({
        "patient_id": df["SUBJECT_ID"],
        "hadm_id": df["HADM_ID"],
        "drug_name": df["ITEMID"].map(MV_ITEMIDS),
        "dose": df["AMOUNT"],
        "dose_unit": df["AMOUNTUOM"],
        "rate": df["RATE"],
        "rate_unit": df["RATEUOM"],
        "start_time": df["STARTTIME"],
        "end_time": df["ENDTIME"],
        "route": df["ORDERCATEGORYNAME"],
        "source": Source.MV.value,
    })


def extract_cv(hadm_ids):
    """
    CareVue charts an infusion as paired rows at each CHARTTIME:
        amount row: units delivered since the previous charting
        rate row:   current rate
    e.g.  13:00 rate 500 U/h | 14:00 amount 500 U + rate 500 U/h | ...

    One output row per amount row: interval = previous charting of the same
    order (LINKORDERID) -> CHARTTIME, with the rate charted at CHARTTIME.
    """
    usecols = ["SUBJECT_ID", "HADM_ID", "ITEMID", "CHARTTIME", "LINKORDERID",
               "AMOUNT", "AMOUNTUOM", "RATE", "RATEUOM"]
    df = read_filtered("INPUTEVENTS_CV.csv.gz", usecols, hadm_ids,
                       lambda c: c["ITEMID"].isin(CV_ITEMIDS))
    df["CHARTTIME"] = pd.to_datetime(df["CHARTTIME"])

    # Rate rows: one per order + time
    rate_rows = df[df["RATE"].notna()]
    rate_rows = rate_rows.drop_duplicates(["LINKORDERID", "CHARTTIME"])
    rates = rate_rows[["LINKORDERID", "CHARTTIME", "RATE", "RATEUOM"]]

    # Amount rows: drop zero-unit bag hangs ("0 U" when a new bag starts)
    amounts = df[df["AMOUNT"].notna() & (df["AMOUNT"] > 0)]
    amounts = amounts.drop(columns=["RATE", "RATEUOM"])
    amounts = amounts.merge(rates, on=["LINKORDERID", "CHARTTIME"],
                            how="left")

    # Interval start = previous charting of the same order
    all_times = df[["LINKORDERID", "CHARTTIME"]].drop_duplicates()
    all_times = all_times.sort_values(["LINKORDERID", "CHARTTIME"])
    all_times["prev_time"] = all_times.groupby("LINKORDERID")["CHARTTIME"].shift()
    amounts = amounts.merge(all_times, on=["LINKORDERID", "CHARTTIME"],
                            how="left")

    return pd.DataFrame({
        "patient_id": amounts["SUBJECT_ID"],
        "hadm_id": amounts["HADM_ID"],
        "drug_name": amounts["ITEMID"].map(CV_ITEMIDS),
        "dose": amounts["AMOUNT"],
        "dose_unit": amounts["AMOUNTUOM"],
        "rate": amounts["RATE"],
        "rate_unit": amounts["RATEUOM"],
        "start_time": amounts["prev_time"],
        "end_time": amounts["CHARTTIME"],
        "route": "IV",
        "source": Source.CV.value,
    })


def rx_generic_name(drug):
    """Map a PRESCRIPTIONS drug string to a generic name, None if not AC."""
    lower = str(drug).lower()
    for pattern, generic in RX_DRUG_PATTERNS:
        if re.search(pattern, lower):
            return generic
    return None


def extract_rx(hadm_ids):
    """
    PRESCRIPTIONS: orders with date-level start/end, no frequency.
    IV heparin dose is the bag content (e.g. 25,000 U), not a rate.
    """
    usecols = ["SUBJECT_ID", "HADM_ID", "STARTDATE", "ENDDATE", "DRUG",
               "DOSE_VAL_RX", "DOSE_UNIT_RX", "ROUTE"]
    any_ac = "|".join(p for p, _ in RX_DRUG_PATTERNS)
    df = read_filtered(
        "PRESCRIPTIONS.csv.gz", usecols, hadm_ids,
        lambda c: c["DRUG"].fillna("").str.lower().str.contains(any_ac))

    # Drop line-maintenance / circuit heparin
    drug_lower = df["DRUG"].str.lower()
    df = df[~drug_lower.str.contains(RX_EXCLUDED_DRUG)]
    df = df[~df["ROUTE"].isin(RX_EXCLUDED_ROUTES)]

    return pd.DataFrame({
        "patient_id": df["SUBJECT_ID"],
        "hadm_id": df["HADM_ID"],
        "drug_name": df["DRUG"].map(rx_generic_name),
        "dose": df["DOSE_VAL_RX"],
        "dose_unit": df["DOSE_UNIT_RX"],
        "rate": float("nan"),
        "rate_unit": pd.NA,
        "start_time": df["STARTDATE"],
        "end_time": df["ENDDATE"],
        "route": df["ROUTE"],
        "source": Source.RX.value,
    })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    cohort = pd.read_csv(COHORT_PATH)
    hadm_ids = set(cohort["HADM_ID"])

    parts = [extract_mv(hadm_ids), extract_cv(hadm_ids), extract_rx(hadm_ids)]
    result = pd.concat(parts, ignore_index=True)[OUTPUT_COLUMNS]

    result["start_time"] = pd.to_datetime(result["start_time"])
    result["end_time"] = pd.to_datetime(result["end_time"])
    result = result.sort_values(["patient_id", "start_time", "drug_name"])

    result.to_csv(OUTPUT_PATH, index=False)

    # Summary
    print(f"Wrote {len(result):,} rows -> {OUTPUT_PATH}")
    summary = result.groupby(["source", "drug_name"]).agg(
        rows=("patient_id", "size"), patients=("patient_id", "nunique"))
    print(summary.to_string())
    print(f"Patients with any anticoagulant: "
          f"{result['patient_id'].nunique()} / {cohort['SUBJECT_ID'].nunique()}")


if __name__ == "__main__":
    main()

"""
Inter-patient data split for the MIT-BIH Arrhythmia Database.

De Chazal et al. (2004) DS1 / DS2 split:

- DS1 (22 records) is used for training and validation.
- DS2 (22 records) is used only for the final test.
- The four paced records (102, 104, 107, 217) are excluded,
  as recommended by the AAMI EC57 standard.
- Q beats (unclassifiable) are excluded from training and
  evaluation, so the classes are N, S, V and F.

Validation is a patient-held-out subset of DS1, so model
selection never sees a test patient.
"""

import numpy as np


# ============================================================
# 1. RECORD LISTS
# ============================================================

SPLIT_NAME = "ds1_ds2"

DS1_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116",
    "118", "119", "122", "124", "201", "203", "205", "207",
    "208", "209", "215", "220", "223", "230",
]

DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123",
    "200", "202", "210", "212", "213", "214", "219", "221",
    "222", "228", "231", "232", "233", "234",
]

PACED_RECORDS = ["102", "104", "107", "217"]

# Validation records are taken from DS1 (patient held out).
#
# These are the same four records that V5a-R1 uses
# (chosen in build_v5a_r1_dataset.py from DS1 labels only),
# so CNN V4 and V5a-R1 select their best epoch on the same
# patients and can be compared fairly.
# Together they hold S, V and F beats.
VALIDATION_RECORDS = ["116", "205", "220", "223"]

# Records 201 (DS1) and 202 (DS2) are the same subject.
# False = "standard" DS1 / DS2 split (201 used for training),
#         like V5a-R1 "standard".
# True  = "clean" split (201 excluded), like V5a-R1 "clean".
EXCLUDE_SHARED_SUBJECT = False

SHARED_SUBJECT_RECORD = "201"

TRAIN_RECORDS = [
    record
    for record in DS1_RECORDS
    if record not in VALIDATION_RECORDS
]

TEST_RECORDS = list(DS2_RECORDS)

# AAMI classes used for training and evaluation.
AAMI_EVAL_CLASSES = ["N", "S", "V", "F"]

# Records 201 and 202 come from the same subject. This is a
# known property of the standard DS1 / DS2 split.
SHARED_SUBJECT_GROUP = "patient_201_202"

EXCLUDED = "excluded"


# ============================================================
# 2. ASSIGN SPLIT
# ============================================================

def assign_inter_patient_split(
    records,
    labels,
    exclude_shared_subject=EXCLUDE_SHARED_SUBJECT
):

    """
    Return split names and exclusion reasons for every beat.

    records: record name for each beat ("100", "101", ...)
    labels:  AAMI label for each beat ("N", "S", "V", "F", "Q")

    Split names are "train", "validation", "test" or
    "excluded".
    """

    records = np.asarray(records).astype(str)
    labels = np.asarray(labels).astype(str)

    if len(records) != len(labels):
        raise ValueError(
            "Records and labels have different lengths."
        )

    split = np.full(
        len(records),
        EXCLUDED,
        dtype="<U10"
    )

    reason = np.full(
        len(records),
        "",
        dtype="<U20"
    )

    split[np.isin(records, TRAIN_RECORDS)] = "train"
    split[np.isin(records, VALIDATION_RECORDS)] = "validation"
    split[np.isin(records, TEST_RECORDS)] = "test"

    paced = np.isin(records, PACED_RECORDS)

    reason[paced] = "paced_record"

    if exclude_shared_subject:

        shared = records == SHARED_SUBJECT_RECORD

        split[shared] = EXCLUDED
        reason[shared] = "shared_subject"

    q_beats = (labels == "Q") & ~paced

    split[q_beats] = EXCLUDED
    reason[q_beats] = "q_beat"

    unknown = (
        ~np.isin(records, DS1_RECORDS + DS2_RECORDS)
        & ~paced
    )

    if unknown.any():
        raise ValueError(
            "Records not in DS1, DS2 or the paced list: "
            f"{sorted(set(records[unknown]))}"
        )

    return split, reason


# ============================================================
# 3. VERIFY SPLIT
# ============================================================

def verify_inter_patient_split(split, patient_groups):

    """
    Check that no patient is in two splits. The only allowed
    overlap is the known 201 / 202 subject, which is part of
    the standard DS1 / DS2 split. Returns the shared groups.
    """

    split = np.asarray(split).astype(str)
    patient_groups = np.asarray(patient_groups).astype(str)

    groups = {}

    for split_name in ["train", "validation", "test"]:

        groups[split_name] = set(
            patient_groups[split == split_name]
        )

        if not groups[split_name]:
            raise ValueError(
                f"Split '{split_name}' is empty."
            )

    if groups["train"] & groups["validation"]:
        raise RuntimeError(
            "Patient leakage between train and validation: "
            f"{sorted(groups['train'] & groups['validation'])}"
        )

    shared = (
        (groups["train"] | groups["validation"])
        & groups["test"]
    )

    if shared - {SHARED_SUBJECT_GROUP}:
        raise RuntimeError(
            "Patient leakage between DS1 and test: "
            f"{sorted(shared - {SHARED_SUBJECT_GROUP})}"
        )

    return shared


# ============================================================
# 4. MASK FOR ONE SPLIT
# ============================================================

def split_mask(split, labels, split_name, class_names):

    """
    Beats that belong to one split and to the given classes.
    """

    split = np.asarray(split).astype(str)
    labels = np.asarray(labels).astype(str)

    return (
        (split == split_name)
        & np.isin(labels, class_names)
    )

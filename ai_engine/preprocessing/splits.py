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
# Why these four:
# - 109, 124, 201 and 205 together hold S, V and F beats
#   (about 89 S, 317 V and 19 F), so validation Macro F1
#   is not blind to any class.
# - Training keeps about 90% of the DS1 S, V and F beats.
#   Records 208 (90% of DS1 F beats) and 209 (44% of DS1
#   S beats) stay in training.
# - 201 and 202 are the same subject, and 202 is in DS2.
#   Keeping 201 out of training means the model never
#   trains on a test subject.
VALIDATION_RECORDS = ["109", "124", "201", "205"]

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

def assign_inter_patient_split(records, labels):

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
    Check that no patient is in both train and validation or
    train and test. Validation and test may share only the
    known 201 / 202 subject.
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

    if groups["train"] & groups["test"]:
        raise RuntimeError(
            "Patient leakage between train and test: "
            f"{sorted(groups['train'] & groups['test'])}"
        )

    shared = groups["validation"] & groups["test"]

    if shared - {SHARED_SUBJECT_GROUP}:
        raise RuntimeError(
            "Patient leakage between validation and test: "
            f"{sorted(shared)}"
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

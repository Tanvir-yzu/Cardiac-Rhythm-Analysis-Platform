"""
Tests for the DS1 / DS2 inter-patient split and AAMI metrics.

Run:
    python -m pytest tests/test_inter_patient_split.py
or
    python -m unittest tests.test_inter_patient_split
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.evaluation.metrics import (
    aami_class_metrics,
    aami_summary,
    errors_by_record,
)
from ai_engine.preprocessing.splits import (
    DS1_RECORDS,
    DS2_RECORDS,
    PACED_RECORDS,
    TEST_RECORDS,
    TRAIN_RECORDS,
    VALIDATION_RECORDS,
    assign_inter_patient_split,
    split_mask,
    verify_inter_patient_split,
)

METADATA_FILE = (
    BASE_DIR / "research" / "tables" / "mitbih_beat_metadata.csv"
)


class RecordListTests(unittest.TestCase):

    def test_all_48_records_used_once(self):

        records = DS1_RECORDS + DS2_RECORDS + PACED_RECORDS

        self.assertEqual(len(records), 48)
        self.assertEqual(len(set(records)), 48)

    def test_validation_comes_from_ds1(self):

        self.assertTrue(set(VALIDATION_RECORDS) <= set(DS1_RECORDS))
        self.assertFalse(set(VALIDATION_RECORDS) & set(TRAIN_RECORDS))
        self.assertEqual(
            sorted(TRAIN_RECORDS + VALIDATION_RECORDS),
            sorted(DS1_RECORDS)
        )
        self.assertEqual(TEST_RECORDS, DS2_RECORDS)

    def test_validation_matches_v5a_r1(self):

        self.assertEqual(
            sorted(VALIDATION_RECORDS),
            ["116", "205", "220", "223"]
        )

    def test_clean_split_drops_201(self):

        split, reason = assign_inter_patient_split(
            ["201", "202"], ["N", "N"],
            exclude_shared_subject=True
        )

        self.assertEqual(split.tolist(), ["excluded", "test"])
        self.assertEqual(reason[0], "shared_subject")

    def test_shared_subject_allowed_only_for_201_202(self):

        split = np.array(["train", "validation", "test"])

        shared = verify_inter_patient_split(
            split,
            np.array(["patient_201_202", "patient_116", "patient_201_202"])
        )
        self.assertEqual(shared, {"patient_201_202"})


class AssignSplitTests(unittest.TestCase):

    def test_assignment(self):

        records = ["101", "116", "100", "102", "101"]
        labels = ["N", "S", "V", "N", "Q"]

        split, reason = assign_inter_patient_split(records, labels)

        self.assertEqual(
            split.tolist(),
            ["train", "validation", "test", "excluded", "excluded"]
        )
        self.assertEqual(reason[3], "paced_record")
        self.assertEqual(reason[4], "q_beat")

    def test_unknown_record_raises(self):

        with self.assertRaises(ValueError):
            assign_inter_patient_split(["999"], ["N"])

    def test_leakage_is_detected(self):

        split = np.array(["train", "test", "validation"])
        groups = np.array(["patient_100", "patient_100", "patient_101"])

        with self.assertRaises(RuntimeError):
            verify_inter_patient_split(split, groups)

    def test_split_mask_drops_other_classes(self):

        split = np.array(["test", "test", "train"])
        labels = np.array(["N", "Q", "N"])

        mask = split_mask(split, labels, "test", ["N", "S", "V", "F"])

        self.assertEqual(mask.tolist(), [True, False, False])


@unittest.skipUnless(METADATA_FILE.exists(), "beat metadata not found")
class RepositoryMetadataTests(unittest.TestCase):

    def test_split_on_repository_metadata(self):

        metadata = pd.read_csv(METADATA_FILE, dtype={"record": str})

        split, _ = assign_inter_patient_split(
            metadata["record"], metadata["aami_label"]
        )

        verify_inter_patient_split(split, metadata["patient_group"])

        counts = pd.crosstab(split, metadata["aami_label"])

        # Every class is present in train, validation and test.
        for split_name in ["train", "validation", "test"]:
            for class_name in ["N", "S", "V", "F"]:
                self.assertGreater(
                    counts.loc[split_name, class_name], 0
                )

        # No Q beat is used.
        for split_name in ["train", "validation", "test"]:
            self.assertEqual(
                counts.loc[split_name].get("Q", 0), 0
            )


class MetricTests(unittest.TestCase):

    def test_aami_metrics(self):

        classes = ["N", "S", "V", "F"]

        # 4 N (1 predicted S), 2 S (1 predicted N), 2 V, 1 F.
        y_true = [0, 0, 0, 0, 1, 1, 2, 2, 3]
        y_pred = [0, 0, 0, 1, 1, 0, 2, 2, 2]

        table = aami_class_metrics(y_true, y_pred, classes)
        s_row = table.set_index("class").loc["S"]

        self.assertAlmostEqual(s_row["Se"], 0.5)
        self.assertAlmostEqual(s_row["+P"], 0.5)
        self.assertAlmostEqual(s_row["FPR"], 1 / 7)

        summary, _ = aami_summary(y_true, y_pred, classes)

        self.assertAlmostEqual(summary["accuracy"], 6 / 9)
        self.assertAlmostEqual(summary["sveb_se"], 0.5)
        self.assertAlmostEqual(summary["veb_ppv"], 2 / 3)

        f1 = table["F1"].tolist()
        self.assertAlmostEqual(
            summary["macro_f1_without_q"], sum(f1) / 4
        )

    def test_q_not_in_macro(self):

        classes = ["N", "S", "V", "F", "Q"]

        y_true = [0, 1, 2, 3, 4]
        y_pred = [0, 1, 2, 3, 0]

        summary, _ = aami_summary(y_true, y_pred, classes)

        self.assertAlmostEqual(summary["macro_se_without_q"], 1.0)

    def test_errors_by_record(self):

        predictions = pd.DataFrame({
            "record": ["100", "100", "232"],
            "true_label": ["N", "S", "S"],
            "predicted_label": ["N", "N", "N"],
        })

        table = errors_by_record(predictions, ["N", "S", "V", "F"])
        row = table.set_index("record").loc["100"]

        self.assertEqual(row["errors"], 1)
        self.assertEqual(row["S_beats"], 1)
        self.assertEqual(row["S_correct"], 0)
        self.assertEqual(row["predicted_as_N_wrongly"], 1)


if __name__ == "__main__":
    unittest.main()

"""
Tests for the CNN V4R helpers (no PyTorch needed).

Run:
    python -m pytest tests/test_cnn_v4r.py
or
    python -m unittest tests.test_cnn_v4r
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.preprocessing.splits import DS1_RECORDS, DS2_RECORDS
from ai_engine.training.cnn_v4r_utils import (
    AUGMENT,
    CLASS_NAMES,
    VARIANTS,
    VARIANT_ORDER,
    augment_batch,
    choose_variant,
    class_weights,
    cv_role_masks,
    fit_global_norm,
    apply_global_norm,
    headline_metrics,
    normal_false_alarms,
    preprocess_beats,
    record_to_fold,
)
from ai_engine.evaluation.describe_record_morphology import beat_features

FOLDS_FILE = BASE_DIR / "research" / "tables" / "v5a_r1_cv" / "ds1_folds.csv"


def fake_beats(n=6, length=360, seed=0):

    rng = np.random.default_rng(seed)
    t = np.arange(length)
    qrs = np.exp(-0.5 * ((t - 180) / 6.0) ** 2)

    return (qrs[None, :] * rng.uniform(0.5, 2.0, (n, 1))
            + rng.normal(0, 0.01, (n, length))).astype(np.float32)


class TestPreprocessing(unittest.TestCase):

    def test_global_is_unchanged(self):
        X = fake_beats()
        np.testing.assert_array_equal(preprocess_beats(X, "global"), X)

    def test_center_removes_offset(self):
        X = fake_beats()
        shifted = X + 0.7
        np.testing.assert_allclose(
            preprocess_beats(X, "center"),
            preprocess_beats(shifted, "center"), atol=1e-5)

    def test_center_scale_removes_offset_and_size(self):
        X = fake_beats()
        bigger = X * 2.5 - 0.3
        np.testing.assert_allclose(
            preprocess_beats(X, "center_scale"),
            preprocess_beats(bigger, "center_scale"), atol=1e-4)

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            preprocess_beats(fake_beats(), "other")

    def test_global_norm(self):
        X = fake_beats(50)
        norm = fit_global_norm(X)
        Z = apply_global_norm(X, norm)
        self.assertAlmostEqual(float(Z.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(Z.std()), 1.0, places=3)


class TestAugmentation(unittest.TestCase):

    def test_shape_and_type(self):
        X = fake_beats(32)
        out = augment_batch(X, np.random.default_rng(1))
        self.assertEqual(out.shape, X.shape)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.isfinite(out).all())

    def test_same_seed_same_result(self):
        X = fake_beats(8)
        a = augment_batch(X, np.random.default_rng(3))
        b = augment_batch(X, np.random.default_rng(3))
        np.testing.assert_array_equal(a, b)

    def test_input_not_changed(self):
        X = fake_beats(8)
        copy = X.copy()
        augment_batch(X, np.random.default_rng(3))
        np.testing.assert_array_equal(X, copy)

    def test_peak_stays_near_center(self):
        X = fake_beats(200)
        out = augment_batch(X, np.random.default_rng(5))
        peaks = out.argmax(axis=1)
        self.assertLessEqual(np.abs(peaks - 180).max(), AUGMENT["max_shift"] + 2)


class TestWeightsAndAlarms(unittest.TestCase):

    def test_weights_mean_one(self):
        w = class_weights([36832, 699, 2678, 386], 0.5)
        self.assertAlmostEqual(w.mean(), 1.0)
        self.assertTrue(w[0] < w[2] < w[1] < w[3])

    def test_milder_weights_closer_together(self):
        counts = [36832, 699, 2678, 386]
        strong = class_weights(counts, 0.5)
        mild = class_weights(counts, 0.25)
        self.assertLess(mild.max() / mild.min(), strong.max() / strong.min())

    def test_zero_count_fails(self):
        with self.assertRaises(ValueError):
            class_weights([10, 0, 5, 3])

    def test_normal_false_alarms(self):
        records = ["1"] * 4 + ["2"] * 3
        y_true = [0, 0, 0, 2, 0, 0, 0]
        y_pred = [2, 3, 0, 2, 0, 0, 1]
        t = normal_false_alarms(records, y_true, y_pred).set_index("record")
        self.assertEqual(t.loc["1", "N_beats"], 3)
        self.assertEqual(t.loc["1", "N_to_V"], 1)
        self.assertEqual(t.loc["1", "N_to_F"], 1)
        self.assertAlmostEqual(t.loc["1", "false_alarm_rate"], 2 / 3)
        self.assertEqual(t.loc["2", "false_alarm_rate"], 0.0)


class TestCrossValidation(unittest.TestCase):

    def test_roles_do_not_overlap(self):
        fold = np.array([0, 1, 2, 3, 4, -1] * 10)
        for k in range(5):
            m = cv_role_masks(fold, k)
            total = m["fit"].astype(int) + m["inner_validation"] + m["held_out"]
            self.assertTrue((total <= 1).all())
            self.assertFalse(m["fit"][fold == -1].any())
            self.assertTrue(m["held_out"][fold == k].all())
            self.assertTrue(m["inner_validation"][fold == (k + 1) % 5].all())

    def test_folds_file_is_ds1_only(self):
        folds = pd.read_csv(FOLDS_FILE, dtype={"record_ids": str})
        mapping = record_to_fold(folds)
        self.assertTrue(set(mapping) <= set(DS1_RECORDS))
        self.assertFalse(set(mapping) & set(DS2_RECORDS))
        self.assertEqual(sorted(set(mapping.values())), [0, 1, 2, 3, 4])


class TestSelectionRule(unittest.TestCase):

    def summary(self, rows):
        return pd.DataFrame(rows, columns=["variant", "macro_f1", "worst_patient_false_alarm"])

    def test_clear_winner(self):
        s = self.summary([
            ("v4_baseline", 0.50, 0.10),
            ("center_aug", 0.60, 0.30),
            ("center_scale_aug", 0.55, 0.01),
            ("center_aug_mild_weights", 0.52, 0.02),
        ])
        self.assertEqual(choose_variant(s), "center_aug")

    def test_tie_uses_false_alarms(self):
        s = self.summary([
            ("v4_baseline", 0.600, 0.20),
            ("center_aug", 0.605, 0.15),
            ("center_scale_aug", 0.598, 0.05),
            ("center_aug_mild_weights", 0.40, 0.00),
        ])
        self.assertEqual(choose_variant(s), "center_scale_aug")

    def test_full_tie_uses_simpler(self):
        s = self.summary([(v, 0.6, 0.1) for v in VARIANT_ORDER])
        self.assertEqual(choose_variant(s), VARIANT_ORDER[0])

    def test_variants_are_valid(self):
        for settings in VARIANTS.values():
            self.assertIn(settings["beat_norm"], ["global", "center", "center_scale"])
            preprocess_beats(fake_beats(2), settings["beat_norm"])


class TestReport(unittest.TestCase):

    def test_headline_metrics(self):
        df = pd.DataFrame({
            "record": ["213", "213", "213", "117", "100", "100"],
            "true_label": ["N", "N", "V", "N", "F", "S"],
            "predicted_label": ["V", "F", "V", "V", "F", "N"],
        })
        m = headline_metrics(df)
        self.assertEqual(m["rec213_N_to_V"], 1)
        self.assertEqual(m["rec213_N_to_F"], 1)
        self.assertEqual(m["rec117_N_to_V"], 1)
        self.assertEqual(m["all_N_to_V"], 2)
        self.assertAlmostEqual(m["V_+P"], 1 / 3)
        self.assertAlmostEqual(m["F_Se"], 1.0)
        self.assertAlmostEqual(m["accuracy"], 2 / 6)
        self.assertEqual(set(CLASS_NAMES), {"N", "S", "V", "F"})

    def test_beat_features(self):
        X = fake_beats(4) + 0.5
        f = beat_features(X)
        np.testing.assert_allclose(f["offset_mV"], 0.5, atol=0.05)
        self.assertTrue((f["qrs_width_ms"] > 0).all())
        self.assertTrue((f["edge_share"] < 0.2).all())


if __name__ == "__main__":
    unittest.main()

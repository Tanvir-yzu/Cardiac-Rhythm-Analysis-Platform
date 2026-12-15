"""
Automated checks for the V5a-R1 DS1 cross-validation experiment.

    python -m unittest tests.test_rr_patient_normalized -v

Groups
  A. Causality          : features of beat t do not depend on beats after t+1
                          (post-RR) or after t (all other features).
  B. Baseline definition: B_t equals an independent brute-force computation
                          and never contains the current beat's own pre-RR.
  C. Label independence : permuting / replacing class symbols leaves every
                          feature unchanged.
  D. Alignment          : patnorm file aligned with DS1 inputs by beat_uid;
                          features 4-5 identical to V5a-R1.
  E. Folds and leakage  : patients in exactly one fold; rotation roles
                          disjoint; no DS2 record anywhere.
  F. Fold-wise fitting  : RR preprocessing depends only on fit-fold rows.
"""

import copy
import unittest

import numpy as np
import wfdb

from ai_engine.training import build_rr_patient_normalized as pn
from ai_engine.training import run_v5a_r1_cv as cv
from ai_engine.training.build_annotation_rr_features_v2 import load_episodes
from ai_engine.training.build_v5a_r1_dataset import DS1, DS2


# Records chosen for their rhythm content (DS1 only):
# 119 ventricular bigeminy, 207 annotated flutter episodes,
# 208 frequent V/F beats, 209 frequent S beats, 101 mostly normal.
TEST_RECORDS = ["101", "119", "207", "208", "209"]


def nan_equal(a, b):

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    return np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(
        a[~np.isnan(a)], b[~np.isnan(b)], atol=0, rtol=0
    )


def load(record_id):

    annotation = wfdb.rdann(str(pn.DATA_DIR / record_id), "atr")
    episodes, _ = load_episodes(annotation)
    samples = pn.beats_from_annotation(annotation)

    return annotation, episodes, samples


class TestCausality(unittest.TestCase):

    def test_truncation_after_next_beat(self):
        """Beat t: all 5 features identical when beats > t+1 are removed."""

        for r in TEST_RECORDS:
            _, episodes, samples = load(r)
            full = pn.compute_features(samples, episodes)
            cuts = np.linspace(5, len(samples) - 3, 25).astype(int)

            for t in cuts:
                part = pn.compute_features(samples[: t + 2], episodes)
                with self.subTest(record=r, beat=int(t)):
                    self.assertTrue(nan_equal(full["features"][: t + 1],
                                              part["features"][: t + 1]))
                    self.assertTrue(nan_equal(full["baseline_ms"][: t + 1],
                                              part["baseline_ms"][: t + 1]))

    def test_strictly_causal_features_without_next_beat(self):
        """Features 1, 3, 4 and B of beat t need no beat after t."""

        for r in TEST_RECORDS:
            _, episodes, samples = load(r)
            full = pn.compute_features(samples, episodes)
            cuts = np.linspace(5, len(samples) - 3, 25).astype(int)

            for t in cuts:
                part = pn.compute_features(samples[: t + 1], episodes)
                with self.subTest(record=r, beat=int(t)):
                    for col in (0, 2, 3):
                        self.assertTrue(nan_equal(
                            full["features"][: t + 1, col],
                            part["features"][: t + 1, col]))
                    self.assertTrue(nan_equal(full["baseline_ms"][: t + 1],
                                              part["baseline_ms"][: t + 1]))
                    # Post-RR dependent features of the last beat are missing.
                    self.assertTrue(np.isnan(part["features"][t, 1]))
                    self.assertTrue(np.isnan(part["features"][t, 4]))


class TestBaselineDefinition(unittest.TestCase):

    def brute_force(self, samples, episodes, i):

        rr = pn.get_rr_features(samples, episodes, pn.FS)
        valid = ~((rr["pre_episode_mask"] | rr["pre_out_of_range"]).astype(bool))

        pairs = []
        for j in range(1, len(samples) - 1):
            # interval j-1 = pre of beat j, interval j = pre of beat j+1
            if valid[j] and valid[j + 1]:
                end = samples[j + 1]
                if samples[i] - 300 * pn.FS <= end < samples[i]:
                    pairs.append((rr["pre_rr_ms"][j] + rr["pre_rr_ms"][j + 1]) / 2)

        return float(np.median(pairs)) if len(pairs) >= 3 else np.nan

    def test_matches_brute_force(self):

        rng = np.random.default_rng(0)

        for r in TEST_RECORDS:
            _, episodes, samples = load(r)
            out = pn.compute_features(samples, episodes)
            for i in sorted(rng.choice(len(samples), 30, replace=False)):
                with self.subTest(record=r, beat=int(i)):
                    expected = self.brute_force(samples, episodes, i)
                    got = out["baseline_ms"][i]
                    if np.isnan(expected):
                        self.assertTrue(np.isnan(got))
                    else:
                        self.assertAlmostEqual(got, expected, places=4)

    def test_current_pre_rr_not_in_baseline(self):
        """Moving beat t (changing its own pre-RR) must not change B_t."""

        _, episodes, samples = load("101")
        t = len(samples) // 2
        moved = samples.copy()
        moved[t] -= 20  # shorten pre-RR of beat t by 20 samples

        a = pn.compute_features(samples, episodes)["baseline_ms"][t]
        b = pn.compute_features(moved, episodes)["baseline_ms"][t]

        self.assertEqual(a, b)

    def test_warm_up(self):

        _, episodes, samples = load("101")
        out = pn.compute_features(samples, episodes)

        self.assertTrue(np.isnan(out["baseline_ms"][:3]).all())
        self.assertTrue(np.isfinite(out["baseline_ms"][10:]).all())


class TestLabelIndependence(unittest.TestCase):

    def test_symbol_permutation_and_replacement(self):

        rng = np.random.default_rng(1)

        for r in TEST_RECORDS:
            annotation, _, _ = load(r)
            reference = pn.record_features(r, annotation)

            symbols = list(annotation.symbol)
            beat_idx = [i for i, s in enumerate(symbols) if s in pn.BEAT_SYMBOLS]

            permuted = copy.deepcopy(annotation)
            perm_symbols = [symbols[i] for i in beat_idx]
            rng.shuffle(perm_symbols)
            new = list(symbols)
            for i, s in zip(beat_idx, perm_symbols):
                new[i] = s
            permuted.symbol = new

            all_normal = copy.deepcopy(annotation)
            new = list(symbols)
            for i in beat_idx:
                new[i] = "N"
            all_normal.symbol = new

            for name, ann in [("permuted", permuted), ("all_N", all_normal)]:
                out = pn.record_features(r, ann)
                with self.subTest(record=r, variant=name):
                    self.assertTrue(nan_equal(reference["features"],
                                              out["features"]))
                    self.assertTrue(nan_equal(reference["baseline_ms"],
                                              out["baseline_ms"]))


class TestAlignmentAndProtection(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.inputs = np.load(cv.INPUT_NPZ, allow_pickle=False)
        cls.patnorm = np.load(cv.PATNORM_NPZ, allow_pickle=False)

    def test_beat_uid_alignment(self):
        self.assertTrue(np.array_equal(self.inputs["beat_uid"],
                                       self.patnorm["beat_uid"]))

    def test_unchanged_ratio_features(self):
        a = self.inputs["X_rr_raw"][:, 3:5]
        b = self.patnorm["X_rr_raw"][:, 3:5]
        self.assertTrue(nan_equal(a, b))

    def test_no_ds2_records(self):
        records = set(self.inputs["record_id"])
        self.assertFalse(records & set(DS2))
        self.assertEqual(records, set(DS1) - {"201"})

    def test_builder_refuses_ds2(self):
        with self.assertRaises(RuntimeError):
            pn.record_features(sorted(DS2)[0])

    def test_patient_in_one_fold(self):
        fold = self.inputs["fold"]
        pid = self.inputs["patient_id"]
        for p in set(pid):
            self.assertEqual(len(set(fold[pid == p])), 1, p)

    def test_rotation_roles_disjoint(self):
        fold = self.inputs["fold"]
        pid = self.inputs["patient_id"]
        for k in range(cv.K):
            masks = cv.role_masks(fold, k)
            cv.check_roles(masks, pid)  # raises on overlap
            frac = masks["fit"].mean()
            self.assertTrue(0.5 < frac < 0.65, frac)


class TestFoldWiseFitting(unittest.TestCase):

    def test_preprocessor_uses_fit_rows_only(self):

        d = np.load(cv.INPUT_NPZ, allow_pickle=False)
        raw = d["X_rr_raw"].astype(np.float64)
        masks = cv.role_masks(d["fold"], 0)

        _, params_a = cv.fit_rr_preprocessor(raw, masks["fit"])

        corrupted = raw.copy()
        corrupted[~masks["fit"]] = 1e6  # change every non-fit row
        _, params_b = cv.fit_rr_preprocessor(corrupted, masks["fit"])

        for key in ("medians", "means", "stds"):
            self.assertTrue(np.allclose(params_a[key], params_b[key]), key)

        scaled, _ = cv.fit_rr_preprocessor(raw, masks["fit"])
        fit_scaled = scaled[masks["fit"]].astype(np.float64)
        self.assertTrue(np.allclose(fit_scaled.mean(0), 0, atol=1e-4))
        self.assertTrue(np.allclose(fit_scaled.std(0), 1, atol=1e-3))


if __name__ == "__main__":
    unittest.main(verbosity=2)

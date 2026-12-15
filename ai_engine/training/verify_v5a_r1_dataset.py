"""
Independent verification of a V5a-R1 dataset.

Checks
  1. Every stored original_symbol equals the symbol in the MIT-BIH .atr file
     at the stored annotation_sample (re-read from disk).
  2. AAMI labels follow EC57 (mapping re-declared here, not imported).
  3. Every ECG window equals the preprocessed signal at
     [annotation_sample - 180, annotation_sample + 180).
  4. pre-RR raw feature equals the interval to the previous annotated beat
     (for beats whose pre-RR is not masked).
  5. Split leakage: paced records absent, test == DS2, no record or patient
     in two splits (except the documented 201/202 pair in 'standard').
  6. RR imputation/scaling parameters equal statistics recomputed from the
     training split only.
  7. NPZ rows align with the metadata CSV by beat_uid.

Run from the project root:
    python -m ai_engine.training.verify_v5a_r1_dataset --variant clean
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import wfdb

from ai_engine.training.build_v5a_r1_dataset import preprocess_signal


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "v5a_r1"
TABLE_DIR = BASE_DIR / "research" / "tables" / "v5a_r1"

EC57 = {
    "N": "NLRej",
    "S": "AaJS",
    "V": "VE",
    "F": "F",
    "Q": "/fQ",
}
SYMBOL_TO_CLASS = {s: c for c, syms in EC57.items() for s in syms}

PACED = {"102", "104", "107", "217"}
DS2 = set(
    "100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 "
    "222 228 231 232 233 234".split()
)
SUBJECT = {"201": "S201_202", "202": "S201_202"}


def check(name, condition, detail=""):

    status = "PASSED" if condition else "FAILED"
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))

    if not condition:
        raise SystemExit(f"Verification failed: {name}")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["clean", "standard"],
                        default="clean")
    variant = parser.parse_args().variant

    npz_path = OUTPUT_DIR / f"mitbih_v5a_r1_{variant}.npz"
    json_path = OUTPUT_DIR / f"v5a_r1_{variant}_preprocessor.json"
    csv_path = TABLE_DIR / f"{variant}_beat_metadata.csv"

    print("=" * 70)
    print(f"V5a-R1 DATASET VERIFICATION (variant = {variant})")
    print("=" * 70)

    d = np.load(npz_path, allow_pickle=False)

    X = d["X"]
    X_rr = d["X_rr"]
    X_rr_raw = d["X_rr_raw"]
    y = d["y"]
    sym = d["original_symbol"]
    split = d["split"]
    uid = d["beat_uid"]
    rec = d["record_id"]
    ann = d["annotation_sample"]
    wstart = d["window_start"]

    n = len(X)

    print("\n1-4. Annotation, label, window and RR alignment")

    check("array lengths equal",
          all(len(a) == n for a in [X_rr, X_rr_raw, y, sym, split, uid, rec,
                                    ann, wstart]),
          f"n={n}")
    check("window_start == annotation_sample - 180",
          np.array_equal(wstart, ann - 180))
    check("beat_uid unique", len(np.unique(uid)) == n)
    check("beat_uid == record:sample",
          all(u == f"{r}:{a}" for u, r, a in zip(uid, rec, ann)))

    symbol_mismatch = 0
    window_max_diff = 0.0
    rr_checked = 0
    rr_max_diff = 0.0

    for r in sorted(np.unique(rec), key=int):

        idx = np.where(rec == r)[0]
        path = str(DATA_DIR / r)

        annotation = wfdb.rdann(path, "atr")
        lookup = {}
        for s, ch in zip(annotation.sample, annotation.symbol):
            if ch in SYMBOL_TO_CLASS:
                lookup[int(s)] = ch

        beat_samples = np.array(sorted(lookup), dtype=np.int64)

        for i in idx:
            if lookup.get(int(ann[i])) != sym[i]:
                symbol_mismatch += 1

        record = wfdb.rdrecord(path)
        lead = record.sig_name.index("MLII")
        signal = preprocess_signal(record.p_signal[:, lead], record.fs)

        for i in idx:
            window = signal[ann[i] - 180: ann[i] + 180]
            window_max_diff = max(window_max_diff,
                                  float(np.abs(window - X[i]).max()))

        # pre-RR check against the previous annotated beat
        pos = np.searchsorted(beat_samples, ann[idx])
        for i, p in zip(idx, pos):
            if p > 0 and np.isfinite(X_rr_raw[i, 0]):
                expected = np.log((ann[i] - beat_samples[p - 1]) / 360 * 1000)
                rr_max_diff = max(rr_max_diff,
                                  abs(float(X_rr_raw[i, 0]) - expected))
                rr_checked += 1

    check("original_symbol re-read from .atr", symbol_mismatch == 0,
          f"mismatches={symbol_mismatch}")
    check("AAMI label matches EC57 mapping of symbol",
          all(SYMBOL_TO_CLASS[s] == c for s, c in zip(sym, y)))
    check("no Q beats in model dataset", "Q" not in set(y))
    check("ECG windows match preprocessed signal", window_max_diff < 1e-5,
          f"max|diff|={window_max_diff:.2e}")
    check("log pre-RR matches annotation intervals", rr_max_diff < 1e-4,
          f"checked={rr_checked}, max|diff|={rr_max_diff:.2e}")

    print("\n5. Leakage")

    records_by_split = {
        sp: set(rec[split == sp]) for sp in ["train", "validation", "test"]
    }

    check("no paced records", not (set(rec) & PACED))
    check("test records == DS2", records_by_split["test"] == DS2)
    check("train/validation contain no DS2 record",
          not ((records_by_split["train"] | records_by_split["validation"])
               & DS2))
    check("records disjoint across splits",
          not (records_by_split["train"] & records_by_split["validation"])
          and not (records_by_split["train"] & records_by_split["test"])
          and not (records_by_split["validation"] & records_by_split["test"]))

    subjects = {
        sp: {SUBJECT.get(r, r) for r in recs}
        for sp, recs in records_by_split.items()
    }
    tv = subjects["train"] & subjects["validation"]
    vt = subjects["validation"] & subjects["test"]
    tt = subjects["train"] & subjects["test"]

    check("no subject shared train/validation", not tv)
    check("no subject shared validation/test", not vt)

    if variant == "clean":
        check("no subject shared train/test", not tt)
    else:
        check("only documented 201/202 subject shared train/test",
              tt <= {"S201_202"}, f"shared={sorted(tt)}")

    print("\n6. Train-only RR preprocessing")

    with open(json_path, encoding="utf-8") as fh:
        params = json.load(fh)["rr_preprocessing"]

    train = split == "train"
    raw = X_rr_raw.astype(np.float64)

    medians = np.nanmedian(raw[train], axis=0)
    imputed = np.where(np.isnan(raw), medians, raw)
    means = imputed[train].mean(axis=0)
    stds = imputed[train].std(axis=0)

    check("medians from train only", np.allclose(medians, params["medians"]))
    check("means from train only", np.allclose(means, params["means"]))
    check("stds from train only", np.allclose(stds, params["stds"]))
    check("X_rr reproducible from X_rr_raw",
          np.allclose((imputed - means) / stds, X_rr, atol=1e-5))

    all_means = np.where(
        np.isnan(raw), np.nanmedian(raw, axis=0), raw).mean(axis=0)
    check("parameters differ from all-data fit (sanity)",
          not np.allclose(all_means, params["means"]))

    print("\n7. NPZ <-> metadata CSV alignment")

    meta = pd.read_csv(csv_path, dtype={"record_id": str})
    meta = meta[meta["in_model"] == 1].reset_index(drop=True)

    check("CSV model rows == NPZ rows", len(meta) == n)
    check("beat_uid order identical",
          np.array_equal(meta["beat_uid"].to_numpy(dtype=str), uid))
    check("symbols identical",
          np.array_equal(meta["original_symbol"].to_numpy(dtype=str), sym))
    check("splits identical",
          np.array_equal(meta["split"].to_numpy(dtype=str), split))

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()

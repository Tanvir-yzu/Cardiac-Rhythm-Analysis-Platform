"""
Error analysis: how each record's normal beats look.

Run this AFTER evaluate_cnn_v4r.py. It only describes the data
for the thesis (why records like 213 are hard); nothing in the
model is chosen from it.

For the normal (N) beats of every record it reports:
- baseline offset   : median value of the window (mV)
- peak-to-peak      : max - min of the window (mV)
- QRS width (ms)    : samples near the R peak that are above half
                      of the beat's largest deflection
- edge activity     : how much signal is in the first and last
                      100 ms of the window (neighbour beats)

and draws the average N beat of chosen records next to the
average DS1 training N, V and F beats.

Run (Windows, from the repo folder):
    python ai_engine\\evaluation\\describe_record_morphology.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

FS = 360
CENTER = 180

DATA_FILE = BASE_DIR / "data" / "processed" / "mitbih_beats_ds1_ds2.npz"
TABLE_PATH = BASE_DIR / "research" / "tables" / "cnn_v4r" / "record_morphology_n_beats.csv"
FIGURE_PATH = BASE_DIR / "research" / "figures" / "record_average_beats.png"

PLOT_RECORDS = ["213", "117"]


def beat_features(X):

    """Per-beat numbers from raw windows [beats, 360]."""

    X = np.asarray(X, dtype=np.float32)

    offset = np.median(X, axis=1)
    centred = X - offset[:, None]

    peak_to_peak = X.max(axis=1) - X.min(axis=1)

    # QRS width: within +/- 100 ms of the R peak.
    half = int(0.1 * FS)
    core = np.abs(centred[:, CENTER - half:CENTER + half])
    above = core >= 0.5 * core.max(axis=1, keepdims=True)
    qrs_width_ms = above.sum(axis=1) / FS * 1000

    edge = int(0.1 * FS)
    total = np.abs(centred).sum(axis=1) + 1e-6
    edge_share = (
        np.abs(centred[:, :edge]).sum(axis=1)
        + np.abs(centred[:, -edge:]).sum(axis=1)
    ) / total

    return pd.DataFrame({
        "offset_mV": offset,
        "peak_to_peak_mV": peak_to_peak,
        "qrs_width_ms": qrs_width_ms,
        "edge_share": edge_share,
    })


def record_table(X, y, split, records):

    normal = y == "N"

    feats = beat_features(X[normal])
    feats["record"] = records[normal]
    feats["split"] = split[normal]

    table = feats.groupby(["record", "split"]).median().reset_index()
    table.insert(2, "N_beats", feats.groupby(["record", "split"]).size().to_numpy())

    return table


def main():

    with np.load(DATA_FILE) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(str)
        split = data["split"].astype(str)
        records = data["records"].astype(str)

    keep = split != "excluded"
    X, y, split, records = X[keep], y[keep], split[keep], records[keep]

    table = record_table(X, y, split, records)

    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_PATH, index=False)

    train_n = table[table["split"] == "train"]

    print("Normal beats per record (medians):")
    print(table.sort_values("peak_to_peak_mV").to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))

    print("\nRange over DS1 training records:")
    print(train_n[["offset_mV", "peak_to_peak_mV", "qrs_width_ms", "edge_share"]]
          .describe().loc[["min", "max"]].to_string(float_format=lambda v: f"{v:.3f}"))

    # --------------------------------------------------------
    # Average beats figure
    # --------------------------------------------------------

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_ms = (np.arange(X.shape[1]) - CENTER) / FS * 1000
    centred = X - np.median(X, axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(9, 5))

    for label, style in [("N", "-"), ("V", "--"), ("F", ":")]:
        mask = (split == "train") & (y == label)
        ax.plot(t_ms, centred[mask].mean(axis=0), style, color="grey",
                label=f"DS1 training {label} (average)")

    for record in PLOT_RECORDS:
        mask = (records == record) & (y == "N")
        if mask.any():
            ax.plot(t_ms, centred[mask].mean(axis=0),
                    label=f"Record {record} N (average)")

    ax.set_xlabel("Time from R peak (ms)")
    ax.set_ylabel("mV (beat median removed)")
    ax.set_title("Average beats: test records vs DS1 training classes")
    ax.legend()
    plt.tight_layout()

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURE_PATH, dpi=200)

    print(f"\nTable: {TABLE_PATH}")
    print(f"Figure: {FIGURE_PATH}")


if __name__ == "__main__":
    main()

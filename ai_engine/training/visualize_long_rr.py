
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"
AUDIT_FILE = BASE_DIR / "research" / "tables" / "v5a_long_rr_audit.csv"
OUTPUT_DIR = BASE_DIR / "research" / "figures" / "long_rr_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 360
THRESHOLD_MS = 3000
CONTEXT_SECONDS = 5

PREFERRED_LEADS = ["MLII", "II", "ECG"]


def select_channel(record):
    names = record.sig_name

    for preferred in PREFERRED_LEADS:
        if preferred in names:
            return names.index(preferred)

    return 0


def load_record(record_name):
    path = DATA_DIR / str(record_name)

    record = wfdb.rdrecord(str(path))
    annotation = wfdb.rdann(str(path), "atr")

    channel = select_channel(record)
    signal = record.p_signal[:, channel]

    return (
        signal,
        record.fs,
        record.sig_name[channel],
        annotation,
    )


def get_annotation_context(annotation, start, end):
    mask = (
        (annotation.sample >= start)
        & (annotation.sample <= end)
    )

    samples = annotation.sample[mask]
    symbols = np.array(annotation.symbol)[mask]

    return list(zip(samples, symbols))


def plot_gap(row):
    record_name = str(row["record"])

    signal, fs, lead, annotation = load_record(record_name)

    previous_peak = int(row["previous_detected_sample"])
    next_peak = int(row["next_detected_sample"])

    current_sample = int(row["current_sample"])

    midpoint = (previous_peak + next_peak) // 2

    margin = int(CONTEXT_SECONDS * fs)

    start = max(0, previous_peak - margin)
    end = min(len(signal), next_peak + margin)

    x = np.arange(start, end)
    time = x / fs

    fig, ax = plt.subplots(figsize=(16, 6))

    ax.plot(
        time,
        signal[start:end],
        linewidth=0.8,
        label="ECG",
    )

    # Previous and next detected peaks
    ax.axvline(
        previous_peak / fs,
        linestyle="--",
        label="Previous XQRS peak",
    )

    ax.axvline(
        next_peak / fs,
        linestyle="--",
        label="Next XQRS peak",
    )

    # Current annotated beat
    ax.axvline(
        current_sample / fs,
        linestyle=":",
        label="Current reference beat",
    )

    # Reference annotations in the displayed window
    context = get_annotation_context(
        annotation,
        start,
        end,
    )

    for sample, symbol in context:
        ax.axvline(
            sample / fs,
            alpha=0.25,
            linewidth=0.8,
        )

        ax.annotate(
            symbol,
            (sample / fs, signal[sample]),
            fontsize=8,
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
        )

    pre_rr = float(row["pre_rr_ms"])
    post_rr = float(row["post_rr_ms"])

    ax.set_title(
        f"Record {record_name} | Lead {lead} | "
        f"Pre RR: {pre_rr:.1f} ms | "
        f"Post RR: {post_rr:.1f} ms"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("ECG amplitude")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    filename = (
        f"record_{record_name}_"
        f"sample_{current_sample}.png"
    )

    output_path = OUTPUT_DIR / filename

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return output_path


def main():
    df = pd.read_csv(AUDIT_FILE)

    long_rows = df[
        (df["pre_rr_ms"] > THRESHOLD_MS)
        | (df["post_rr_ms"] > THRESHOLD_MS)
    ].copy()

    # Each long interval can appear twice:
    # once as the previous beat's post_rr and
    # once as the next beat's pre_rr.
    # Keep one representative row per detected gap.
    long_rows = long_rows.drop_duplicates(
        subset=["record", "previous_detected_sample",
                "next_detected_sample"]
    )

    print(f"Unique long gaps: {len(long_rows)}")

    for index, (_, row) in enumerate(long_rows.iterrows(), 1):
        try:
            output = plot_gap(row)

            print(
                f"[{index}/{len(long_rows)}] Saved: {output}"
            )

        except Exception as error:
            print(
                f"[ERROR] Record {row['record']}, "
                f"sample {row['current_sample']}: {error}"
            )

    print("\nVisualization completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

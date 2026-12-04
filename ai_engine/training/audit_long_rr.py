
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from wfdb import processing


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"

INPUT_CSV = (
    BASE_DIR
    / "research"
    / "tables"
    / "mitbih_rr_features.csv"
)

OUTPUT_CSV = (
    BASE_DIR
    / "research"
    / "tables"
    / "v5a_long_rr_audit.csv"
)

THRESHOLD_MS = 3000
CONTEXT_BEATS = 3


def main():

    df = pd.read_csv(INPUT_CSV)

    long_rows = df[
        (df["pre_rr"] > THRESHOLD_MS)
        | (df["post_rr"] > THRESHOLD_MS)
    ].copy()

    print("Long RR rows:", len(long_rows))

    reports = []

    for record_name, rows in long_rows.groupby("record"):

        record_path = DATA_DIR / str(record_name)

        record = wfdb.rdrecord(str(record_path))

        annotation = wfdb.rdann(
            str(record_path),
            extension="atr"
        )

        lead_names = [
            name.upper().strip()
            for name in record.sig_name
        ]

        selected_lead = str(
            rows.iloc[0]["lead"]
        ).upper().strip()

        if selected_lead not in lead_names:
            raise ValueError(
                f"Lead not found: {record_name}, {selected_lead}"
            )

        channel_index = lead_names.index(selected_lead)

        ecg = record.p_signal[:, channel_index].astype(
            np.float32
        )

        fs = float(record.fs)

        detected = np.asarray(
            processing.xqrs_detect(
                sig=ecg,
                fs=fs,
                verbose=False
            ),
            dtype=np.int64
        )

        detected.sort()

        ann_samples = np.asarray(
            annotation.sample,
            dtype=np.int64
        )

        ann_symbols = np.asarray(
            annotation.symbol
        )

        for _, row in rows.iterrows():

            sample = int(row["r_peak_sample"])

            peak_index = int(
                np.argmin(
                    np.abs(detected - sample)
                )
            )

            previous_peaks = detected[
                max(0, peak_index - CONTEXT_BEATS):
                peak_index + 1
            ]

            next_peaks = detected[
                peak_index:
                min(len(detected), peak_index + CONTEXT_BEATS + 1)
            ]

            # Annotation context around this sample.
            left = np.searchsorted(
                ann_samples,
                sample,
                side="left"
            )

            start = max(
                0,
                left - CONTEXT_BEATS
            )

            end = min(
                len(ann_samples),
                left + CONTEXT_BEATS + 1
            )

            annotation_context = [
                f"{int(s)}:{str(sym)}"
                for s, sym in zip(
                    ann_samples[start:end],
                    ann_symbols[start:end]
                )
            ]

            previous_detected = (
                int(detected[peak_index - 1])
                if peak_index > 0
                else None
            )

            next_detected = (
                int(detected[peak_index + 1])
                if peak_index < len(detected) - 1
                else None
            )

            reports.append({

                "record": record_name,

                "lead": selected_lead,

                "annotation_symbol": row[
                    "annotation_symbol"
                ],

                "current_sample": sample,

                "previous_detected_sample": previous_detected,

                "next_detected_sample": next_detected,

                "pre_rr_ms": row["pre_rr"],

                "post_rr_ms": row["post_rr"],

                "local_avg_rr_ms": row["local_avg_rr"],

                "previous_detected_context": ",".join(
                    map(str, previous_peaks)
                ),

                "next_detected_context": ",".join(
                    map(str, next_peaks)
                ),

                "annotation_context": ",".join(
                    annotation_context
                ),

            })

    result = pd.DataFrame(reports)

    result.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("\nLONG RR AUDIT")
    print("=" * 60)

    if not result.empty:

        print(
            result[
                [
                    "record",
                    "annotation_symbol",
                    "current_sample",
                    "pre_rr_ms",
                    "post_rr_ms",
                    "annotation_context"
                ]
            ].to_string(index=False)
        )

    print("\nSaved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()

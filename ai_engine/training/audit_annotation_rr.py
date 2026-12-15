
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"
CSV_FILE = BASE_DIR / "research" / "tables" / "mitbih_annotation_rr_features.csv"

TARGET_RECORDS = ["207", "232"]
CONTEXT_BEATS = 8


def inspect_record(record_name, df):
    path = DATA_DIR / record_name

    record = wfdb.rdrecord(str(path))
    ann = wfdb.rdann(str(path), "atr")

    fs = record.fs

    record_df = df[
        df["record"].astype(str) == record_name
    ]

    print(f"\n{'=' * 70}")
    print(f"RECORD {record_name} | FS={fs}")
    print(f"{'=' * 70}")

    for _, row in record_df[
        (record_df["rr_valid"] == 0)
        | (record_df["rr_valid"].isna())
    ].iterrows():

        sample = int(row["annotation_sample"])

        index = int(
            np.argmin(np.abs(ann.sample - sample))
        )

        start = max(0, index - CONTEXT_BEATS)
        end = min(len(ann.sample), index + CONTEXT_BEATS + 1)

        print(
            f"\nSample={sample}, "
            f"Symbol={row['annotation_symbol']}, "
            f"Pre={row['pre_rr_ms']}, "
            f"Post={row['post_rr_ms']}, "
            f"Valid={row['rr_valid']}"
        )

        print("Nearby reference annotations:")

        for s, symbol in zip(
            ann.sample[start:end],
            ann.symbol[start:end],
        ):
            seconds = s / fs
            print(
                f"  {int(s):>10} | "
                f"{seconds:>10.3f} sec | {symbol}"
            )


def main():
    df = pd.read_csv(CSV_FILE)

    for record_name in TARGET_RECORDS:
        inspect_record(record_name, df)

    missing = df[df["rr_valid"].isna()]

    print("\nMISSING RR ROWS")
    print(
        missing[
            ["record", "annotation_sample", "annotation_symbol", "split"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

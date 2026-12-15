
from pathlib import Path

import pandas as pd
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_CSV = (
    BASE_DIR
    / "research"
    / "tables"
    / "mitbih_annotation_rr_features_v2.csv"
)

OUTPUT_DIR = BASE_DIR / "research" / "tables"

FS = 360

MIN_RR_MS = 200.0
MAX_RR_MS = 6000.0


def main():

    df = pd.read_csv(INPUT_CSV)

    df["record"] = df["record"].astype(str)

    df = df.sort_values(
        ["record", "annotation_sample"]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Reconstruct annotation RR intervals
    # --------------------------------------------------------

    df["reconstructed_pre_rr_ms"] = np.nan
    df["reconstructed_post_rr_ms"] = np.nan

    for record, group in df.groupby("record", sort=False):

        indices = group.index.to_list()

        samples = group[
            "annotation_sample"
        ].to_numpy(dtype=np.int64)

        if len(samples) < 2:
            continue

        intervals = (
            np.diff(samples) / FS
        ) * 1000.0

        for position, row_index in enumerate(indices):

            if position > 0:

                df.loc[
                    row_index,
                    "reconstructed_pre_rr_ms"
                ] = intervals[position - 1]

            if position < len(intervals):

                df.loc[
                    row_index,
                    "reconstructed_post_rr_ms"
                ] = intervals[position]

    # --------------------------------------------------------
    # Determine individual missing reasons
    # --------------------------------------------------------

    df["pre_missing_reason"] = ""

    df["post_missing_reason"] = ""

    for idx, row in df.iterrows():

        # Pre RR
        if pd.isna(row["pre_rr_ms"]):

            if pd.isna(row["reconstructed_pre_rr_ms"]):

                reason = "record_start_boundary"

            elif row["pre_episode_mask"] == 1:

                reason = "episode_mask"

            elif row["pre_out_of_range"] == 1:

                reason = "out_of_range"

            else:

                reason = "other_missing"

            df.loc[
                idx,
                "pre_missing_reason"
            ] = reason

        # Post RR
        if pd.isna(row["post_rr_ms"]):

            if pd.isna(row["reconstructed_post_rr_ms"]):

                reason = "record_end_boundary"

            elif row["post_episode_mask"] == 1:

                reason = "episode_mask"

            elif row["post_out_of_range"] == 1:

                reason = "out_of_range"

            else:

                reason = "other_missing"

            df.loc[
                idx,
                "post_missing_reason"
            ] = reason

    # --------------------------------------------------------
    # Identify out-of-range intervals
    # --------------------------------------------------------

    interval_rows = []

    for record, group in df.groupby("record", sort=False):

        group = group.sort_values(
            "annotation_sample"
        ).reset_index(drop=True)

        for i in range(len(group) - 1):

            left = group.iloc[i]
            right = group.iloc[i + 1]

            rr_ms = (
                (
                    int(right["annotation_sample"])
                    - int(left["annotation_sample"])
                ) / FS
            ) * 1000.0

            if (
                rr_ms < MIN_RR_MS
                or rr_ms > MAX_RR_MS
            ):

                interval_rows.append({

                    "record": record,

                    "left_sample": int(
                        left["annotation_sample"]
                    ),

                    "right_sample": int(
                        right["annotation_sample"]
                    ),

                    "left_symbol": left[
                        "annotation_symbol"
                    ],

                    "right_symbol": right[
                        "annotation_symbol"
                    ],

                    "rr_ms": rr_ms,

                    "left_label": left["aami_label"],

                    "right_label": right["aami_label"],

                    "split": left["split"],

                })

    interval_df = pd.DataFrame(interval_rows)

    # --------------------------------------------------------
    # Summary by record
    # --------------------------------------------------------

    summary = df.groupby("record").agg(

        total_beats=("record", "size"),

        rr_invalid=("rr_valid", lambda x: (x == 0).sum()),

        rr_missing=("rr_missing", "sum"),

        episode_masked=("rr_episode_mask", "sum"),

        out_of_range_beats=("rr_out_of_range", "sum"),

        morphology_contaminated=(
            "morphology_contaminated",
            "sum"
        ),

        manual_exclusions=(
            "manual_morphology_exclusion",
            "sum"
        ),

        morphology_excluded=(
            "morphology_excluded",
            "sum"
        )

    ).reset_index()

    # --------------------------------------------------------
    # Missing reason summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PRE RR MISSING REASONS")
    print("=" * 70)

    print(
        df.loc[
            df["pre_missing_reason"] != "",
            "pre_missing_reason"
        ].value_counts()
    )

    print("\n" + "=" * 70)
    print("POST RR MISSING REASONS")
    print("=" * 70)

    print(
        df.loc[
            df["post_missing_reason"] != "",
            "post_missing_reason"
        ].value_counts()
    )

    # --------------------------------------------------------
    # Episode-masked beat details
    # --------------------------------------------------------

    episode_details = df[
        df["rr_episode_mask"] == 1
    ][
        [
            "record",
            "annotation_sample",
            "annotation_symbol",
            "aami_label",
            "pre_episode_mask",
            "post_episode_mask",
            "pre_rr_ms",
            "post_rr_ms",
            "split"
        ]
    ]

    print("\n" + "=" * 70)
    print("EPISODE-MASKED BEATS")
    print("=" * 70)

    print(episode_details.to_string(index=False))

    # --------------------------------------------------------
    # Morphology exclusion details
    # --------------------------------------------------------

    morphology_details = df[
        df["morphology_excluded"] == 1
    ][
        [
            "record",
            "annotation_sample",
            "annotation_symbol",
            "aami_label",
            "morphology_contaminated",
            "manual_morphology_exclusion",
            "split"
        ]
    ]

    print("\n" + "=" * 70)
    print("MORPHOLOGY EXCLUSIONS")
    print("=" * 70)

    print(
        morphology_details.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Out-of-range interval details
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("OUT-OF-RANGE INTERVALS")
    print("=" * 70)

    if len(interval_df):

        print(
            interval_df.to_string(
                index=False
            )
        )

    else:

        print("No out-of-range intervals found.")

    # --------------------------------------------------------
    # Save audit files
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(
        OUTPUT_DIR / "v5a_v2_record_audit.csv",
        index=False
    )

    interval_df.to_csv(
        OUTPUT_DIR / "v5a_v2_out_of_range_intervals.csv",
        index=False
    )

    episode_details.to_csv(
        OUTPUT_DIR / "v5a_v2_episode_masked_beats.csv",
        index=False
    )

    morphology_details.to_csv(
        OUTPUT_DIR / "v5a_v2_morphology_exclusions.csv",
        index=False
    )

    df.to_csv(
        OUTPUT_DIR / "v5a_v2_missing_reason_audit.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("AUDIT COMPLETED")
    print("=" * 70)

    print("\nGenerated files:")

    print("v5a_v2_record_audit.csv")
    print("v5a_v2_out_of_range_intervals.csv")
    print("v5a_v2_episode_masked_beats.csv")
    print("v5a_v2_morphology_exclusions.csv")
    print("v5a_v2_missing_reason_audit.csv")


if __name__ == "__main__":
    main()

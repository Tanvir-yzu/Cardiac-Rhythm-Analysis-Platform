
from pathlib import Path
import traceback

import wfdb
import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt, find_peaks


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"

REPORT_DIR = BASE_DIR / "research" / "tables"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TOLERANCE_SECONDS = 0.100

LOWCUT = 0.5
HIGHCUT = 40.0

# MIT-BIH beat annotation symbols.
# Rhythm markers such as '+' are excluded.
BEAT_SYMBOLS = {
    "N", "L", "R", "B",
    "A", "a", "J", "S",
    "V", "r", "F", "e",
    "j", "n", "E", "/",
    "f", "Q", "?"
}


# ==================================================
# 2. DOWNLOAD MIT-BIH RECORDINGS
# ==================================================

def download_dataset():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("\nGetting MIT-BIH recording list...")

    record_names = wfdb.get_record_list("mitdb")

    print("Total recordings:", len(record_names))

    missing_records = [
        name for name in record_names
        if not (DATA_DIR / f"{name}.hea").exists()
    ]

    if missing_records:

        print("\nDownloading missing recordings...")
        print("Please wait. This may take some time.")

        wfdb.dl_database(
            "mitdb",
            dl_dir=str(DATA_DIR),
            records=missing_records
        )

        print("Download completed.")

    else:
        print("All recordings are already downloaded.")

    return record_names


# ==================================================
# 3. SELECT ECG CHANNEL
# ==================================================

def select_channel(record):

    channel_names = [
        name.upper()
        for name in record.sig_name
    ]

    preferred_leads = [
        "MLII",
        "II",
        "ECG"
    ]

    for lead in preferred_leads:

        if lead in channel_names:
            return channel_names.index(lead)

    return 0


# ==================================================
# 4. BANDPASS FILTER
# ==================================================

def bandpass_filter(signal, fs):

    nyquist = fs / 2

    if HIGHCUT >= nyquist:
        raise ValueError(
            f"Sampling rate {fs} Hz is too low "
            f"for {HIGHCUT} Hz highcut."
        )

    sos = butter(
        4,
        [LOWCUT, HIGHCUT],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    return sosfiltfilt(sos, signal)


# ==================================================
# 5. R-PEAK DETECTION
# ==================================================

def detect_r_peaks(signal, fs):

    minimum_distance = int(0.25 * fs)

    prominence = max(
        0.15,
        0.5 * np.std(signal)
    )

    peaks, _ = find_peaks(
        signal,
        distance=minimum_distance,
        prominence=prominence
    )

    return peaks


# ==================================================
# 6. LOAD REFERENCE BEAT ANNOTATIONS
# ==================================================

def load_reference_annotations(record_name):

    annotation = wfdb.rdann(
    str(DATA_DIR / record_name),
    extension="atr"
)

    reference_samples = np.array([
        sample
        for sample, symbol in zip(
            annotation.sample,
            annotation.symbol
        )
        if symbol in BEAT_SYMBOLS
    ], dtype=int)

    return reference_samples


# ==================================================
# 7. MATCH REFERENCE AND DETECTED PEAKS
# ==================================================

def evaluate_peaks(
    reference_samples,
    detected_peaks,
    fs
):

    tolerance_samples = int(
        round(TOLERANCE_SECONDS * fs)
    )

    used_detected = set()

    timing_errors = []

    true_positive = 0

    for reference in reference_samples:

        left = np.searchsorted(
            detected_peaks,
            reference - tolerance_samples,
            side="left"
        )

        right = np.searchsorted(
            detected_peaks,
            reference + tolerance_samples,
            side="right"
        )

        candidates = [
            index
            for index in range(left, right)
            if index not in used_detected
        ]

        if candidates:

            best_index = min(
                candidates,
                key=lambda index: abs(
                    int(detected_peaks[index])
                    - int(reference)
                )
            )

            used_detected.add(best_index)

            true_positive += 1

            timing_errors.append(
                abs(
                    int(detected_peaks[best_index])
                    - int(reference)
                ) / fs
            )

    false_positive = (
        len(detected_peaks) - true_positive
    )

    false_negative = (
        len(reference_samples) - true_positive
    )

    sensitivity = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0
    )

    ppv = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0
    )

    f1_score = (
        2 * sensitivity * ppv / (sensitivity + ppv)
        if sensitivity + ppv else 0
    )

    mean_timing_error_ms = (
        np.mean(timing_errors) * 1000
        if timing_errors else np.nan
    )

    return {
        "TP": true_positive,
        "FP": false_positive,
        "FN": false_negative,
        "Sensitivity": sensitivity * 100,
        "PPV": ppv * 100,
        "F1_Score": f1_score * 100,
        "Mean_Timing_Error_ms": mean_timing_error_ms
    }


# ==================================================
# 8. PROCESS ONE RECORDING
# ==================================================

def process_record(record_name):

    record_path = DATA_DIR / record_name

    record = wfdb.rdrecord(str(record_path))

    fs = record.fs

    channel_index = select_channel(record)

    signal = record.p_signal[:, channel_index]

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains invalid values.")

    filtered_signal = bandpass_filter(
        signal,
        fs
    )

    detected_peaks = detect_r_peaks(
        filtered_signal,
        fs
    )

    reference_samples = load_reference_annotations(
        record_name
    )

    result = evaluate_peaks(
        reference_samples,
        detected_peaks,
        fs
    )

    result.update({
        "Record": record_name,
        "Sampling_Rate": fs,
        "Channel": record.sig_name[channel_index],
        "Duration_Minutes": (
            record.sig_len / fs / 60
        ),
        "Reference_Peaks": len(reference_samples),
        "Detected_Peaks": len(detected_peaks)
    })

    return result


# ==================================================
# 9. MAIN EVALUATION
# ==================================================

def main():

    record_names = download_dataset()

    results = []
    failed_records = []

    print("\n======================================")
    print("MIT-BIH MULTI-RECORD EVALUATION")
    print("======================================")

    for index, record_name in enumerate(
        record_names,
        start=1
    ):

        print(
            f"\n[{index}/{len(record_names)}] "
            f"Processing record {record_name}..."
        )

        try:

            result = process_record(record_name)

            results.append(result)

            print(
                f"TP: {result['TP']} | "
                f"FP: {result['FP']} | "
                f"FN: {result['FN']}"
            )

            print(
                f"Sensitivity: "
                f"{result['Sensitivity']:.2f}% | "
                f"PPV: {result['PPV']:.2f}% | "
                f"F1: {result['F1_Score']:.2f}%"
            )

        except Exception as error:

            print("ERROR:", str(error))

            failed_records.append({
                "Record": record_name,
                "Error": str(error)
            })

            traceback.print_exc()

    # ==========================================
    # 10. SAVE PER-RECORD RESULTS
    # ==========================================

    if not results:

        print("\nNo recordings were evaluated.")
        return

    df = pd.DataFrame(results)

    df = df.sort_values("Record")

    detail_path = (
        REPORT_DIR / "mitbih_rpeak_record_results.csv"
    )

    df.to_csv(
        detail_path,
        index=False,
        float_format="%.4f"
    )

    # ==========================================
    # 11. OVERALL MICRO METRICS
    # ==========================================

    total_tp = int(df["TP"].sum())
    total_fp = int(df["FP"].sum())
    total_fn = int(df["FN"].sum())

    micro_sensitivity = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0
    )

    micro_ppv = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0
    )

    micro_f1 = (
        2 * micro_sensitivity * micro_ppv
        / (micro_sensitivity + micro_ppv)
        if micro_sensitivity + micro_ppv else 0
    )

    # ==========================================
    # 12. MACRO METRICS
    # ==========================================

    macro_sensitivity = df["Sensitivity"].mean()
    macro_ppv = df["PPV"].mean()
    macro_f1 = df["F1_Score"].mean()

    macro_timing_error = (
        df["Mean_Timing_Error_ms"].mean()
    )

    summary = {
        "Total_Records": len(record_names),
        "Successfully_Evaluated": len(df),
        "Failed_Records": len(failed_records),
        "Tolerance_ms": TOLERANCE_SECONDS * 1000,

        "Total_TP": total_tp,
        "Total_FP": total_fp,
        "Total_FN": total_fn,

        "Micro_Sensitivity_Percent": (
            micro_sensitivity * 100
        ),
        "Micro_PPV_Percent": (
            micro_ppv * 100
        ),
        "Micro_F1_Percent": (
            micro_f1 * 100
        ),

        "Macro_Sensitivity_Percent": macro_sensitivity,
        "Macro_PPV_Percent": macro_ppv,
        "Macro_F1_Percent": macro_f1,

        "Macro_Mean_Timing_Error_ms": macro_timing_error
    }

    summary_path = (
        REPORT_DIR / "mitbih_rpeak_summary.csv"
    )

    pd.DataFrame(
        [summary]
    ).to_csv(
        summary_path,
        index=False,
        float_format="%.4f"
    )

    # ==========================================
    # 13. SAVE FAILED RECORDS
    # ==========================================

    if failed_records:

        failed_path = (
            REPORT_DIR / "mitbih_failed_records.csv"
        )

        pd.DataFrame(
            failed_records
        ).to_csv(
            failed_path,
            index=False
        )

    # ==========================================
    # 14. PRINT FINAL REPORT
    # ==========================================

    print("\n======================================")
    print("FINAL MIT-BIH EVALUATION REPORT")
    print("======================================")

    print("Total records:", len(record_names))
    print("Successfully evaluated:", len(df))
    print("Failed records:", len(failed_records))

    print("\nTotal TP:", total_tp)
    print("Total FP:", total_fp)
    print("Total FN:", total_fn)

    print("\n========== MICRO METRICS ==========")

    print(
        f"Sensitivity: {micro_sensitivity * 100:.2f}%"
    )

    print(
        f"PPV: {micro_ppv * 100:.2f}%"
    )

    print(
        f"F1-score: {micro_f1 * 100:.2f}%"
    )

    print("\n========== MACRO METRICS ==========")

    print(
        f"Sensitivity: {macro_sensitivity:.2f}%"
    )

    print(
        f"PPV: {macro_ppv:.2f}%"
    )

    print(
        f"F1-score: {macro_f1:.2f}%"
    )

    print(
        f"Mean timing error: "
        f"{macro_timing_error:.2f} ms"
    )

    print("\n========== REPORT FILES ==========")

    print("Per-record:", detail_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()

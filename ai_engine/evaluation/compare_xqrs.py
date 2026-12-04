
from pathlib import Path
import traceback

import wfdb
from wfdb import processing

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"

OUTPUT_DIR = BASE_DIR / "research" / "tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

MATCH_TOLERANCE_MS = 100

BEAT_SYMBOLS = {
    "N", "L", "R", "B",
    "A", "a", "J", "S",
    "V", "r", "F", "e",
    "j", "n", "E", "/",
    "f", "Q", "?"
}

PREFERRED_LEADS = ["MLII", "II", "ECG"]


# ============================================================
# LOAD ECG RECORD AND REFERENCE ANNOTATIONS
# ============================================================

def load_record(record_name):

    record_path = DATA_DIR / record_name

    header_path = record_path.with_suffix(".hea")
    signal_path = record_path.with_suffix(".dat")
    annotation_path = record_path.with_suffix(".atr")

    if not header_path.exists():
        raise FileNotFoundError(
            f"Header file missing: {header_path}"
        )

    if not signal_path.exists():
        raise FileNotFoundError(
            f"Signal file missing: {signal_path}"
        )

    if not annotation_path.exists():
        raise FileNotFoundError(
            f"Annotation file missing: {annotation_path}"
        )

    record = wfdb.rdrecord(str(record_path))

    annotation = wfdb.rdann(
        str(record_path),
        extension="atr"
    )

    signal = record.p_signal

    if signal is None:
        raise ValueError("ECG signal is empty.")

    fs = float(record.fs)

    if not np.isfinite(signal).all():
        raise ValueError("ECG signal contains NaN or infinity.")

    # Select the preferred ECG lead
    channel_names = [
        name.upper().strip()
        for name in record.sig_name
    ]

    channel_index = 0

    for lead in PREFERRED_LEADS:

        if lead in channel_names:

            channel_index = channel_names.index(lead)
            break

    ecg = signal[:, channel_index].astype(np.float64)

    return ecg, fs, annotation, record.sig_name[channel_index]


# ============================================================
# GET REFERENCE R-PEAK POSITIONS
# ============================================================

def get_reference_beats(annotation):

    positions = []

    for sample, symbol in zip(
        annotation.sample,
        annotation.symbol
    ):

        if symbol in BEAT_SYMBOLS:
            positions.append(int(sample))

    return np.asarray(positions, dtype=np.int64)


# ============================================================
# XQRS DETECTION
# ============================================================

def detect_xqrs(ecg, fs):

    if len(ecg) < int(fs * 2):
        raise ValueError("ECG signal is too short.")

    # XQRS performs its own internal signal processing.
    # Pass the selected ECG signal directly.

    detected_peaks = processing.xqrs_detect(
        sig=ecg,
        fs=fs,
        verbose=False
    )

    detected_peaks = np.asarray(
        detected_peaks,
        dtype=np.int64
    )

    return np.sort(detected_peaks)


# ============================================================
# MATCH DETECTED PEAKS WITH REFERENCE
# ============================================================

def match_peaks(reference, detected, tolerance, fs):

    reference = np.sort(
        np.asarray(reference, dtype=np.int64)
    )

    detected = np.sort(
        np.asarray(detected, dtype=np.int64)
    )

    matched = np.zeros(
        len(reference),
        dtype=bool
    )

    tp = 0
    fp = 0

    errors = []

    for peak in detected:

        distances = np.abs(reference - peak)

        candidates = np.where(
            (distances <= tolerance) & (~matched)
        )[0]

        if len(candidates) > 0:

            best_index = candidates[
                np.argmin(distances[candidates])
            ]

            matched[best_index] = True

            tp += 1

            errors.append(
                abs(
                    int(reference[best_index]) - int(peak)
                )
            )

        else:

            fp += 1

    fn = int(np.sum(~matched))

    # Sensitivity
    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0
    )

    # Positive Predictive Value
    ppv = (
        tp / (tp + fp)
        if (tp + fp) > 0 else 0
    )

    # F1-score
    f1 = (
        2 * sensitivity * ppv / (sensitivity + ppv)
        if (sensitivity + ppv) > 0 else 0
    )

    # Mean timing error in milliseconds
    mean_error_ms = (
        np.mean(errors) / fs * 1000
        if errors else 0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Reference_Beats": len(reference),
        "Detected_Beats": len(detected),
        "Sensitivity": sensitivity * 100,
        "PPV": ppv * 100,
        "F1": f1 * 100,
        "Mean_Error_ms": mean_error_ms
    }


# ============================================================
# CALCULATE MICRO METRICS
# ============================================================

def calculate_micro_metrics(df):

    total_tp = int(df["TP"].sum())
    total_fp = int(df["FP"].sum())
    total_fn = int(df["FN"].sum())

    sensitivity = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0
    )

    ppv = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0
    )

    f1 = (
        2 * sensitivity * ppv / (sensitivity + ppv)
        if sensitivity + ppv > 0 else 0
    )

    return {
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Sensitivity": sensitivity * 100,
        "PPV": ppv * 100,
        "F1": f1 * 100
    }


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 55)
    print("MIT-BIH XQRS MULTI-RECORD EVALUATION")
    print("=" * 55)

    # Get all MIT-BIH record names
    records = wfdb.get_record_list("mitdb")

    results = []
    failures = []

    for index, record_name in enumerate(
        records,
        start=1
    ):

        print(
            f"\n[{index}/{len(records)}] "
            f"Processing record {record_name}..."
        )

        try:

            # Load ECG and annotations
            ecg, fs, annotation, selected_lead = load_record(
                record_name
            )

            # Reference beat positions
            reference = get_reference_beats(
                annotation
            )

            # XQRS detected positions
            detected = detect_xqrs(
                ecg,
                fs
            )

            # Convert tolerance from ms to samples
            tolerance_samples = int(
                MATCH_TOLERANCE_MS * fs / 1000
            )

            # Calculate evaluation metrics
            metrics = match_peaks(
                reference=reference,
                detected=detected,
                tolerance=tolerance_samples,
                fs=fs
            )

            metrics["Record"] = record_name
            metrics["Sampling_Rate"] = fs
            metrics["Selected_Lead"] = selected_lead

            results.append(metrics)

            print(
                f"TP: {metrics['TP']} | "
                f"FP: {metrics['FP']} | "
                f"FN: {metrics['FN']}"
            )

            print(
                f"Sensitivity: {metrics['Sensitivity']:.2f}% | "
                f"PPV: {metrics['PPV']:.2f}% | "
                f"F1: {metrics['F1']:.2f}%"
            )

        except Exception as error:

            print(f"FAILED: {error}")

            failures.append({
                "Record": record_name,
                "Error": str(error)
            })

            traceback.print_exc()

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results_df = pd.DataFrame(results)

    results_file = (
        OUTPUT_DIR / "mitbih_xqrs_record_results.csv"
    )

    results_df.to_csv(
        results_file,
        index=False
    )

    failures_df = pd.DataFrame(failures)

    failures_file = (
        OUTPUT_DIR / "mitbih_xqrs_failed_records.csv"
    )

    failures_df.to_csv(
        failures_file,
        index=False
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 55)
    print("FINAL MIT-BIH XQRS EVALUATION REPORT")
    print("=" * 55)

    print("Total records:", len(records))
    print("Successfully evaluated:", len(results))
    print("Failed records:", len(failures))

    if not results_df.empty:

        micro = calculate_micro_metrics(
            results_df
        )

        print("\n========== MICRO METRICS ==========")

        print("Total TP:", micro["TP"])
        print("Total FP:", micro["FP"])
        print("Total FN:", micro["FN"])

        print(
            f"Sensitivity: {micro['Sensitivity']:.2f}%"
        )

        print(
            f"PPV: {micro['PPV']:.2f}%"
        )

        print(
            f"F1-score: {micro['F1']:.2f}%"
        )

        print("\n========== MACRO METRICS ==========")

        print(
            f"Sensitivity: "
            f"{results_df['Sensitivity'].mean():.2f}%"
        )

        print(
            f"PPV: "
            f"{results_df['PPV'].mean():.2f}%"
        )

        print(
            f"F1-score: "
            f"{results_df['F1'].mean():.2f}%"
        )

        print(
            f"Mean timing error: "
            f"{results_df['Mean_Error_ms'].mean():.2f} ms"
        )

    print("\n========== OUTPUT FILES ==========")

    print("Results:", results_file)
    print("Failures:", failures_file)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()

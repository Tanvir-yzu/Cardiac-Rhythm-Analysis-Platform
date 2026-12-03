from pathlib import Path

import wfdb
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------------
# 1. Project paths
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw" / "mitdb"

DATA_DIR.mkdir(parents=True, exist_ok=True)

RECORD_NAME = "100"
RECORD_PATH = DATA_DIR / RECORD_NAME

# -----------------------------------
# 2. Download MIT-BIH record 100
# -----------------------------------

if not (DATA_DIR / "100.hea").exists():
    print("Downloading MIT-BIH record 100...")

    wfdb.dl_database(
        "mitdb",
        dl_dir=str(DATA_DIR),
        records=[RECORD_NAME]
    )
else:
    print("Record 100 already downloaded.")

# -----------------------------------
# 3. Load ECG signal
# -----------------------------------

record = wfdb.rdrecord(str(RECORD_PATH))

signal = record.p_signal
sampling_rate = record.fs

print("\n========== ECG RECORD INFO ==========")
print("Record:", RECORD_NAME)
print("Sampling Rate:", sampling_rate, "Hz")
print("Number of Samples:", record.sig_len)
print("Number of Channels:", record.n_sig)
print("Channel Names:", record.sig_name)
print("Signal Shape:", signal.shape)

# -----------------------------------
# 4. Load original annotations
# -----------------------------------

annotation = wfdb.rdann(
    str(RECORD_PATH),
    extension="atr"
)

print("\n========== ANNOTATION INFO ==========")
print("Total Annotations:", len(annotation.sample))
print("First 20 Annotation Symbols:")

for sample, symbol in zip(
    annotation.sample[:20],
    annotation.symbol[:20]
):
    print("Sample:", sample, "| Symbol:", symbol)

# -----------------------------------
# 5. Plot first 10 seconds of ECG
# -----------------------------------

duration = 10

number_of_samples = int(duration * sampling_rate)

ecg_signal = signal[:number_of_samples, 0]

time_axis = np.arange(len(ecg_signal)) / sampling_rate

# Select annotations within first 10 seconds
annotation_mask = annotation.sample < number_of_samples

annotation_samples = annotation.sample[annotation_mask]
annotation_symbols = np.array(annotation.symbol)[annotation_mask]

plt.figure(figsize=(16, 6))

plt.plot(
    time_axis,
    ecg_signal,
    linewidth=0.8,
    label="ECG Signal"
)

# Mark annotated beats
for sample, symbol in zip(
    annotation_samples,
    annotation_symbols
):
    plt.scatter(
        sample / sampling_rate,
        ecg_signal[sample],
        s=25
    )

    plt.annotate(
        symbol,
        (sample / sampling_rate, ecg_signal[sample]),
        fontsize=8
    )

plt.title("MIT-BIH ECG Record 100 - First 10 Seconds")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (mV)")
plt.grid(True)
plt.legend()
plt.tight_layout()

# Save graph
output_path = BASE_DIR / "research" / "figures" / "mitbih_record_100.png"
output_path.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output_path, dpi=150)

print("\nECG graph saved at:", output_path)

plt.show()
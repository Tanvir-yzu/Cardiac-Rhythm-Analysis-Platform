
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "research"
    / "tables"
    / "mitbih_beat_metadata.csv"
)

OUTPUT_DIR = BASE_DIR / "research" / "tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

classes = ["N", "S", "V", "F", "Q"]

# Count each AAMI class for every patient.
patient_table = pd.crosstab(
    df["patient_group"],
    df["aami_label"]
).reindex(columns=classes, fill_value=0)

patient_table["total_beats"] = patient_table.sum(axis=1)

# Save patient-level class distribution.
output_file = OUTPUT_DIR / "mitbih_patient_class_distribution.csv"

patient_table.to_csv(output_file)

print("\n========== PATIENT CLASS DISTRIBUTION ==========\n")
print(patient_table.to_string())

print("\n========== PATIENTS CONTAINING RARE CLASSES ==========\n")

for class_name in ["F", "Q", "S", "V"]:

    patients = patient_table[
        patient_table[class_name] > 0
    ][class_name].sort_values(ascending=False)

    print(f"\nClass {class_name}:")
    print(patients.to_string())

print("\n========== TOTAL PATIENTS ==========")
print(len(patient_table))

print("\nSaved:", output_file)

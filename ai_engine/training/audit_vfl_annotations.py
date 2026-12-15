
from pathlib import Path
import wfdb

BASE_DIR = Path(__file__).resolve().parents[2]
RECORD_PATH = BASE_DIR / "data" / "raw" / "mitdb" / "207"

FS = 360
MIN_GAP_SECONDS = 3.0

BEAT_SYMBOLS = set("NLRejAaJSVEF/fQ")
EPISODE_MARKERS = {"!", "[", "]"}


def audit_gaps():
    ann = wfdb.rdann(str(RECORD_PATH), "atr")

    samples = ann.sample
    symbols = ann.symbol
    aux_notes = ann.aux_note

    beat_indices = [
        i for i, symbol in enumerate(symbols)
        if symbol in BEAT_SYMBOLS
    ]

    print(f"Record 207 | FS={FS}")
    print("=" * 90)

    for left_idx, right_idx in zip(
        beat_indices[:-1], beat_indices[1:]
    ):
        left_sample = int(samples[left_idx])
        right_sample = int(samples[right_idx])

        gap_seconds = (right_sample - left_sample) / FS

        if gap_seconds < MIN_GAP_SECONDS:
            continue

        print(
            f"\n{left_sample / FS:.3f}s "
            f"{symbols[left_idx]} -> "
            f"{right_sample / FS:.3f}s "
            f"{symbols[right_idx]} | "
            f"Gap={gap_seconds:.3f}s"
        )

        inside = []

        for k in range(left_idx + 1, right_idx):
            sample = int(samples[k])
            symbol = symbols[k]
            aux = (aux_notes[k] or "").strip("\x00").strip()

            inside.append((sample / FS, symbol, aux))

        rhythm_annotations = [
            item for item in inside
            if item[1] == "+"
        ]

        flutter_marks = [
            item for item in inside
            if item[1] == "!"
        ]

        episode_marks = [
            item for item in inside
            if item[1] in EPISODE_MARKERS
        ]

        ventricular_beats = [
            item for item in inside
            if item[1] == "V"
        ]

        print("Rhythm annotations:")
        for item in rhythm_annotations:
            print(f"  {item}")

        print(f"Flutter marks (!): {len(flutter_marks)}")
        print(f"Episode markers: {episode_marks}")
        print(f"V annotations inside gap: {ventricular_beats}")

        print("All annotations inside gap:")
        for item in inside:
            print(
                f"  {item[0]:10.3f}s | "
                f"{item[1]:>3} | {item[2]}"
            )


if __name__ == "__main__":
    audit_gaps()

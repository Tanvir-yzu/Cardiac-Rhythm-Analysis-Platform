"""
SHA-256 protection manifest for the completed V5a-R1 experiment.

    python -m ai_engine.training.protect_v5a_r1 --create
        Writes research/tables/v5a_r1_cv/protection_manifest.csv
        (refuses to overwrite an existing manifest).

    python -m ai_engine.training.protect_v5a_r1 --verify
        Recomputes every checksum and reports any file that was modified,
        deleted or added. Exit code 1 on any difference.
"""

from pathlib import Path
import argparse
import hashlib
import sys

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

PROTECTED_DIRS = [
    BASE_DIR / "data" / "processed" / "v5a_r1",
    BASE_DIR / "model_artifacts" / "v5a_r1",
    BASE_DIR / "research" / "tables" / "v5a_r1",
]

PROTECTED_FILES = [
    BASE_DIR / "ai_engine" / "training" / "build_v5a_r1_dataset.py",
    BASE_DIR / "ai_engine" / "training" / "verify_v5a_r1_dataset.py",
    BASE_DIR / "ai_engine" / "training" / "train_v5a_r1.py",
    BASE_DIR / "ai_engine" / "classification" / "fusion.py",
]

MANIFEST = (
    BASE_DIR / "research" / "tables" / "v5a_r1_cv" / "protection_manifest.csv"
)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)

    return h.hexdigest()


def collect():

    files = list(PROTECTED_FILES)

    for d in PROTECTED_DIRS:
        files.extend(p for p in d.rglob("*") if p.is_file())

    rows = []

    for p in sorted(set(files)):
        rows.append({
            "path": p.relative_to(BASE_DIR).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
        })

    return pd.DataFrame(rows)


def main():

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--create", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    if args.create:

        if MANIFEST.exists():
            sys.exit(f"Manifest already exists: {MANIFEST}")

        MANIFEST.parent.mkdir(parents=True, exist_ok=True)

        current = collect()
        current.to_csv(MANIFEST, index=False)

        print(f"Protected files : {len(current)}")
        print(f"Total size      : {current['bytes'].sum() / 1e6:.1f} MB")
        print(f"Manifest written: {MANIFEST}")
        return

    if not MANIFEST.exists():
        sys.exit(f"No manifest: {MANIFEST}")

    expected = pd.read_csv(MANIFEST).set_index("path")
    current = collect().set_index("path")

    missing = sorted(set(expected.index) - set(current.index))
    added = sorted(set(current.index) - set(expected.index))
    common = sorted(set(expected.index) & set(current.index))
    changed = [
        p for p in common
        if expected.loc[p, "sha256"] != current.loc[p, "sha256"]
    ]

    print(f"Files checked: {len(common)}")
    print(f"Modified     : {len(changed)}  {changed}")
    print(f"Deleted      : {len(missing)}  {missing}")
    print(f"Added        : {len(added)}  {added}")

    if changed or missing or added:
        print("PROTECTION CHECK: FAILED")
        sys.exit(1)

    print("PROTECTION CHECK: PASSED (V5a-R1 artefacts unchanged)")


if __name__ == "__main__":
    main()

import argparse
import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data"
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "configs" / "dataset_hashes.csv"
    )

    parser.add_argument(
        "--training-only",
        action="store_true",
        help="Only verify train/dev/test files."
    )

    args = parser.parse_args()

    with args.manifest.open(
        encoding="utf-8-sig",
        newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))

    if args.training_only:
        rows = [
            row for row in rows
            if row["file"] in {
                "train.csv", "dev.csv", "test.csv"
            }
        ]

    if not rows:
        raise SystemExit("Empty verification manifest")

    passed = 0
    failed = 0

    for row in rows:

        relative_path = Path(row["dataset"]) / row["file"]
        path = args.data_dir / relative_path

        if not path.is_file():
            print(f"MISSING | {relative_path}")
            failed += 1
            continue

        expected_size = int(row["size_bytes"])
        expected_hash = row["sha256"].lower()

        size_match = path.stat().st_size == expected_size
        hash_match = sha256_file(path) == expected_hash

        if size_match and hash_match:
            print(f"PASS | {relative_path}")
            passed += 1
        else:
            print(
                f"FAIL | {relative_path} | "
                f"size_match={size_match} | "
                f"hash_match={hash_match}"
            )
            failed += 1

    print("=" * 60)
    print(f"Verified: {passed}/{len(rows)}")
    print(f"Failed: {failed}")

    if failed:
        raise SystemExit(1)

    print("DATA INTEGRITY: PASS")


if __name__ == "__main__":
    main()

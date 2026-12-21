import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    config = json.loads(
        (ROOT / "configs" / "formal_experiments.json")
        .read_text(encoding="utf-8-sig")
    )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["all"] + config["datasets"],
        default="all"
    )

    parser.add_argument(
        "--model",
        choices=["all"] + list(config["models"]),
        default="all"
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data"
    )

    parser.add_argument(
        "--check-cli",
        action="store_true"
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually train the selected models."
    )

    args = parser.parse_args()

    datasets = (
        config["datasets"]
        if args.dataset == "all"
        else [args.dataset]
    )

    models = (
        list(config["models"])
        if args.model == "all"
        else [args.model]
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    run_root = ROOT / "runs" / f"formal_{stamp}"
    run_data = run_root / "data"

    if args.check_cli:

        checker = """
import argparse
import json
import sys
from pathlib import Path

import main as entry

model_label = sys.argv[1]
config_path = Path(sys.argv[2])

cfg = json.loads(
    config_path.read_text(encoding="utf-8-sig")
)

model_class = getattr(
    getattr(entry, model_label),
    model_label
)

reader_class = getattr(
    getattr(entry, model_class.reader),
    model_class.reader
)

runner_class = getattr(
    getattr(entry, model_class.runner),
    model_class.runner
)

parser = argparse.ArgumentParser()

parser = entry.parse_global_args(parser)
parser = reader_class.parse_data_args(parser)
parser = runner_class.parse_runner_args(parser)
parser = model_class.parse_model_args(parser)

for dataset in cfg["datasets"]:

    options = {
        **cfg["common"],
        **cfg["models"][model_label],
        "dataset": dataset,
        "path": "data/",
        "model_path": "model.pt",
        "log_file": "train.log"
    }

    tokens = []

    for key, value in options.items():
        tokens.extend([f"--{key}", str(value)])

    parsed = parser.parse_args(tokens)

    assert parsed.dataset == dataset
    assert parsed.random_seed == 1
    assert parsed.epoch == 30

    print(
        f"CLI validation | {dataset} | "
        f"{model_label}: PASS"
    )
"""

        for model in models:

            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    checker,
                    model,
                    str(
                        ROOT / "configs"
                        / "formal_experiments.json"
                    )
                ],
                cwd=ROOT / "src",
                check=True
            )

    if args.execute:

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        run_root.mkdir(parents=True, exist_ok=False)

        # Stage independent data copies for this run.
        # The original data directory is never modified.
        for dataset in config["datasets"]:

            target = run_data / dataset
            target.mkdir(parents=True)

            for split in ["train", "dev", "test"]:

                filename = f"{split}.csv"

                shutil.copy2(
                    args.data_dir / dataset / filename,
                    target / filename
                )

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "verify_data.py"),
                "--data-dir", str(run_data),
                "--training-only"
            ],
            check=True
        )

    count = 0

    for dataset in datasets:

        for model in models:

            output = run_root / dataset / model

            options = {
                **config["common"],
                **config["models"][model],
                "dataset": dataset,
                "path": run_data.as_posix(),
                "model_path": (output / "model.pt").as_posix(),
                "log_file": (output / "train.log").as_posix()
            }

            command = [
                sys.executable,
                "-u",
                "main.py",
                "--model_name",
                model
            ]

            for key, value in options.items():
                command.extend([f"--{key}", str(value)])

            print("=" * 60)
            print(f"Dataset: {dataset}")
            print(f"Model: {model}")
            print(subprocess.list2cmdline(command))

            if args.execute:

                output.mkdir(parents=True, exist_ok=False)

                (output / "command.json").write_text(
                    json.dumps(command, indent=2),
                    encoding="utf-8"
                )

                subprocess.run(
                    command,
                    cwd=ROOT / "src",
                    check=True
                )

            else:
                print("DRY RUN: training not started")

            count += 1

    print("=" * 60)
    print(f"Total experiments: {count}")

    if args.execute:
        print("FORMAL EXPERIMENTS: COMPLETED")
        print(f"Results: {run_root}")
    else:
        print("FORMAL EXPERIMENT PLAN: PASS")


if __name__ == "__main__":
    main()

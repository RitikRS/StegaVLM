
"""
StegaVLM: SmolVLM LoRA Fine-Tuning

Base model:
    HuggingFaceTB/SmolVLM-500M-Instruct

Dataset:
    Kaggle stegoimagesdataset

Training:
    Supervised fine-tuning (SFT) with LoRA using MLX-VLM.

IMPORTANT:
    Test data is never used for training or validation.
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

MODEL_NAME = "HuggingFaceTB/SmolVLM-500M-Instruct"

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp",
    ".tif", ".tiff", ".webp"
}

BENIGN_NAMES = {
    "benign", "cover", "clean",
    "original", "non_stego", "non-stego"
}

STEGO_NAMES = {
    "stego", "steganography",
    "stego_images", "stego-image"
}

SEED = 42


def find_images(split_directory):
    """Find benign and stego images recursively."""

    samples = []

    for folder in split_directory.rglob("*"):

        if not folder.is_dir():
            continue

        name = folder.name.lower().replace(" ", "_")

        if name in BENIGN_NAMES:
            label = "benign"

        elif name in STEGO_NAMES:
            label = "stego"

        else:
            continue

        for image in folder.rglob("*"):

            if (
                image.is_file()
                and image.suffix.lower() in IMAGE_EXTENSIONS
            ):
                samples.append(
                    (image.resolve(), label)
                )

    return sorted(set(samples))


def balance_training_data(samples, limit_per_class=None):
    """
    Optionally create a balanced training sample.
    Validation and test distributions are preserved.
    """

    benign = [
        item for item in samples
        if item[1] == "benign"
    ]

    stego = [
        item for item in samples
        if item[1] == "stego"
    ]

    if not benign or not stego:
        raise ValueError(
            "Both benign and stego images are required."
        )

    rng = random.Random(SEED)
    rng.shuffle(benign)
    rng.shuffle(stego)

    if limit_per_class is not None:

        benign = benign[:limit_per_class]
        stego = stego[:limit_per_class]

    return benign + stego


def create_jsonl(samples, output_file):
    """Convert images into MLX-VLM SFT conversation records."""

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        for image_path, label in samples:

            if label == "benign":

                answer = (
                    "benign"
                )

            else:

                answer = (
                    "stego"
                )

            record = {
                "images": [
                    str(image_path)
                ],

                "messages": [

                    {
                        "role": "user",
                        "content": (
                            "Classify this image as either "
                            "benign or stego. "
                            "Answer with only one label: "
                            "benign or stego."
                        )
                    },

                    {
                        "role": "assistant",
                        "content": answer
                    }

                ]
            }

            file.write(
                json.dumps(record) + "\n"
            )

    print(
        f"Created {output_file.name}: "
        f"{len(samples)} records"
    )


def prepare_dataset(data_root, output_directory,
                    limit_per_class=None):

    """Prepare train, validation and test JSONL files."""

    data_root = data_root.expanduser().resolve()
    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    split_information = {}

    for split in ["train", "val", "test"]:

        split_directory = data_root / split

        if not split_directory.is_dir():

            raise FileNotFoundError(
                f"Missing dataset split: {split_directory}"
            )

        samples = find_images(split_directory)

        benign_count = sum(
            label == "benign"
            for _, label in samples
        )

        stego_count = sum(
            label == "stego"
            for _, label in samples
        )

        if not benign_count or not stego_count:

            raise ValueError(
                f"{split} must contain both classes. "
                f"Benign={benign_count}, "
                f"Stego={stego_count}"
            )

        print(f"\n{split.upper()} DATASET")
        print("Benign:", benign_count)
        print("Stego:", stego_count)
        print("Total:", len(samples))

        # Balance only the training sample when requested.
        if split == "train":

            samples = balance_training_data(
                samples,
                limit_per_class
            )

        # Preserve the original validation/test distribution.
        else:

            samples = sorted(samples)

        filename = (
            "validation.jsonl"
            if split == "val"
            else f"{split}.jsonl"
        )

        create_jsonl(
            samples,
            output_directory / filename
        )

        split_information[split] = {
            "total": len(samples),
            "benign": sum(
                label == "benign"
                for _, label in samples
            ),
            "stego": sum(
                label == "stego"
                for _, label in samples
            )
        }

    with (
        output_directory / "dataset_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            split_information,
            file,
            indent=4
        )

    print("\nDataset preparation complete.")
    print("Output directory:", output_directory)

    return split_information


def start_training(
    dataset_directory,
    output_directory,
    iterations,
    memory_limit
):

    """Start SmolVLM LoRA fine-tuning through MLX-VLM."""

    adapter_directory = (
        output_directory / "adapters"
    )

    adapter_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    adapter_file = (
        adapter_directory / "smolvlm_lora.safetensors"
    )

    command = [

        sys.executable,
        "-m",
        "mlx_vlm.train",

        "--model",
        MODEL_NAME,

        "--data",
        str(dataset_directory),

        "--algorithm",
        "sft",

        "--train-on-completions",

        "--train-type",
        "lora",

        "--quantization-bits",
        "4",

        "--batch-size",
        "1",

        "--gradient-accumulation-steps",
        "1",

        "--iters",
        str(iterations),

        "--learning-rate",
        "1e-5",

        "--steps-per-report",
        "1",

        "--adapter-file",
        str(adapter_file),

        "--max-memory-gb",
        str(memory_limit)

    ]

    print("\n===================================")
    print("STARTING SMOLVLM LORA FINE-TUNING")
    print("===================================")

    print("\nBase model:", MODEL_NAME)
    print("Training data:", dataset_directory)
    print("Adapter output:", adapter_file)
    print("Iterations:", iterations)
    print("Memory limit:", memory_limit, "GB")

    print("\nTraining command:")
    print(" ".join(command))

    print("\nTraining started...\n", flush=True)

    subprocess.run(
        command,
        check=True
    )

    print("\nFine-tuning completed.")
    print("Adapter saved at:", adapter_file)

    return adapter_file


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune SmolVLM-500M-Instruct "
            "for StegaVLM image classification."
        )
    )

    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Kaggle dataset root"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("smolvlm_finetuned")
    )

    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=10,
        help=(
            "Training pilot limit per class. "
            "Use 10 initially; use 0 for all training images."
        )
    )

    parser.add_argument(
        "--iters",
        type=int,
        default=10
    )

    parser.add_argument(
        "--memory-limit",
        type=float,
        default=4.0
    )

    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare data without starting training."
    )

    args = parser.parse_args()

    if args.limit_per_class < 0:
        parser.error("--limit-per-class cannot be negative")

    if args.iters < 1:
        parser.error("--iters must be positive")

    if args.memory_limit <= 0:
        parser.error("--memory-limit must be positive")

    output_directory = (
        args.output.expanduser().resolve()
    )

    dataset_directory = (
        output_directory / "vlm_sft_data"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    limit = (
        None
        if args.limit_per_class == 0
        else args.limit_per_class
    )

    # Phase 1: Prepare all three official splits.
    prepare_dataset(
        args.data,
        dataset_directory,
        limit
    )

    if args.prepare_only:

        print(
            "\nPreparation only requested. "
            "Training was not started."
        )

        return

    # Phase 2: Start LoRA fine-tuning.
    start_training(
        dataset_directory,
        output_directory,
        args.iters,
        args.memory_limit
    )


if __name__ == "__main__":
    main()

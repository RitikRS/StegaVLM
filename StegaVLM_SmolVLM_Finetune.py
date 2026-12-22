
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

MODEL_NAME = "HuggingFaceTB/SmolVLM-500M-Instruct"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

BENIGN_NAMES = {
    "benign", "cover", "covers", "clean", "original", "normal"
}

STEGO_NAMES = {
    "stego", "steg", "steganography", "embedded"
}


def find_images(split_directory):
    """Find labelled images inside a dataset split."""
    if not split_directory.exists():
        raise FileNotFoundError(f"Missing folder: {split_directory}")

    samples = []

    for image_path in split_directory.rglob("*"):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        folder_names = {part.lower() for part in image_path.parts}

        if folder_names & STEGO_NAMES:
            label = "stego"
        elif folder_names & BENIGN_NAMES:
            label = "benign"
        else:
            continue

        samples.append({
            "image": str(image_path.resolve()),
            "label": label
        })

    return samples


def balanced_subset(samples, limit_per_class, seed=42):
    """Select a balanced subset without changing the source data."""
    rng = random.Random(seed)

    benign = [s for s in samples if s["label"] == "benign"]
    stego = [s for s in samples if s["label"] == "stego"]

    rng.shuffle(benign)
    rng.shuffle(stego)

    if limit_per_class <= 0:
        raise ValueError("Subset size must be greater than zero.")

    selected = (
        benign[:limit_per_class] +
        stego[:limit_per_class]
    )

    rng.shuffle(selected)
    return selected


def create_jsonl(samples, output_file):
    """Write MLX-VLM supervised fine-tuning records."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        for sample in samples:
            record = {
                "images": [sample["image"]],
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Classify this image as benign or stego. "
                            "Answer with exactly one word: benign or stego."
                        )
                    },
                    {
                        "role": "assistant",
                        "content": sample["label"]
                    }
                ]
            }

            file.write(json.dumps(record) + "\n")


def count_labels(samples):
    return {
        "benign": sum(s["label"] == "benign" for s in samples),
        "stego": sum(s["label"] == "stego" for s in samples)
    }


def find_split(data_root, candidates, split_name):
    for candidate in candidates:
        path = data_root / candidate
        if path.is_dir():
            return path

    raise FileNotFoundError(
        f"Could not find {split_name} directory. "
        f"Checked: {candidates}"
    )


def prepare_dataset(
    data_root,
    output_directory,
    train_per_class,
    validation_per_class
):
    """Prepare small balanced training and validation datasets."""
    data_root = Path(data_root)
    output_directory = Path(output_directory)
    data_output = output_directory / "vlm_sft_data"

    data_output.mkdir(parents=True, exist_ok=True)

    train_path = find_split(data_root, ["train"], "training")
    validation_path = find_split(
        data_root, ["val", "validation"], "validation"
    )
    test_path = find_split(data_root, ["test"], "test")

    train_all = find_images(train_path)
    validation_all = find_images(validation_path)
    test_all = find_images(test_path)

    if not train_all or not validation_all or not test_all:
        raise ValueError(
            "At least one dataset split contains no labelled images. "
            "Check the benign/cover and stego folder names."
        )

    train_samples = balanced_subset(
        train_all, train_per_class, seed=42
    )

    validation_samples = balanced_subset(
        validation_all, validation_per_class, seed=43
    )

    # Keep the full test split separate. It is not used for training.
    create_jsonl(train_samples, data_output / "train.jsonl")
    create_jsonl(validation_samples, data_output / "valid.jsonl")

    # Save test data separately so it cannot enlarge training validation.
    test_output = output_directory / "test_data"
    create_jsonl(test_all, test_output / "test.jsonl")

    summary = {
        "model": MODEL_NAME,
        "purpose": "Small pilot fine-tuning run",
        "train": count_labels(train_samples),
        "validation": count_labels(validation_samples),
        "original_test": count_labels(test_all),
        "training_images": len(train_samples),
        "validation_images": len(validation_samples),
        "test_images": len(test_all),
        "note": (
            "Training and validation use balanced subsets. "
            "The original test split is preserved separately."
        )
    }

    summary_path = output_directory / "dataset_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== DATASET SUMMARY ==========")
    print(json.dumps(summary, indent=4))
    print("=====================================")

    return data_output


def start_training(
    dataset_directory,
    output_directory,
    iterations,
    memory_limit
):
    """Run a small LoRA fine-tuning experiment."""
    output_directory = Path(output_directory)

    adapter_directory = output_directory / "adapters"
    adapter_directory.mkdir(parents=True, exist_ok=True)

    adapter_file = adapter_directory / "smolvlm_lora.safetensors"

    command = [
        sys.executable,
        "-m", "mlx_vlm.train",
        "--model", MODEL_NAME,
        "--data", str(dataset_directory.resolve()),
        "--train-type", "lora",
        "--algorithm", "sft",
        "--train-on-completions",
        "--quantization-bits", "4",
        "--batch-size", "1",
        "--iters", str(iterations),
        "--learning-rate", "1e-5",
        "--steps-per-save", str(iterations),
        "--steps-per-eval", str(iterations),
        "--val-batches", "2",
        "--adapter-file", str(adapter_file.resolve()),
        "--max-memory-gb", str(memory_limit)
    ]

    print("\n========== STARTING TRAINING ==========")
    print("Model:", MODEL_NAME)
    print("Iterations:", iterations)
    print("Memory limit:", memory_limit, "GB")
    print("Validation batches: 2")
    print("Adapter:", adapter_file.resolve())
    print("\nStarting MLX-VLM...\n")

    result = subprocess.run(command, check=False)

    if result.returncode != 0:
        print("\nTraining exited with an error.")
        print("Exit code:", result.returncode)
        return False

    if adapter_file.exists() and adapter_file.stat().st_size > 0:
        print("\nSUCCESS: Adapter file exists.")
        print("Location:", adapter_file.resolve())
        print("Size:", round(adapter_file.stat().st_size / (1024 * 1024), 2), "MB")
        return True

    print("\nWARNING: Training exited, but the adapter was not found.")
    print("Expected location:", adapter_file.resolve())
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Pilot LoRA fine-tuning for SmolVLM."
    )

    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="smolvlm_finetuned")
    parser.add_argument("--train-per-class", type=int, default=10)
    parser.add_argument("--validation-per-class", type=int, default=10)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--memory-limit", type=float, default=4.0)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare data without starting training."
    )

    args = parser.parse_args()

    if args.train_per_class < 1:
        parser.error("--train-per-class must be at least 1.")

    if args.validation_per_class < 1:
        parser.error("--validation-per-class must be at least 1.")

    if args.iters < 1:
        parser.error("--iters must be at least 1.")

    if args.memory_limit <= 0:
        parser.error("--memory-limit must be positive.")

    output_directory = Path(args.output)

    dataset_directory = prepare_dataset(
        args.data,
        output_directory,
        args.train_per_class,
        args.validation_per_class
    )

    if args.prepare_only:
        print("\nDataset preparation completed. Training not started.")
        return

    start_training(
        dataset_directory,
        output_directory,
        args.iters,
        args.memory_limit
    )


if __name__ == "__main__":
    main()

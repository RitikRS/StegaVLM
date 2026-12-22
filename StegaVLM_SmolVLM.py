
import argparse
import json
import time
from pathlib import Path

from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template


MODEL_NAME = "HuggingFaceTB/SmolVLM-500M-Instruct"


def analyze_image(model, processor, image_path, prompt, max_tokens=150):
    """Analyze one image using SmolVLM."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    start_time = time.time()

    formatted_prompt = apply_chat_template(
        processor,
        model.config,
        prompt,
        num_images=1
    )

    response = generate(
        model,
        processor,
        formatted_prompt,
        image=str(image_path),
        max_tokens=max_tokens,
        temperature=0.0
    )

    elapsed_time = time.time() - start_time

    return {
        "image": str(image_path),
        "prompt": prompt,
        "response": response.text,
        "inference_time_seconds": round(elapsed_time, 3),
        "model": MODEL_NAME
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyze images using SmolVLM-500M-Instruct"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the image"
    )

    parser.add_argument(
        "--prompt",
        default="Describe this image and identify any visible text.",
        help="Question or instruction for the model"
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=150,
        help="Maximum number of generated tokens"
    )

    parser.add_argument(
        "--output",
        default="smolvlm_result.json",
        help="Output JSON filename"
    )

    args = parser.parse_args()

    print("\nLoading SmolVLM-500M-Instruct...")
    model, processor = load(MODEL_NAME)

    print("Model loaded successfully.")
    print("\nAnalyzing image...")

    result = analyze_image(
        model,
        processor,
        args.image,
        args.prompt,
        args.max_tokens
    )

    print("\n========== SMOLVLM RESULT ==========")
    print("Image:", result["image"])
    print("Model:", result["model"])
    print("Response:", result["response"])
    print("Inference time:", result["inference_time_seconds"], "seconds")
    print("====================================")

    output_path = Path(args.output)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print(f"\nResult saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()

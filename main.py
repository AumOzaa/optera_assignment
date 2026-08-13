from pathlib import Path

import ollama
from PIL import Image, ImageFile
import json

IMAGE_DIR = Path("images")
OUTPUT_DIR = Path("outputs")
NORMALIZED_DIR = Path("normalized")

ImageFile.LOAD_TRUNCATED_IMAGES = True

def log_usage(
    image_name: str,
    model: str,
    response
):
    record = {
        "image": image_name,
        "model": model,
        "input_tokens": response.prompt_eval_count,
        "output_tokens": response.eval_count,
        "total_tokens": (
            response.prompt_eval_count +
            response.eval_count
        )
    }

    with open("usage.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

def normalize_image(image_path: Path) -> Path:
    """
    Convert the input image to a clean PNG before sending it
    to Ollama.
    """

    NORMALIZED_DIR.mkdir(exist_ok=True)

    output_path = NORMALIZED_DIR / f"{image_path.stem}.png"

    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image.save(
                output_path,
                format="PNG"
            )

    except OSError as e:
        print(f"WARNING: Could not decode {image_path.name}: {e}")
        raise

    return output_path


def classify_image(image_path: Path) -> str:
    """
    Use the small 4B model to determine whether the image
    is a useful document or not.
    """

    response = ollama.chat(
        model="gemma4:e4b",
        messages=[
            {
                "role": "user",
                "content": """
Classify this image.

Return ONLY one of:

invoice
notUseful

invoice = a useful business document such as an invoice,
bill, handwritten mechanic log.

notUseful = photos of tyres, batteries, vehicle parts,
vehicles, or other images that are not useful documents.

Do not return anything other than one of the two labels.
""",
                "images": [str(image_path)],
            }
        ],
    )
    input_tokens = response.prompt_eval_count
    output_tokens = response.eval_count
    log_usage(
        image_path.name,
        "gemma4:e4b",
        response
    )

    print("Input tokens:", response.prompt_eval_count)
    print("Output tokens:", response.eval_count)
    print("Total tokens:", response.prompt_eval_count + response.eval_count)
    return response["message"]["content"].strip()


def extract_information(image_path: Path) -> str:
    """
    Use the larger 30B model to extract structured information
    from a useful document.
    """

    response = ollama.chat(
        model="gemma4:31b-cloud",
        messages=[
            {
                "role": "user",
                "content": """
Extract all useful information from this document.

Return ONLY valid JSON.

Rules:
- Do not invent information.
- If information is not visible, use null.
- Preserve numbers exactly when possible.
- Extract all relevant rows/items if the document contains a table.
- Include all information that would be useful for downstream processing.
- Do not include explanations outside the JSON.
""",
                "images": [str(image_path)],
            }
        ],
    )
    log_usage(
        image_path.name,
        "gemma4:31b-cloud",
        response
    )
    print("Input tokens:", response.prompt_eval_count)
    print("Output tokens:", response.eval_count)
    print("Total tokens:", response.prompt_eval_count + response.eval_count)

    return response["message"]["content"].strip()


def save_result(
    image_path: Path,
    classification: str,
    extraction: str | None = None
):
    """
    Save the classification and, if available, the 30B
    extraction result into a text file.
    """

    OUTPUT_DIR.mkdir(exist_ok=True)

    output_file = OUTPUT_DIR / f"{image_path.stem}.txt"

    with open(output_file, "w", encoding="utf-8") as f:

        f.write(f"Classification: {classification}\n")

        if extraction is not None:
            f.write("\nExtraction:\n")
            f.write(extraction)
            f.write("\n")


def process_image(
    image_path: Path,
    save_response: bool = False
):
    
    normalized_path = normalize_image(image_path)

    print(f"\nProcessing: {image_path.name}")

    # classification = classify_image(normalized_path) ## Commented out for v3 experiment, uncomment to check for V2 and V1
    classification = "clasificatoin_experiment"
    #
    # print(f"Classification: {classification}")
    #
    # extraction = None
    #
    # if classification.lower() == "invoice":

    print("Sending to 30B model for extraction...")

    extraction = extract_information(normalized_path)

    print("Extracted JSON:")
    print(extraction)

    # else:
    #
    #     print("Skipping extraction because image is not useful.")
    #
    if save_response:

        save_result(
            image_path=image_path,
            classification=classification,
            extraction=extraction
        )

        print(f"Saved result: outputs/{image_path.stem}.txt")

    return classification, extraction


def main():

    for image_path in IMAGE_DIR.iterdir():

        if not image_path.is_file():
            continue

        try:

            process_image(
                image_path,
                save_response=True
            )

        except Exception as e:

            print(
                f"ERROR processing {image_path.name}: {e}"
            )


if __name__ == "__main__":
    main()

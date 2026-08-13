import json
from collections import defaultdict


USAGE_FILE = "usage.jsonl"


def load_usage():
    records = []

    with open(USAGE_FILE, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    return records


def evaluate():
    records = load_usage()

    by_model = defaultdict(list)

    for record in records:
        by_model[record["model"]].append(record)

    print("\n EVALUATION \n")

    total_tokens = 0

    for model, model_records in by_model.items():

        input_tokens = sum(
            r["input_tokens"]
            for r in model_records
        )

        output_tokens = sum(
            r["output_tokens"]
            for r in model_records
        )

        total = sum(
            r["total_tokens"]
            for r in model_records
        )

        total_tokens += total

        print(f"Model: {model}")
        print(f"Calls: {len(model_records)}")
        print(f"Input tokens: {input_tokens}")
        print(f"Output tokens: {output_tokens}")
        print(f"Total tokens: {total}")

        print(
            f"Average tokens/call: "
            f"{total / len(model_records):.2f}"
        )

        print()

    print(f"TOTAL TOKENS: {total_tokens}")


if __name__ == "__main__":
    evaluate()

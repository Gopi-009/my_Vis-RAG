"""Stream and inspect a few examples from the selected VisRAG training set."""
from datasets import load_dataset

DATASET_ID = "openbmb/VisRAG-Ret-Train-In-domain-data"


def main() -> None:
    dataset = load_dataset(DATASET_ID, split="train", streaming=True)
    for number, row in enumerate(dataset.take(3), start=1):
        image = row["image"]
        print(f"Example {number}")
        print(f"  source: {row.get('source', 'unknown')}")
        print(f"  query: {row['query']}")
        if hasattr(image, "size"):
            print(f"  image size: {image.size[0]} x {image.size[1]}")
        else:
            print("  image: present")


if __name__ == "__main__":
    main()

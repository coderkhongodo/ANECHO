"""Rebuild an ordered Weibo experiment manifest from the archived post IDs."""
import argparse
import csv
import json
from pathlib import Path


def read_index(path):
    with path.open(encoding="utf-8", newline="") as file:
        return {row["post_id"]: row for row in csv.DictReader(file, delimiter="\t")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("weibo-17", "weibo-21"))
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    directory = Path(__file__).parent / "splits"
    splits = read_index(directory / f"{args.cohort}-splits.tsv")
    images = read_index(directory / f"{args.cohort}-images.tsv")
    with args.prepared.open(encoding="utf-8") as file:
        prepared = {}
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            key = str(record["id"])
            if key in prepared:
                parser.error(f"Duplicate prepared post ID {key}")
            prepared[key] = record

    records = []
    issues = []
    for key, split in sorted(splits.items(), key=lambda item: int(item[1]["cohort_order"])):
        record = prepared.get(key)
        if record is None:
            issues.append(f"Missing post {key}")
            continue
        partition = "test" if split["partition"] == "test" else "train"
        image = images[key]["image"] or None
        if record["label"] != int(split["class"]) or record["split"] != partition:
            issues.append(f"Label or original partition mismatch for {key}")
        if record.get("image") != image:
            issues.append(f"Archived image reference mismatch for {key} (expected {image!r})")
        elif image and not (args.prepared.parent / image).is_file():
            issues.append(f"Missing archived image file for {key} ({image})")
        if partition == "train":
            record["event"] = split["validation_group"]
        records.append(record)

    if issues:
        parser.error(f"{len(issues)} cohort mismatches. First examples:\n" + "\n".join(issues[:10]))

    out = args.out or args.prepared.with_name("manifest_echo.jsonl")
    if out.resolve() == args.prepared.resolve() or out.parent.resolve() != args.prepared.parent.resolve():
        parser.error("Write a separate file next to the prepared manifest to preserve relative image references.")
    with out.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{args.cohort}: wrote {len(records):,} verified posts to {out}.")


if __name__ == "__main__":
    main()

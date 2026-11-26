"""Rebuild the harmonized joint pool–test echo audit and check the archived assignments."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ANECHO"))
from anecho.groups import echo_groups


for directory, cohort in (("weibo", "weibo-17"), ("weibo21", "weibo-21")):
    data = Path("data") / directory
    with (data / "manifest_echo.jsonl").open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    hashes = {
        ref: sha256((data / ref).read_bytes()).digest()
        for ref in {row["image"] for row in records if row["image"] is not None}
    }
    groups = echo_groups([row["text"] for row in records], [row["image"] for row in records], hashes=hashes)
    pool = np.array([row["split"] == "train" for row in records])
    no_echo = (~pool) & ~np.isin(groups, groups[pool])
    with Path(f"data/splits/{cohort}-splits.tsv").open(encoding="utf-8", newline="") as file:
        archived = list(csv.DictReader(file, delimiter="\t"))
    assert [str(row["id"]) for row in records] == [row["post_id"] for row in archived]
    assert [f"audit-{group}" for group in groups] == [row["audit_component"] for row in archived]
    assert ["" if is_pool else str(int(novel)) for is_pool, novel in zip(pool, no_echo)] == [
        row["harmonized_no_echo"] for row in archived
    ]
    print(f"{cohort}: verified {no_echo.sum()} test posts without a detected training echo.")

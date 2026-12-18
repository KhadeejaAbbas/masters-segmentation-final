import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def image_hash(path):
    image = np.asarray(
        Image.open(path).convert("RGB")
    )

    return hashlib.sha256(
        str(image.shape).encode() + image.tobytes()
    ).hexdigest()


focus_root = Path("data_focus")

manifest = pd.read_csv(
    "configs/unimatch_unlabeled.csv"
)

reference_hashes = {}

for split in ["training", "validation", "testing"]:

    folder = focus_root / split / "imgs"

    for path in folder.glob("*.png"):

        digest = image_hash(path)

        reference_hashes.setdefault(
            digest, []
        ).append((split, path.name))


overlaps = []

for path in manifest["absolute_path"]:

    digest = image_hash(path)

    for split, filename in reference_hashes.get(digest, []):

        overlaps.append({
            "unlabeled_path": path,
            "focus_split": split,
            "focus_filename": filename
        })


results = pd.DataFrame(
    overlaps,
    columns=[
        "unlabeled_path",
        "focus_split",
        "focus_filename"
    ]
)

results.to_csv(
    "configs/unimatch_leakage_check.csv",
    index=False
)

print(f"Unlabeled images checked: {len(manifest)}")
print(f"Exact overlaps found: {len(overlaps)}")

if overlaps:
    print(results.to_string(index=False))
else:
    print("No exact image duplicates found.")
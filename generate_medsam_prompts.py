import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def get_bounding_box(mask, class_id, padding=10):
    height, width = mask.shape

    y, x = np.where(mask == class_id)

    # No predicted pixels for this structure
    if len(x) == 0:
        return None

    # Calculate bounding box with padding
    x_min = max(0, int(x.min()) - padding)
    y_min = max(0, int(y.min()) - padding)

    x_max = min(width, int(x.max()) + 1 + padding)
    y_max = min(height, int(y.max()) + 1 + padding)

    return [x_min, y_min, x_max, y_max]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",
        required=True
    )

    parser.add_argument(
        "--output",
        default="configs/medsam_prompts.json"
    )

    parser.add_argument(
        "--padding",
        type=int,
        default=10
    )

    args = parser.parse_args()

    prediction_dir = Path(args.predictions)
    prediction_files = sorted(prediction_dir.glob("*.png"))

    if not prediction_files:
        raise ValueError("No prediction files found")

    prompts = {}
    missing = []

    for path in prediction_files:

        mask = np.asarray(Image.open(path))

        if mask.ndim != 2 or not np.isin(mask, [0, 1, 2]).all():
            raise ValueError(f"Invalid prediction mask: {path}")

        cardiac_box = get_bounding_box(
            mask,
            class_id=1,
            padding=args.padding
        )

        thorax_box = get_bounding_box(
            mask,
            class_id=2,
            padding=args.padding
        )

        prompts[path.name] = {
            "cardiac": cardiac_box,
            "thorax": thorax_box
        }

        if cardiac_box is None or thorax_box is None:
            missing.append(path.name)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as file:
        json.dump(prompts, file, indent=4)

    print(f"Generated prompts for {len(prompts)} images")
    print(f"Saved to: {output_path}")
    print(f"Images with missing boxes: {len(missing)}")
    print(missing)


if __name__ == "__main__":
    main()
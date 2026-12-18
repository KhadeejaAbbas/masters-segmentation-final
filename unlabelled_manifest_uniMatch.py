from pathlib import Path

import pandas as pd


DATA_ROOT = Path(
    "/home/khadeeja/projects/aip-jjaremko/shared/FetalEchoData"
)

CSV_PATH = DATA_ROOT / "frame_manifest.csv"

OUTPUT = Path("configs/unimatch_unlabeled.csv")

FRAME_INTERVAL = 10
MAX_FRAMES_PER_DICOM = 50
SEED = 42


df = pd.read_csv(CSV_PATH, low_memory=False)

print(f"Total metadata rows: {len(df)}")

# Only use training records
df = df[df["split"] == "train"].copy()

print(f"Training frames: {len(df)}")

# Only use four-chamber views
df = df[
    pd.to_numeric(df["4_chamber"], errors="coerce") == 1
].copy()

print(f"Training four-chamber frames: {len(df)}")

# Sort frames in acquisition order
df["frame"] = pd.to_numeric(df["frame"], errors="raise")

df = df.sort_values(["dicomID", "frame"])

selected = []

for dicom_id, group in df.groupby("dicomID"):

    # Reduce redundancy between consecutive frames
    group = group.iloc[::FRAME_INTERVAL]

    if len(group) > MAX_FRAMES_PER_DICOM:
        group = group.sample(
            n=MAX_FRAMES_PER_DICOM,
            random_state=SEED
        )

    selected.append(group)

if not selected:
    raise RuntimeError("No eligible frames found")

df = pd.concat(selected, ignore_index=True)


def resolve_path(frame_path):

    path = Path(frame_path)

    if path.is_absolute():
        return path

    # Metadata paths may start with data/heart_sector/
    if path.parts[0] == "data":
        path = Path(*path.parts[1:])

    return DATA_ROOT / path


df["absolute_path"] = df["frame_path"].apply(resolve_path)

# Check that every selected image exists
exists = df["absolute_path"].apply(lambda p: p.is_file())

missing = df[~exists]

print(f"Missing image files: {len(missing)}")

if not missing.empty:
    print(missing["absolute_path"].head(10).to_string(index=False))
    raise RuntimeError("Resolve missing image paths before continuing")

df = df.drop_duplicates(subset=["absolute_path"])

df = df.sort_values(["dicomID", "frame"])

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT, index=False)

print("\nFinal unlabeled dataset")
print("-----------------------")
print(f"Frames: {len(df)}")
print(f"Unique DICOMs: {df['dicomID'].nunique()}")
print(f"Unique records: {df['record_id'].nunique()}")
print(f"High-quality frames: {(df['quality'] == 1).sum()}")
print(f"Saved to: {OUTPUT}")

print("\nFrames per DICOM:")
print(df.groupby("dicomID").size().describe())
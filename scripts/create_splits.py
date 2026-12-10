
import pandas as pd
from pathlib import Path

SELECTED = Path("data/splits/selected_videos.csv")
FRAME_REPORT = Path("data/splits/frame_extraction_report.csv")
AUDIO_REPORT = Path("data/splits/audio_extraction_report.csv")

OUTPUT_DIR = Path("data/splits")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

# Check input files
for file in [SELECTED, FRAME_REPORT, AUDIO_REPORT]:
    if not file.exists():
        raise FileNotFoundError(f"Missing file: {file}")

df = pd.read_csv(SELECTED)
frames = pd.read_csv(FRAME_REPORT)
audio = pd.read_csv(AUDIO_REPORT)

# Merge extraction information using video_id
df = df.merge(
    frames[["video_id", "frames_saved", "status"]]
    .rename(columns={"status": "frame_status"}),
    on="video_id",
    how="left"
)

df = df.merge(
    audio[["video_id", "audio_path", "status"]]
    .rename(columns={"status": "audio_status"}),
    on="video_id",
    how="left"
)

# Verify frame extraction
if df["frame_status"].isna().any():
    raise ValueError("Some videos have no frame report.")

if (df["frames_saved"] <= 0).any():
    raise ValueError("Some videos have zero extracted frames.")

# Record audio availability
df["has_audio"] = df["audio_status"] == "success"

df["audio_path"] = df["audio_path"].fillna("")

# Create reproducible splits within each class
train_parts = []
val_parts = []
test_parts = []

for class_name, group in df.groupby("label"):

    group = group.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    n = len(group)

    if n < 7:
        raise ValueError(
            f"Class {class_name} needs at least 7 videos."
        )

    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    # Ensure all splits contain at least one video
    n_train = max(1, n_train)
    n_val = max(1, n_val)
    n_test = n - n_train - n_val

    if n_test < 1:
        raise ValueError(
            f"Not enough videos in {class_name}."
        )

    train_parts.append(group.iloc[:n_train])
    val_parts.append(group.iloc[n_train:n_train + n_val])
    test_parts.append(group.iloc[n_train + n_val:])

train_df = pd.concat(train_parts, ignore_index=True)
val_df = pd.concat(val_parts, ignore_index=True)
test_df = pd.concat(test_parts, ignore_index=True)

# Save split files
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# Verify no video appears in multiple splits
train_ids = set(train_df["video_id"])
val_ids = set(val_df["video_id"])
test_ids = set(test_df["video_id"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

print("\nDataset splitting completed!")

for name, part in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    print(f"\n{name} videos: {len(part)}")
    print("Class distribution:")
    print(part["label"].value_counts().sort_index())
    print("Videos with audio:", int(part["has_audio"].sum()))

print("\nTotal videos:", len(df))
print("Total videos with audio:", int(df["has_audio"].sum()))
print("No audio:", int((~df["has_audio"]).sum()))
print("\nAll video IDs are unique across splits.")

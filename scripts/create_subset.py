
import pandas as pd
from pathlib import Path

METADATA = Path("data/splits/video_metadata.csv")
OUTPUT = Path("data/splits/selected_videos.csv")

SELECTED_CLASSES = [
    "CricketShot",
    "Basketball",
    "Biking",
    "WalkingWithDog",
    "PlayingCello",
    "PlayingGuitar",
    "Drumming",
    "YoYo"
]

VIDEOS_PER_CLASS = 30
RANDOM_SEED = 42

if not METADATA.exists():
    raise FileNotFoundError("Run inspect_dataset.py first.")

df = pd.read_csv(METADATA)

selected = []

for class_name in SELECTED_CLASSES:

    class_df = df[df["label"] == class_name]

    if len(class_df) < VIDEOS_PER_CLASS:
        raise ValueError(
            f"{class_name} has only {len(class_df)} videos."
        )

    sample = class_df.sample(
        n=VIDEOS_PER_CLASS,
        random_state=RANDOM_SEED
    )

    selected.append(sample)

final_df = pd.concat(selected, ignore_index=True)

# Create a unique ID for each video.
final_df["video_id"] = (
    final_df["label"] + "__" +
    final_df["video_name"].str.replace(
        r"\.[^.]+$", "", regex=True
    )
)

final_df.to_csv(OUTPUT, index=False)

print("\nSubset creation completed!")
print("Selected classes:", len(SELECTED_CLASSES))
print("Videos per class:", VIDEOS_PER_CLASS)
print("Total selected videos:", len(final_df))
print("\nClass distribution:")
print(final_df["label"].value_counts())
print("\nSaved to:", OUTPUT)

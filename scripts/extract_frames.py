
import cv2
import pandas as pd
from pathlib import Path
from tqdm import tqdm

METADATA = Path("data/splits/selected_videos.csv")
OUTPUT_DIR = Path("data/processed/frames")
REPORT = Path("data/splits/frame_extraction_report.csv")

TARGET_FPS = 1
IMAGE_SIZE = (224, 224)
MAX_FRAMES = 300

if not METADATA.exists():
    raise FileNotFoundError(
        "Run scripts/create_subset.py first."
    )

df = pd.read_csv(METADATA)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

reports = []

for _, row in tqdm(df.iterrows(), total=len(df)):

    video_path = Path(row["video_path"])
    label = row["label"]
    video_id = row["video_id"]

    save_dir = OUTPUT_DIR / label / video_id
    save_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        reports.append({
            "video_id": video_id,
            "label": label,
            "frames_saved": 0,
            "status": "cannot_open"
        })
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        reports.append({
            "video_id": video_id,
            "label": label,
            "frames_saved": 0,
            "status": "invalid_fps"
        })
        continue

    frame_interval = max(1, round(fps / TARGET_FPS))

    frame_index = 0
    saved_count = 0

    while saved_count < MAX_FRAMES:

        success, frame = cap.read()

        if not success:
            break

        if frame_index % frame_interval == 0:

            frame = cv2.resize(frame, IMAGE_SIZE)

            output_path = (
                save_dir / f"frame_{saved_count:06d}.jpg"
            )

            success_write = cv2.imwrite(
                str(output_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 90]
            )

            if success_write:
                saved_count += 1

        frame_index += 1

    cap.release()

    reports.append({
        "video_id": video_id,
        "label": label,
        "frames_saved": saved_count,
        "status": "success" if saved_count > 0 else "no_frames"
    })

pd.DataFrame(reports).to_csv(REPORT, index=False)

print("\nFrame extraction completed!")
print("Videos processed:", len(reports))
print(
    "Total frames saved:",
    sum(item["frames_saved"] for item in reports)
)
print("Report saved to:", REPORT)

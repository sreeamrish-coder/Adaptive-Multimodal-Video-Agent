
import cv2
import csv
from pathlib import Path

VIDEO_DIR = Path("data/raw/videos")
OUTPUT_FILE = Path("data/splits/video_metadata.csv")

EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv"}

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

videos = list(VIDEO_DIR.rglob("*"))
metadata = []

print("\nScanning video dataset...\n")

for video_path in videos:

    if not video_path.is_file():
        continue

    if video_path.suffix.lower() not in EXTENSIONS:
        continue

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Cannot open: {video_path}")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = frame_count / fps if fps > 0 else 0

    label = video_path.parent.name

    metadata.append({
        "video_path": str(video_path).replace("\\", "/"),
        "video_name": video_path.name,
        "label": label,
        "fps": round(fps, 2),
        "total_frames": frame_count,
        "width": width,
        "height": height,
        "duration_seconds": round(duration, 2),
        "size_mb": round(video_path.stat().st_size / (1024**2), 2)
    })

    print(
        f"{video_path.name} | "
        f"{label} | "
        f"{duration:.2f}s | "
        f"{width}x{height}"
    )

    cap.release()

if metadata:

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=metadata[0].keys()
        )

        writer.writeheader()
        writer.writerows(metadata)

    print("\nDataset inspection completed!")
    print("Total videos:", len(metadata))
    print("Metadata saved:", OUTPUT_FILE)

else:
    print("No readable videos found.")
    print("Check data/raw/videos/")

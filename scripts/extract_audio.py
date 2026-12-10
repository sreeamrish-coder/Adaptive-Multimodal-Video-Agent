
import pandas as pd
import subprocess
from pathlib import Path

METADATA = Path("data/splits/selected_videos.csv")
OUTPUT_DIR = Path("data/processed/audio")
REPORT = Path("data/splits/audio_extraction_report.csv")

SAMPLE_RATE = 16000

if not METADATA.exists():
    raise FileNotFoundError(
        "Run scripts/create_subset.py first."
    )

df = pd.read_csv(METADATA)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

reports = []

for _, row in df.iterrows():

    video_path = Path(row["video_path"])
    label = row["label"]
    video_id = row["video_id"]

    save_dir = OUTPUT_DIR / label
    save_dir.mkdir(parents=True, exist_ok=True)

    output_path = save_dir / f"{video_id}.wav"

    command = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le",
        str(output_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode == 0 and output_path.exists():

        reports.append({
            "video_id": video_id,
            "label": label,
            "audio_path": str(output_path).replace("\\", "/"),
            "status": "success"
        })

        print(f"Audio extracted: {video_id}")

    else:

        if output_path.exists():
            output_path.unlink()

        error_text = result.stderr.lower()

        if (
            "does not contain any stream" in error_text
            or "matches no streams" in error_text
            or "stream map" in error_text
        ):
            status = "no_audio"
        else:
            status = "failed"

        reports.append({
            "video_id": video_id,
            "label": label,
            "audio_path": "",
            "status": status
        })

        print(f"Audio {status}: {video_id}")

pd.DataFrame(reports).to_csv(REPORT, index=False)

report_df = pd.DataFrame(reports)

print("\nAudio extraction completed!")
print("Total videos:", len(report_df))
print(
    "Successful:",
    (report_df["status"] == "success").sum()
)
print(
    "No audio:",
    (report_df["status"] == "no_audio").sum()
)
print(
    "Failed:",
    (report_df["status"] == "failed").sum()
)
print("Report saved to:", REPORT)

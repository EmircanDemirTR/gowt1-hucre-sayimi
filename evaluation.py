"""Etiketleri açmadan yayımlanmış test kilidini ve sayımları doğrular."""

import csv
import hashlib
import io
import json
from pathlib import Path

import cv2

from cell_counting import read_grayscale
from frame_selection import DATA_DIR, select_frames
from pipelines import Pipeline, run_pipeline
from validation import FINAL_PIPELINE, LOCKED_PREDICTIONS, LOCK_INPUTS, PREDICTION_FIELDS

LOCK_COMMIT = "2b75459271584a2128df328051dec2b449d61082"
LOCK_SHA256 = {
    "final_pipeline.json": "25969f2226ae64f11a8261062a692e7d6d9a125ee14551aca0dcd919987021a2",
    "test_predictions_locked.csv": "efe5e49a6d8e8246e8380dbeb281c18b11d88164ca0a8ad6ba183724d7e5cbdc",
}


def checked_contents(path: Path, expected: str) -> bytes:
    contents = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"{path.name}, {LOCK_COMMIT[:7]} kilidiyle eşleşmiyor.")
    return contents


def verify_test_lock(data_dir: Path = DATA_DIR) -> tuple[dict, list[dict]]:
    lock = json.loads(checked_contents(FINAL_PIPELINE, LOCK_SHA256[FINAL_PIPELINE.name]))
    predictions = checked_contents(LOCKED_PREDICTIONS, LOCK_SHA256[LOCKED_PREDICTIONS.name])
    for path in LOCK_INPUTS:
        checked_contents(path, lock["source_sha256"][path.name])

    reader = csv.DictReader(io.StringIO(predictions.decode("utf-8")))
    if tuple(reader.fieldnames or []) != PREDICTION_FIELDS:
        raise ValueError("Kilitli tahmin sütunları eşleşmiyor.")
    rows = list(reader)
    frames = [frame for frame in select_frames(data_dir) if frame.group == "test"]
    expected_frames = [(f.sequence, str(f.frame), f.filename, str(f.test_block)) for f in frames]
    actual_frames = [tuple(row[key] for key in PREDICTION_FIELDS[:4]) for row in rows]
    if actual_frames != expected_frames:
        raise ValueError("Kilitli tahminlerin kareleri seçilmiş test kareleriyle eşleşmiyor.")

    cv2.setNumThreads(lock["opencv_threads"])
    baseline = Pipeline(**lock["baseline_parameters"])
    final = Pipeline(**lock["parameters"])
    for frame, row in zip(frames, rows):
        image = read_grayscale(data_dir / frame.sequence / frame.filename)
        actual = (run_pipeline(image, baseline).count, run_pipeline(image, final).count)
        if actual != (int(row["baseline_count"]), int(row["final_count"])):
            raise ValueError(f"{frame.filename} için yeniden üretilen sayımlar kilitli kayıtla eşleşmiyor.")
    return lock, rows


if __name__ == "__main__":
    _, rows = verify_test_lock()
    print(f"{len(rows)} test karesindeki baseline ve nihai sayımlar {LOCK_COMMIT[:7]} kilidiyle eşleşiyor.")

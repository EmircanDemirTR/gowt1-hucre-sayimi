"""Adayları doğrulama karelerinde karşılaştırır ve etiketsiz test tahminlerini kilitler."""

import csv
import hashlib
import io
import json
import os
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import cv2

from cell_counting import positive_ids, read_development_reference, read_grayscale
from development_experiments import Sample, error_metrics, measure_pipeline
from frame_selection import DATA_DIR, SEED, select_frames, write_selection
from pipelines import Pipeline, run_pipeline, timed_pipeline

CANDIDATES = Path("candidate_pipelines.json")
SELECTION = Path("selected_frames.csv")
VALIDATION_RESULTS = Path("validation_results.csv")
FINAL_PIPELINE = Path("final_pipeline.json")
LOCKED_PREDICTIONS = Path("test_predictions_locked.csv")
OPENCV_THREADS = 2
PREDICTION_FIELDS = (
    "sequence", "frame", "filename", "test_block", "baseline_count", "final_count",
    "baseline_processing_ms", "final_processing_ms",
)
LOCK_INPUTS = (
    CANDIDATES, SELECTION, VALIDATION_RESULTS, Path("requirements.txt"), Path("validation.py"),
    Path("pipelines.py"), Path("cell_counting.py"), Path("frame_selection.py"),
    Path("development_experiments.py"),
)


def publish_once(path: Path, contents: bytes) -> None:
    # Önce tamamını yaz, sonra hedef adıyla yayımla. Var olan dosyaya dokunma.
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(contents)
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        if temporary is not None:
            temporary.unlink()


def csv_bytes(rows: list[dict]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_candidates() -> dict[str, Pipeline]:
    entries = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    configs = {row["experiment_id"]: Pipeline(**{k: v for k, v in row.items() if k != "experiment_id"})
               for row in entries}
    if len(configs) < 3 or len(configs) != len(entries):
        raise ValueError("Doğrulama için en az üç farklı deney kimliği gerekli.")
    return configs


def validation_order(row: dict) -> tuple:
    return (float(row["validation_mae"]), float(row["validation_rmse"]),
            float(row["mean_processing_ms"]), int(row["pipeline_steps"]), row["experiment_id"])


def choose_winner(rows: list[dict], configs: dict[str, Pipeline]) -> str:
    if len(rows) != len(configs) or {row["experiment_id"] for row in rows} != set(configs):
        raise ValueError("Doğrulama tablosundaki adaylar aday dosyasıyla eşleşmiyor.")
    winner = min(rows, key=validation_order)["experiment_id"]
    if [row["experiment_id"] for row in rows if row["selected"] == "yes"] != [winner]:
        raise ValueError("Doğrulama tablosundaki seçim, metrik sırasıyla eşleşmiyor.")
    return winner


def validate_candidates(data_dir: Path = DATA_DIR) -> tuple[list[dict], list[dict]]:
    cv2.setNumThreads(OPENCV_THREADS)
    configs = load_candidates()
    frames = select_frames(data_dir)
    write_selection(frames, SELECTION)
    samples = []
    for frame in frames:
        if frame.group == "validation":
            image = read_grayscale(data_dir / frame.sequence / frame.filename)
            markers = read_development_reference(data_dir, frame, image.shape)
            samples.append(Sample(frame, image, markers, len(positive_ids(markers))))

    summaries, details = [], []
    for key, config in configs.items():
        run_pipeline(samples[0].image, config)  # Her aday için ölçümden önce bir ısınma.
        rows, times = measure_pipeline(samples, config)
        metrics = error_metrics([row["error"] for row in rows])
        steps = (2 + (config.intensity != "original") + (config.filter_name != "none")
                 + len(config.morphology) + (config.min_area > 0) + (config.watershed_spacing > 0))
        summaries.append(dict(
            experiment_id=key, validation_mae=f"{metrics['mae']:.4f}",
            validation_rmse=f"{metrics['rmse']:.4f}", mean_processing_ms=f"{mean(times):.3f}",
            pipeline_steps=str(steps), reference_markers=str(sum(row["reference_count"] for row in rows)),
            detected_markers=str(sum(row["detected_markers"] for row in rows)),
            split_markers=str(sum(row["split_markers"] for row in rows)),
        ))
        details.extend(dict(experiment_id=key, **row) for row in rows)

    winner = min(summaries, key=validation_order)["experiment_id"]
    for row in summaries:
        row["selected"] = "yes" if row["experiment_id"] == winner else "no"
    if not VALIDATION_RESULTS.exists():
        publish_once(VALIDATION_RESULTS, csv_bytes(summaries))
    recorded = read_rows(VALIDATION_RESULTS)
    choose_winner(recorded, configs)

    # İlk ölçümün sürelerini koru. Tekrar çalıştırmada sayım metrikleri aynı olmalı.
    stable_fields = set(summaries[0]) - {"mean_processing_ms", "selected"}
    observed = {row["experiment_id"]: row for row in summaries}
    for row in recorded:
        if any(row[field] != observed[row["experiment_id"]][field] for field in stable_fields):
            raise ValueError("Yeni doğrulama ölçümleri kayıtlı sayım sonuçlarıyla eşleşmiyor.")
    return recorded, details


def lock_test_predictions(data_dir: Path = DATA_DIR) -> tuple[dict, list[dict]]:
    cv2.setNumThreads(OPENCV_THREADS)
    configs = load_candidates()
    winner = choose_winner(read_rows(VALIDATION_RESULTS), configs)
    frames = select_frames(data_dir)
    write_selection(frames, SELECTION)
    test = [frame for frame in frames if frame.group == "test"]
    baseline = Pipeline()
    lock = {
        "seed": SEED,
        "experiment_id": winner,
        "parameters": asdict(configs[winner]),
        "baseline_experiment_id": "E03",
        "baseline_parameters": asdict(baseline),
        "opencv_threads": OPENCV_THREADS,
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for path in LOCK_INPUTS
        },
    }
    if LOCKED_PREDICTIONS.exists() and not FINAL_PIPELINE.exists():
        raise ValueError("Test tahminleri var, fakat kilitli pipeline dosyası eksik.")
    payload = (json.dumps(lock, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if not FINAL_PIPELINE.exists():
        publish_once(FINAL_PIPELINE, payload)
    frozen = json.loads(FINAL_PIPELINE.read_text(encoding="utf-8"))
    if frozen != json.loads(payload):
        raise ValueError("Pipeline kilidi, mevcut kaynak veya seçim dosyalarıyla eşleşmiyor.")

    if not LOCKED_PREDICTIONS.exists():
        final = Pipeline(**frozen["parameters"])
        baseline = Pipeline(**frozen["baseline_parameters"])
        rows = []
        for frame in test:
            # Bu aşamanın tek veri girdisi Sekans 02'nin ham TIFF görüntüsü.
            image = read_grayscale(data_dir / frame.sequence / frame.filename)
            if not rows:
                run_pipeline(image, baseline)
                run_pipeline(image, final)
            base_result, base_ms = timed_pipeline(image, baseline)
            final_result, final_ms = timed_pipeline(image, final)
            rows.append(dict(sequence=frame.sequence, frame=frame.frame, filename=frame.filename,
                             test_block=frame.test_block, baseline_count=base_result.count,
                             final_count=final_result.count, baseline_processing_ms=f"{base_ms:.3f}",
                             final_processing_ms=f"{final_ms:.3f}"))
        publish_once(LOCKED_PREDICTIONS, csv_bytes(rows))

    recorded = read_rows(LOCKED_PREDICTIONS)
    expected = [(f.sequence, str(f.frame), f.filename, str(f.test_block)) for f in test]
    if len(recorded) != len(expected) or any(tuple(row) != PREDICTION_FIELDS for row in recorded):
        raise ValueError("Kilitli tahmin dosyasındaki satır sayısı veya sütunlar hatalı.")
    actual = [tuple(row[key] for key in PREDICTION_FIELDS[:4]) for row in recorded]
    if actual != expected:
        raise ValueError("Kilitli tahmin dosyası seçilmiş test kareleriyle eşleşmiyor.")
    return frozen, recorded

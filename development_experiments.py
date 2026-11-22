"""Kontrollü deneyleri yalnızca geliştirme karelerinde çalıştırır."""

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from cell_counting import marker_overlap, positive_ids, read_development_reference, read_grayscale
from frame_selection import DATA_DIR, SelectedFrame, select_frames, write_selection
from pipelines import Pipeline, preprocess, timed_pipeline

MIN_DETECTION_RATE = 0.80
MAE_TOLERANCE = 0.5


@dataclass(frozen=True)
class Sample:
    frame: SelectedFrame
    image: np.ndarray
    markers: np.ndarray
    reference_count: int


@dataclass
class DevelopmentRun:
    pipelines: dict[str, Pipeline]
    summary: dict[str, dict]
    frames: list[dict]
    thresholds: list[dict]
    candidates: list[str]
    timings: list[dict]


def load_development(data_dir: Path = DATA_DIR) -> list[Sample]:
    frames = select_frames(data_dir)
    write_selection(frames, Path("selected_frames.csv"))
    samples = []
    for frame in frames:
        if frame.group == "development":
            image = read_grayscale(data_dir / frame.sequence / frame.filename)
            markers = read_development_reference(data_dir, frame, image.shape)
            samples.append(Sample(frame, image, markers, len(positive_ids(markers))))
    return samples


def error_metrics(errors) -> dict:
    errors = np.asarray(errors, dtype=np.float64)
    return {
        "mae": round(float(np.abs(errors).mean()), 4),
        "rmse": round(float(np.sqrt(np.square(errors).mean())), 4),
        "bias": round(float(errors.mean()), 4),
    }


def measure_pipeline(samples: list[Sample], pipeline: Pipeline) -> tuple[list[dict], list[float]]:
    rows, timings = [], []
    for sample in samples:
        result, elapsed_ms = timed_pipeline(sample.image, pipeline)
        timings.append(elapsed_ms)
        overlap = marker_overlap(sample.markers, result.labels)
        missed = len(overlap.missed_ids)
        error = result.count - sample.reference_count
        rows.append(dict(frame=sample.frame.frame, filename=sample.frame.filename,
                         reference_count=sample.reference_count, predicted_count=result.count,
                         error=error, absolute_error=abs(error),
                         detected_markers=sample.reference_count - missed,
                         missed_markers=missed, split_markers=len(overlap.split_ids),
                         unmatched_components=overlap.unmatched_components,
                         merged_components=overlap.merged_components))
    return rows, timings


def fixed_threshold_sweep(samples: list[Sample], control: Pipeline) -> list[dict]:
    images = [preprocess(sample.image, control) for sample in samples]
    occupied = np.any([np.bincount(image.ravel(), minlength=256) for image in images], axis=0)
    thresholds = np.union1d([0], np.flatnonzero(occupied))
    rows = []
    for threshold in thresholds:
        errors = []
        for image, sample in zip(images, samples):
            mask = cv2.threshold(image, int(threshold), 255, cv2.THRESH_BINARY)[1]
            _, labels = cv2.connectedComponents(mask, connectivity=8)
            areas = np.bincount(labels.ravel())[1:]
            errors.append(int(np.count_nonzero(areas >= control.min_area)) - sample.reference_count)
        rows.append(dict(threshold=int(threshold), **error_metrics(errors)))
    best_mae = min(row["mae"] for row in rows)
    for row in rows:
        row.update(detected_markers=None, split_markers=None)
        if row["mae"] <= best_mae + MAE_TOLERANCE:
            config = replace(control, segmentation="fixed", fixed_threshold=row["threshold"])
            details, _ = measure_pipeline(samples, config)
            for field in ("detected_markers", "split_markers"):
                row[field] = sum(detail[field] for detail in details)
    return rows


def rank_candidate_groups(
    pipelines: dict[str, Pipeline], summaries: dict[str, dict], *,
    min_detection_rate: float, mae_tolerance: float,
) -> list[str]:
    """Duyarlılık analizi için her grubun uygun temsilcisini döndürür."""
    eligible = [key for key, row in summaries.items()
                if row["stage"] != "negative_control" and row["detection_rate"] >= min_detection_rate]
    if not eligible:
        return []
    best_mae = min(summaries[key]["development_mae"] for key in eligible)

    def rank(key):
        row = summaries[key]
        return (-row["detected_markers"], row["split_markers"],
                row["development_mae"], row["development_rmse"], key)

    cutoff = round(best_mae + mae_tolerance, 4)
    near_best = [key for key in eligible if summaries[key]["development_mae"] <= cutoff]
    # Bir yöntemin benzer morfoloji varyantları bütün aday yerlerini doldurmasın.
    representatives = {}
    for key in sorted(near_best, key=rank):
        config = pipelines[key]
        representatives.setdefault((config.intensity, config.segmentation), key)
    return list(representatives.values())


def shortlist_candidates(
    pipelines: dict[str, Pipeline], summaries: dict[str, dict], *,
    min_detection_rate: float = MIN_DETECTION_RATE, mae_tolerance: float = MAE_TOLERANCE,
) -> list[str]:
    candidates = rank_candidate_groups(pipelines, summaries,
                                       min_detection_rate=min_detection_rate, mae_tolerance=mae_tolerance)
    if len(candidates) < 3:
        raise ValueError(f"Doğrulama için en az 3 aday gerekli. {len(candidates)} aday bulundu.")
    return candidates[:3]


def run_development(samples: list[Sample]) -> DevelopmentRun:
    if not samples or any((s.frame.group, s.frame.sequence) != ("development", "01") for s in samples):
        raise ValueError("Yöntem seçimi için Sekans 01 geliştirme kareleri gerekli.")
    pipelines, summaries, frame_rows, timings = {}, {}, [], []
    overlap_fields = ("detected_markers", "missed_markers", "split_markers",
                      "unmatched_components", "merged_components")
    reference_markers = sum(sample.reference_count for sample in samples)

    def add(stage, control_id, config):
        experiment_id = f"E{len(pipelines) + 1:02d}"
        rows, durations = measure_pipeline(samples, config)
        metrics = error_metrics([row["error"] for row in rows])
        overlap = {key: sum(row[key] for row in rows) for key in overlap_fields}
        summaries[experiment_id] = dict(
            experiment_id=experiment_id, stage=stage, control_id=control_id,
            intensity=config.intensity, filter=config.filter_name, segmentation=config.segmentation,
            morphology=" > ".join(config.morphology) or "none", connectivity=8,
            min_area_px=config.min_area, parameters=json.dumps(asdict(config), separators=(",", ":")),
            **{f"development_{key}": value for key, value in metrics.items()},
            reference_markers=reference_markers,
            detection_rate=round(overlap["detected_markers"] / reference_markers, 6) if reference_markers else 0.0,
            **overlap,
        )
        pipelines[experiment_id] = config
        frame_rows.extend(dict(experiment_id=experiment_id, **row) for row in rows)
        timings.append(dict(experiment_id=experiment_id, mean_processing_ms=round(float(np.mean(durations)), 3)))
        return experiment_id

    def rank(experiment_id):
        row = summaries[experiment_id]
        return (row["development_mae"], row["development_rmse"],
                row["missed_markers"], row["split_markers"], experiment_id)

    baseline = Pipeline()
    for area in (0, 20, baseline.min_area, 100):
        add("area", "E01" if area else "", replace(baseline, min_area=area))

    preprocessing = {("original", "none", 0): "E03"}
    filters = (("none", 0), ("gaussian", 3), ("gaussian", 5), ("median", 3), ("sharpen", 3))
    for intensity in ("original", "stretch", "equalize", "clahe"):
        for name, size in filters:
            if (intensity, name, size) in preprocessing:
                continue
            control = "E03" if intensity == "original" else preprocessing["original", name, size]
            stage = "filter" if intensity == "original" else "intensity"
            config = replace(baseline, intensity=intensity, filter_name=name, filter_size=size)
            preprocessing[intensity, name, size] = add(stage, control, config)

    gaussian_control = preprocessing["original", "gaussian", 5]
    thresholds = fixed_threshold_sweep(samples, pipelines[gaussian_control])
    minimum_mae = min(row["mae"] for row in thresholds)
    best_threshold = min(
        (row for row in thresholds if row["mae"] == minimum_mae),
        key=lambda row: (-row["detected_markers"], row["split_markers"], row["rmse"], row["threshold"]),
    )
    fixed = add("threshold", gaussian_control, replace(
        pipelines[gaussian_control], segmentation="fixed", fixed_threshold=best_threshold["threshold"]))

    adaptive = {}
    gaussian_settings = ((101, -3), (61, -3), (151, -3), (101, -5), (151, -5), (101, -8), (151, -8))
    for intensity in ("original", "stretch", "clahe"):
        otsu = preprocessing[intensity, "gaussian", 5]
        for block, c in gaussian_settings:
            anchor_block = 101 if c == -3 else block
            control = adaptive.get((intensity, anchor_block, -3), otsu)
            config = replace(pipelines[otsu], segmentation="adaptive", adaptive_block=block, adaptive_c=c)
            adaptive[intensity, block, c] = add("threshold", control, config)

    best_otsu = min((key for key in preprocessing.values() if pipelines[key].filter_name != "none"), key=rank)
    starting_points = (best_otsu, fixed, min(adaptive.values(), key=rank))
    separation_controls = []
    for start in starting_points:
        tried = {}
        for order, size in (
            (("erosion",), 3), (("dilation",), 3), (("opening",), 3), (("closing",), 3),
            (("opening",), 5), (("closing",), 5),
            (("opening", "closing"), 5), (("closing", "opening"), 5),
        ):
            control = start
            if size == 5:
                control = tried[(order, 3)] if len(order) == 1 else tried[(order[:1], 5)]
            config = replace(pipelines[start], morphology=order, morph_size=size)
            tried[order, size] = add("morphology", control, config)
        separation_controls.append(tried[("closing",), 5])

    # Aynı ön plan maskesinde en çok birleşen TRA işareti olan ayarı da incele.
    most_merged = min(pipelines, key=lambda key: (-summaries[key]["merged_components"], rank(key)))
    for control in dict.fromkeys([*separation_controls, most_merged]):
        stage = "negative_control" if control == most_merged and control not in separation_controls else "separation"
        for spacing in (24, 30):
            add(stage, control, replace(pipelines[control], watershed_spacing=spacing))

    for block, c, parent_block, parent_c in (
        (151, -10, 151, -8), (151, -12, 151, -10),
        (201, -8, 151, -8), (251, -8, 201, -8), (201, -10, 201, -8),
    ):
        control = adaptive["clahe", parent_block, parent_c]
        config = replace(pipelines[control], adaptive_block=block, adaptive_c=c)
        adaptive["clahe", block, c] = add("adaptive_extension", control, config)

    for control in (fixed, "E45", "E47"):
        for area in (100, 200, 300):
            add("area_after_preprocessing", control, replace(pipelines[control], min_area=area))

    for row in thresholds:
        threshold = row["threshold"]
        if row["detected_markers"] is not None and threshold != best_threshold["threshold"]:
            add("fixed_shortlist", fixed, replace(pipelines[fixed], fixed_threshold=threshold))

    candidates = shortlist_candidates(pipelines, summaries)
    return DevelopmentRun(pipelines, summaries, frame_rows, thresholds, candidates, timings)


def write_results(run: DevelopmentRun) -> None:
    outputs = Path("outputs")
    outputs.mkdir(exist_ok=True)
    files = {
        "experiments.csv": list(run.summary.values()),
        "development_results.csv": run.frames,
        "fixed_threshold_sweep.csv": run.thresholds,
        outputs / "development_timings.csv": run.timings,
    }
    for filename, rows in files.items():
        with Path(filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    candidates = [dict(experiment_id=key, **asdict(run.pipelines[key])) for key in run.candidates]
    Path("candidate_pipelines.json").write_bytes((json.dumps(candidates, indent=2) + "\n").encode("utf-8"))

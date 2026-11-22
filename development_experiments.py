"""Kontrollü deneyleri yalnızca geliştirme karelerinde çalıştırır."""

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from cell_counting import marker_overlap, positive_ids, read_development_reference, read_grayscale
from frame_selection import DATA_DIR, SelectedFrame, select_frames, write_selection
from pipelines import Pipeline, preprocess, run_pipeline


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


def measure_pipeline(samples: list[Sample], pipeline: Pipeline) -> list[dict]:
    rows = []
    for sample in samples:
        result = run_pipeline(sample.image, pipeline)
        overlap = marker_overlap(sample.markers, result.labels)
        error = result.count - sample.reference_count
        rows.append(dict(frame=sample.frame.frame, filename=sample.frame.filename,
                         reference_count=sample.reference_count, predicted_count=result.count,
                         error=error, absolute_error=abs(error),
                         missed_markers=len(overlap.missed_ids), split_markers=len(overlap.split_ids),
                         unmatched_components=overlap.unmatched_components,
                         merged_components=overlap.merged_components))
    return rows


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
    return rows


def run_development(samples: list[Sample]) -> DevelopmentRun:
    if not samples or any((s.frame.group, s.frame.sequence) != ("development", "01") for s in samples):
        raise ValueError("Yöntem seçimi için Sekans 01 geliştirme kareleri gerekli.")
    pipelines, summaries, frame_rows = {}, {}, []
    overlap_fields = ("missed_markers", "split_markers", "unmatched_components", "merged_components")

    def add(stage, control_id, config):
        experiment_id = f"E{len(pipelines) + 1:02d}"
        rows = measure_pipeline(samples, config)
        metrics = error_metrics([row["error"] for row in rows])
        summaries[experiment_id] = dict(
            experiment_id=experiment_id, stage=stage, control_id=control_id,
            intensity=config.intensity, filter=config.filter_name, segmentation=config.segmentation,
            morphology=" > ".join(config.morphology) or "none", connectivity=8,
            min_area_px=config.min_area, parameters=json.dumps(asdict(config), separators=(",", ":")),
            **{f"development_{key}": value for key, value in metrics.items()},
            **{key: sum(row[key] for row in rows) for key in overlap_fields},
        )
        pipelines[experiment_id] = config
        frame_rows.extend(dict(experiment_id=experiment_id, **row) for row in rows)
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
    best_threshold = min(thresholds, key=lambda row: (row["mae"], row["rmse"], abs(row["bias"]), row["threshold"]))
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

    families = ("otsu", "fixed", "adaptive")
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
        for spacing in (24, 30):
            add("separation", control, replace(pipelines[control], watershed_spacing=spacing))

    candidates = [min((key for key, config in pipelines.items()
                       if config.segmentation == family and config.filter_name != "none"), key=rank)
                  for family in families]
    return DevelopmentRun(pipelines, summaries, frame_rows, thresholds, candidates)


def write_results(run: DevelopmentRun) -> None:
    files = {
        "experiments.csv": list(run.summary.values()),
        "development_results.csv": run.frames,
        "fixed_threshold_sweep.csv": run.thresholds,
    }
    for filename, rows in files.items():
        with Path(filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    candidates = [dict(experiment_id=key, **asdict(run.pipelines[key])) for key in run.candidates]
    Path("candidate_pipelines.json").write_bytes((json.dumps(candidates, indent=2) + "\n").encode("utf-8"))

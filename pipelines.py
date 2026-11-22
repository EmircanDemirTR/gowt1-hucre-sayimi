"""Klasik hücre sayımı adımları. Girdi, tek kanallı 8 bit bir görüntü."""

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from cell_counting import BASELINE_MIN_AREA, keep_components, otsu_mask

MORPH_OPERATIONS = {
    "erosion": cv2.MORPH_ERODE,
    "dilation": cv2.MORPH_DILATE,
    "opening": cv2.MORPH_OPEN,
    "closing": cv2.MORPH_CLOSE,
}
SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)


@dataclass(frozen=True)
class Pipeline:
    intensity: str = "original"
    stretch_percentiles: tuple[float, float] = (1, 99.9)
    clahe_clip: float = 2.0
    clahe_grid: tuple[int, int] = (8, 8)
    filter_name: str = "none"
    filter_size: int = 0
    segmentation: str = "otsu"
    fixed_threshold: int | None = None
    adaptive_block: int = 101
    adaptive_c: int = -4
    morphology: tuple[str, ...] = ()
    morph_size: int = 0
    min_area: int = BASELINE_MIN_AREA
    watershed_spacing: int = 0


@dataclass(frozen=True)
class PipelineResult:
    image: np.ndarray
    binary: np.ndarray
    cleaned: np.ndarray
    labels: np.ndarray
    count: int


def transform_intensity(image: np.ndarray, config: Pipeline) -> np.ndarray:
    if config.intensity == "original":
        return image
    if config.intensity == "stretch":
        low, high = np.percentile(image, config.stretch_percentiles)
        if high <= low:
            return image
        return np.clip((image - low) * (255 / (high - low)), 0, 255).astype(np.uint8)
    if config.intensity == "equalize":
        return cv2.equalizeHist(image)
    if config.intensity == "clahe":
        return cv2.createCLAHE(config.clahe_clip, config.clahe_grid).apply(image)
    raise ValueError(f"Bilinmeyen yoğunluk dönüşümü: {config.intensity}")


def preprocess(image: np.ndarray, config: Pipeline) -> np.ndarray:
    image = transform_intensity(image, config)
    size = config.filter_size
    if config.filter_name == "none":
        return image
    if config.filter_name == "gaussian":
        return cv2.GaussianBlur(image, (size, size), sigmaX=0)
    if config.filter_name == "median":
        return cv2.medianBlur(image, size)
    if config.filter_name == "sharpen":
        return cv2.filter2D(image, -1, SHARPEN_KERNEL)
    raise ValueError(f"Bilinmeyen filtre: {config.filter_name}")


def segment(image: np.ndarray, config: Pipeline) -> np.ndarray:
    if config.segmentation == "otsu":
        return otsu_mask(image)[1]
    if config.segmentation == "fixed" and config.fixed_threshold is not None:
        return cv2.threshold(image, config.fixed_threshold, 255, cv2.THRESH_BINARY)[1]
    if config.segmentation == "adaptive":
        return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, config.adaptive_block, config.adaptive_c)
    raise ValueError(f"Eşikleme ayarı geçersiz: {config.segmentation}")


def split_touching(labels: np.ndarray, spacing: int) -> np.ndarray:
    foreground = labels > 0
    distance = cv2.distanceTransform(foreground.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    peaks = peak_local_max(distance, min_distance=spacing, labels=labels,
                           exclude_border=False, p_norm=2)
    seeds = np.zeros(labels.shape, dtype=np.int32)
    seeds[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    # Düz bir uzaklık platosunda tepe bulunamazsa bileşeni tek parça olarak koru.
    ids, first_pixels = np.unique(labels, return_index=True)
    unseeded = (ids > 0) & ~np.isin(ids, labels[tuple(peaks.T)])
    missing = first_pixels[unseeded]
    seeds.ravel()[missing] = np.arange(len(peaks) + 1, len(peaks) + len(missing) + 1)
    return watershed(-distance, seeds, mask=foreground, connectivity=2)


def run_pipeline(image: np.ndarray, config: Pipeline) -> PipelineResult:
    processed = preprocess(image, config)
    binary = segment(processed, config)
    cleaned = binary
    if config.morphology:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.morph_size,) * 2)
        for operation in config.morphology:
            cleaned = cv2.morphologyEx(cleaned, MORPH_OPERATIONS[operation], kernel)

    _, labels = cv2.connectedComponents(cleaned, connectivity=8)
    labels, count = keep_components(labels, config.min_area)
    if config.watershed_spacing > 0 and count > 0:
        labels = split_touching(labels, config.watershed_spacing)
        labels, count = keep_components(labels, config.min_area)
    return PipelineResult(processed, binary, cleaned, labels, count)


def timed_pipeline(image: np.ndarray, config: Pipeline) -> tuple[PipelineResult, float]:
    start = perf_counter()
    result = run_pipeline(image, config)
    return result, (perf_counter() - start) * 1_000

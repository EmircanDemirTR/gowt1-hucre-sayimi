"""Ham TIFF görüntüleri, takip etiketleri ve başlangıç sayım yöntemi."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from frame_selection import SelectedFrame

BASELINE_MIN_AREA = 50


@dataclass(frozen=True)
class BaselineResult:
    threshold: float
    mask: np.ndarray
    labels: np.ndarray
    count: int


@dataclass(frozen=True)
class MarkerOverlap:
    missed_ids: np.ndarray
    split_ids: np.ndarray
    unmatched_components: int
    extra_split_links: int
    merged_components: int


def read_grayscale(path: Path) -> np.ndarray:
    # TIFF'i diskten bayt olarak okumak, Windows'ta Türkçe karakterli yolları da destekler.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"8 veya 16 bit tek kanallı TIFF bekleniyordu: {path}")
    return image


def read_development_reference(
    data_dir: Path, frame: SelectedFrame, image_shape: tuple[int, ...]
) -> np.ndarray:
    if frame.group not in {"development", "validation"} or frame.sequence != "01":
        raise ValueError("Bu aşamada yalnızca Sekans 01 geliştirme ve doğrulama etiketleri okunabilir.")
    path = data_dir / "01_GT" / "TRA" / f"man_track{frame.frame:03d}.tif"
    labels = read_grayscale(path)
    if labels.shape != image_shape:
        raise ValueError(f"Görüntü ve takip etiketi boyutları uyuşmuyor: {path}")
    return labels


def positive_ids(labels: np.ndarray) -> np.ndarray:
    return np.unique(labels[labels > 0])


def marker_overlap(markers: np.ndarray, components: np.ndarray) -> MarkerOverlap:
    """En az bir ortak pikseli olan (TRA işareti, bileşen) çiftlerini sayar."""
    if markers.shape != components.shape:
        raise ValueError("TRA işaretleri ve bileşenler aynı boyutta olmalı.")
    shared = (markers > 0) & (components > 0)
    pairs = np.unique(np.column_stack((markers[shared], components[shared])), axis=0)
    matched_ids, components_per_marker = np.unique(pairs[:, 0], return_counts=True)
    matched_components, markers_per_component = np.unique(pairs[:, 1], return_counts=True)
    return MarkerOverlap(
        missed_ids=np.setdiff1d(positive_ids(markers), matched_ids),
        split_ids=matched_ids[components_per_marker > 1],
        unmatched_components=len(positive_ids(components)) - len(matched_components),
        extra_split_links=int((components_per_marker - 1).sum()),
        merged_components=int(np.count_nonzero(markers_per_component > 1)),
    )


def otsu_mask(image: np.ndarray) -> tuple[float, np.ndarray]:
    threshold, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return threshold, binary.astype(np.uint8, copy=False)


def otsu_components(image: np.ndarray) -> BaselineResult:
    threshold, mask = otsu_mask(image)
    number_of_labels, labels = cv2.connectedComponents(mask, connectivity=8)
    return BaselineResult(threshold, mask, labels, number_of_labels - 1)


def keep_components(labels: np.ndarray, min_area: int) -> tuple[np.ndarray, int]:
    keep = np.bincount(labels.ravel()) >= min_area
    keep[0] = False
    new_ids = np.cumsum(keep, dtype=np.int32)
    new_ids[~keep] = 0
    return new_ids[labels], int(keep.sum())


def otsu_baseline(image: np.ndarray) -> BaselineResult:
    raw = otsu_components(image)
    labels, count = keep_components(raw.labels, BASELINE_MIN_AREA)
    mask = (labels > 0).astype(np.uint8) * 255
    return BaselineResult(raw.threshold, mask, labels, count)

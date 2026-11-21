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


def otsu_components(image: np.ndarray) -> BaselineResult:
    threshold, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = binary.astype(np.uint8, copy=False)
    number_of_labels, labels = cv2.connectedComponents(mask, connectivity=8)
    return BaselineResult(threshold, mask, labels, number_of_labels - 1)


def otsu_baseline(image: np.ndarray) -> BaselineResult:
    raw = otsu_components(image)
    keep = np.bincount(raw.labels.ravel()) >= BASELINE_MIN_AREA
    keep[0] = False
    new_ids = np.cumsum(keep, dtype=np.int32)
    new_ids[~keep] = 0
    labels = new_ids[raw.labels]
    mask = (labels > 0).astype(np.uint8) * 255
    return BaselineResult(raw.threshold, mask, labels, int(keep.sum()))

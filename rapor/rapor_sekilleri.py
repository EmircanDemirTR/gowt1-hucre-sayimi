"""Raporun Şekil 3 ve Şekil 4 görsellerini outputs/ klasörüne yazar.

Veri seti depo kökündeki Fluo-N2DH-GOWT1/ klasöründe olmalıdır. Görseller veri seti
görüntüsü içerdiği için outputs/ klasörü GitHub'a yüklenmez.
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cell_counting import otsu_mask, read_grayscale
from pipelines import Pipeline, run_pipeline, transform_intensity

OUT = ROOT / "outputs"
DATA = ROOT / "Fluo-N2DH-GOWT1"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#24313c",
                     "figure.facecolor": "white", "axes.titlesize": 10})


def save_comparison():
    with (ROOT / "experiments.csv").open(encoding="utf-8", newline="") as file:
        configs = {r["experiment_id"]: Pipeline(**json.loads(r["parameters"]))
                   for r in csv.DictReader(file)}
    image = read_grayscale(DATA / "01" / "t047.tif")
    crop = np.s_[280:630, 165:515]
    keys = ("E06", "E24", "E29", "E45", "E65", "E67")
    runs = {key: run_pipeline(image, configs[key]) for key in keys}
    threshold, _ = otsu_mask(runs["E06"].image)
    titles = (f"E06 · Otsu T={threshold:g}", "E24 · Sabit T=11",
              "E29 · Adaptif 151, C=−5", "E45 · Morfolojisiz",
              "E65 · Closing 3×3 elips", "E67 · Closing 5×5 elips")
    fig = plt.figure(figsize=(9, 4.3), layout="constrained")
    grid = fig.add_gridspec(4, 3, height_ratios=(0.12, 1, 0.12, 1))
    for row, group in [(0, "(a) Ham yoğunluk + Gaussian 5×5"),
                       (2, "(b) CLAHE 2,0 / 8×8 + Gaussian 5×5 + adaptif 151, C=−8")]:
        ax = fig.add_subplot(grid[row, :])
        ax.axis("off")
        ax.text(0, 0.5, group, weight="bold", va="center", fontsize=10)
    for index, (key, title) in enumerate(zip(keys, titles)):
        ax = fig.add_subplot(grid[1 if index < 3 else 3, index % 3])
        result = runs[key]
        ax.imshow((result.labels > 0)[crop], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{title} · n={result.count}")
        ax.axis("off")
    fig.savefig(OUT / "rapor_sekil_3.png", dpi=240)
    plt.close(fig)


def save_pipeline():
    lock = json.loads((ROOT / "final_pipeline.json").read_text(encoding="utf-8"))
    config = Pipeline(**lock["parameters"])
    frame = read_grayscale(DATA / "01" / "t057.tif")
    final = run_pipeline(frame, config)
    clahe = transform_intensity(frame, config)
    color_lookup = np.vstack((np.zeros((1, 3)), plt.colormaps["tab20"].colors))
    labels = color_lookup[1 + ((final.labels - 1) * 9) % 20]
    labels[final.labels == 0] = 0
    panels = (
        ("1 · Ham görüntü (0–100)", frame, 100),
        ("2 · CLAHE 2,0 / 8×8 (0–100)", clahe, 100),
        ("3 · Gaussian 5×5 (0–100)", final.image, 100),
        ("4 · Adaptif Gaussian 151, C=−8", final.binary, 255),
        ("5 · Closing, 5×5 elips", final.cleaned, 255),
        (f"6 · 8 komşuluk, ≥50 px² · n={final.count}", labels, None),
    )
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.9), layout="constrained")
    for ax, (title, image, maximum) in zip(axes.flat, panels):
        ax.imshow(image, cmap="gray", vmin=0, vmax=maximum)
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(OUT / "rapor_sekil_4.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    if not DATA.is_dir():
        raise SystemExit(f"Veri seti bulunamadı: {DATA}. Eğitim arşivini depo köküne açın.")
    OUT.mkdir(exist_ok=True)
    save_comparison()
    save_pipeline()

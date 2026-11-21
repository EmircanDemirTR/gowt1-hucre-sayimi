"""Ödevde kullanılacak kareleri eğitim arşivinden bir kez seçer."""

import argparse
import csv
import io
import random
from dataclasses import asdict, dataclass
from pathlib import Path

DATA_DIR = Path("Fluo-N2DH-GOWT1")
SEED = 11032
MIN_GAP = 5
BLOCK_LENGTH = 5
MAX_ATTEMPTS = 10_000
EXPECTED_FRAMES = tuple(range(92))


@dataclass(frozen=True)
class SelectedFrame:
    group: str
    sequence: str
    frame: int
    filename: str
    test_block: int | None
    seed: int


def list_frames(data_dir: Path, sequence: str) -> tuple[int, ...]:
    folder = data_dir / sequence
    if not folder.is_dir():
        raise FileNotFoundError(f"Sekans klasörü bulunamadı: {folder}")
    numbers = tuple(sorted(int(path.stem[1:]) for path in folder.glob("t[0-9][0-9][0-9].tif")))
    if numbers != EXPECTED_FRAMES:
        missing = sorted(set(EXPECTED_FRAMES) - set(numbers))
        extra = sorted(set(numbers) - set(EXPECTED_FRAMES))
        raise ValueError(f"Sekans {sequence} eksik veya farklı. Eksik: {missing}, fazla: {extra}.")
    return numbers


def select_development_and_validation(
    frames: tuple[int, ...], rng: random.Random
) -> tuple[list[int], list[int]]:
    for _ in range(MAX_ATTEMPTS):
        validation = sorted(rng.sample(frames, 5))
        pool = [
            frame for frame in frames
            if all(abs(frame - other) > MIN_GAP for other in validation)
        ]
        if len(pool) >= 10:
            return sorted(rng.sample(pool, 10)), validation
    raise ValueError("Geliştirme ve doğrulama kareleri için yeterli zamansal boşluk bulunamadı.")


def select_test_block_starts(frames: tuple[int, ...], rng: random.Random) -> list[int]:
    available = set(frames)
    starts = [
        start for start in frames
        if all(start + offset in available for offset in range(BLOCK_LENGTH))
    ]
    if len(starts) < 3:
        raise ValueError("Test için üç ardışık blok oluşturulamadı.")
    for _ in range(MAX_ATTEMPTS):
        chosen = sorted(rng.sample(starts, 3))
        # Bir bloğun son karesi ile diğerinin ilk karesi arasında beş boş kare kalır.
        if all(right - left >= BLOCK_LENGTH + MIN_GAP for left, right in zip(chosen, chosen[1:])):
            return chosen
    raise ValueError("Test blokları için yeterli zamansal boşluk bulunamadı.")


def select_frames(data_dir: Path = DATA_DIR, seed: int = SEED) -> list[SelectedFrame]:
    first = list_frames(data_dir, "01")
    second = list_frames(data_dir, "02")
    rng = random.Random(seed)
    development, validation = select_development_and_validation(first, rng)
    starts = select_test_block_starts(second, rng)
    return [
        SelectedFrame(group, "01", frame, f"t{frame:03d}.tif", None, seed)
        for group, frames in (("development", development), ("validation", validation))
        for frame in frames
    ] + [
        SelectedFrame("test", "02", frame, f"t{frame:03d}.tif", block, seed)
        for block, start in enumerate(starts, 1)
        for frame in range(start, start + BLOCK_LENGTH)
    ]


def write_selection(frames: list[SelectedFrame], output: Path) -> Path:
    rows = [asdict(frame) for frame in frames]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    content = buffer.getvalue().encode("utf-8")
    try:
        with output.open("xb") as file:
            file.write(content)
    except FileExistsError:
        if output.read_bytes().replace(b"\r\n", b"\n") != content:
            raise ValueError(f"Kayıtlı kare seçimi yeniden üretilen seçimle uyuşmuyor: {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=Path("selected_frames.csv"))
    arguments = parser.parse_args()
    output = write_selection(select_frames(arguments.data_dir), arguments.output)
    print(f"Seed {SEED} ile 30 kare kaydedildi veya doğrulandı: {output}")

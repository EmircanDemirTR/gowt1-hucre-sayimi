import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cell_counting import marker_overlap, otsu_baseline, otsu_components
from cell_counting import positive_ids, read_development_reference
from frame_selection import (
    EXPECTED_FRAMES,
    SelectedFrame,
    select_frames,
    select_test_block_starts,
    write_selection,
)


class FrameSelectionTests(unittest.TestCase):
    def test_split_and_csv_are_reproducible(self):
        with patch("frame_selection.list_frames", return_value=EXPECTED_FRAMES):
            frames = select_frames()
        dev = [f.frame for f in frames if f.group == "development"]
        val = [f.frame for f in frames if f.group == "validation"]
        self.assertEqual((len(dev), len(val), len(frames)), (10, 5, 30))
        self.assertEqual(min(abs(d - v) - 1 for d in dev for v in val), 5)
        self.assertTrue(all(f.sequence == "01" for f in frames[:15]))
        self.assertTrue(all(f.sequence == "02" for f in frames[15:]))
        blocks = [[f.frame for f in frames if f.test_block == block] for block in (1, 2, 3)]
        for block in blocks:
            self.assertEqual(block, list(range(block[0], block[0] + 5)))
        self.assertTrue(all(right[0] - left[-1] - 1 >= 5 for left, right in zip(blocks, blocks[1:])))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "selected_frames.csv"
            write_selection(frames, output)
            write_selection(frames, output)
            self.assertEqual(output.read_bytes(), Path("selected_frames.csv").read_bytes())
            with self.assertRaisesRegex(ValueError, "uyuşmuyor"):
                write_selection(list(reversed(frames)), output)

    def test_overlapping_test_blocks_trigger_a_retry(self):
        rng = random.Random(1)
        with patch.object(rng, "sample", side_effect=[[0, 4, 40], [1, 11, 50]]) as sample:
            self.assertEqual(select_test_block_starts(EXPECTED_FRAMES, rng), [1, 11, 50])
        self.assertEqual(sample.call_count, 2)

    def test_missing_raw_frame_stops_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "01").mkdir()
            with self.assertRaisesRegex(ValueError, "Sekans 01 eksik"):
                select_frames(Path(directory))


class CellCountingTests(unittest.TestCase):
    def test_reference_counts_distinct_ids_even_when_they_touch(self):
        labels = np.array([[0, 8, 10], [8, 0, 10]], dtype=np.uint16)
        np.testing.assert_array_equal(positive_ids(labels), [8, 10])

    def test_marker_overlap_counts_distinct_pairs(self):
        markers = np.array([[1, 1, 1, 2, 2, 0, 5]])
        components = np.array([[7, 7, 8, 8, 8, 9, 0]])
        overlap = marker_overlap(markers, components)
        np.testing.assert_array_equal(overlap.missed_ids, [5])
        np.testing.assert_array_equal(overlap.split_ids, [1])
        self.assertEqual(overlap.unmatched_components, 1)
        self.assertEqual(overlap.extra_split_links, 1)
        self.assertEqual(overlap.merged_components, 1)

    def test_test_reference_is_blocked_before_file_access(self):
        frame = SelectedFrame("test", "02", 0, "t000.tif", 1, 11032)
        with patch("cell_counting.read_grayscale") as read:
            with self.assertRaises(ValueError):
                read_development_reference(Path("unused"), frame, (10, 10))
        read.assert_not_called()

    def test_otsu_keeps_16_bit_intensity_and_uses_eight_neighbors(self):
        image = np.zeros((10, 10), dtype=np.uint16)
        image[1:3, 1:3] = 2048
        image[3, 3] = 2048
        image[7:9, 7:9] = 2048
        result = otsu_components(image)
        self.assertEqual(result.count, 2)
        np.testing.assert_array_equal(result.mask > 0, image > 0)
        self.assertEqual(result.labels[2, 2], result.labels[3, 3])

    def test_baseline_keeps_components_of_at_least_50_pixels(self):
        image = np.zeros((18, 24), dtype=np.uint8)
        image[1:8, 1:8] = 255  # 49 piksel
        image[10:15, 12:22] = 255  # 50 piksel
        result = otsu_baseline(image)
        self.assertEqual(result.count, 1)
        self.assertEqual(np.count_nonzero(result.mask), 50)
        self.assertEqual(result.labels[1, 1], 0)
        self.assertEqual(result.labels[10, 12], 1)


if __name__ == "__main__":
    unittest.main()

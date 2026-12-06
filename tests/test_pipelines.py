import unittest
from dataclasses import replace

import numpy as np

from cell_counting import otsu_baseline
from development_experiments import Sample, fixed_threshold_sweep, run_development, shortlist_candidates
from frame_selection import SelectedFrame
from pipelines import Pipeline, run_pipeline


class PipelineTests(unittest.TestCase):
    def test_default_pipeline_matches_baseline(self):
        image = np.zeros((40, 40), dtype=np.uint8)
        image[2:14, 2:14] = 96
        image[22:32, 22:32] = 60
        image[18, 18] = 88
        baseline = otsu_baseline(image)
        actual = run_pipeline(image, Pipeline())
        self.assertEqual(actual.count, baseline.count)
        np.testing.assert_array_equal(actual.labels, baseline.labels)

    def test_watershed_separates_touching_disks(self):
        y, x = np.ogrid[:100, :100]
        foreground = ((x - 34)**2 + (y - 50)**2 < 20**2) | ((x - 64)**2 + (y - 50)**2 < 20**2)
        image = foreground.astype(np.uint8) * 150
        config = Pipeline(segmentation="fixed", fixed_threshold=100)
        self.assertEqual(run_pipeline(image, config).count, 1)
        separated = run_pipeline(image, replace(config, watershed_spacing=20))
        self.assertEqual(separated.count, 2)
        np.testing.assert_array_equal(separated.labels > 0, foreground)

    def test_watershed_preserves_flat_foreground(self):
        image = np.full((20, 20), 150, dtype=np.uint8)
        config = Pipeline(segmentation="fixed", fixed_threshold=100, watershed_spacing=10)
        result = run_pipeline(image, config)
        self.assertEqual(result.count, 1)
        self.assertTrue(np.all(result.labels == 1))

    def test_fixed_sweep_skips_equivalent_thresholds(self):
        image = np.zeros((30, 30), dtype=np.uint8)
        image[2:10, 2:10] = 8
        image[19:27, 19:27] = 30
        frame = SelectedFrame("development", "01", 1, "t001.tif", None, 11032)
        sample = Sample(frame, image, image > 8, 1)
        sweep = fixed_threshold_sweep([sample], Pipeline())
        self.assertEqual([row["threshold"] for row in sweep], [0, 8, 30])
        self.assertEqual([row["mae"] for row in sweep], [1.0, 0.0, 1.0])

    def test_experiment_runner_rejects_holdout_samples(self):
        frame = SelectedFrame("validation", "01", 9, "t009.tif", None, 11032)
        image = np.zeros((10, 10), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "geliştirme kareleri"):
            run_development([Sample(frame, image, image, 0)])

    def test_shortlist_favors_detection_among_close_count_errors(self):
        rows = [
            ("E01", "original", "otsu", 1.4, 155, 27),
            ("E02", "original", "fixed", 1.6, 198, 18),
            ("E03", "original", "fixed", 1.8, 203, 4),
            ("E04", "clahe", "adaptive", 2.0, 200, 9),
            ("E05", "original", "adaptive", 1.9, 198, 18),
            ("E06", "stretch", "adaptive", 2.3, 220, 2),
        ]
        configs, scores = {}, {}
        for key, intensity, method, mae, found, split in rows:
            configs[key] = Pipeline(intensity=intensity, segmentation=method)
            scores[key] = dict(stage="threshold", development_mae=mae, development_rmse=mae,
                               detected_markers=found, split_markers=split, detection_rate=found / 227)
        self.assertEqual(shortlist_candidates(configs, scores), ["E03", "E04", "E05"])
        with self.assertRaisesRegex(ValueError, "1 aday bulundu"):
            shortlist_candidates(configs, scores, mae_tolerance=0.2)


if __name__ == "__main__":
    unittest.main()

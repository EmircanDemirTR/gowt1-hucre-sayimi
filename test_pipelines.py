import unittest
from dataclasses import replace

import numpy as np

from cell_counting import otsu_baseline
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


if __name__ == "__main__":
    unittest.main()

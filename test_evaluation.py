import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluation import evaluate_test, verify_test_lock
from frame_selection import SEED, SelectedFrame
from validation import LOCKED_PREDICTIONS, read_rows


class EvaluationLockTests(unittest.TestCase):
    def test_changed_lock_is_rejected_before_reading_a_tiff(self):
        with tempfile.TemporaryDirectory() as directory:
            altered = Path(directory) / "final_pipeline.json"
            altered.write_bytes(b"{}\n")
            with patch("evaluation.FINAL_PIPELINE", altered), patch("evaluation.read_grayscale") as read:
                with self.assertRaisesRegex(ValueError, "final_pipeline.json"):
                    verify_test_lock()
            read.assert_not_called()

    def test_recomputed_count_mismatch_stops_the_check(self):
        frames = [SelectedFrame("test", row["sequence"], int(row["frame"]), row["filename"],
                                int(row["test_block"]), SEED)
                  for row in read_rows(LOCKED_PREDICTIONS)]
        with (patch("evaluation.select_frames", return_value=frames),
              patch("evaluation.read_grayscale") as read, patch("evaluation.run_pipeline") as run):
            run.return_value.count = -1
            with self.assertRaisesRegex(ValueError, frames[0].filename):
                verify_test_lock()
        self.assertEqual(read.call_count, 1)

    def test_invalid_lock_prevents_test_label_access(self):
        with (patch("evaluation.verify_test_lock", side_effect=ValueError("Kilit bozuk")),
              patch("evaluation.read_test_reference") as read_reference):
            with self.assertRaisesRegex(ValueError, "Kilit bozuk"):
                evaluate_test()
        read_reference.assert_not_called()

    def test_reference_counts_unique_positive_ids_and_metrics_use_locked_predictions(self):
        lock = {"baseline_experiment_id": "E03", "experiment_id": "E67"}
        rows = [dict(sequence="02", filename=f"t{frame:03d}.tif", frame=str(frame), test_block="1",
                     baseline_count="1", final_count="2", baseline_processing_ms="10.0",
                     final_processing_ms="20.0") for frame in range(2)]
        labels = [np.array([[0, 8, 8], [3, 0, 0]]), np.array([[0, 9, 9], [9, 0, 0]])]
        with (patch("evaluation.verify_test_lock", return_value=(lock, rows)),
              patch("evaluation.read_grayscale", return_value=np.zeros((2, 3))),
              patch("evaluation.read_test_reference", side_effect=labels)):
            _, results, (baseline, final) = evaluate_test()

        self.assertEqual([row["reference_count"] for row in results], [2, 1])
        self.assertEqual([row["baseline_abs_error"] for row in results], [1, 0])
        self.assertEqual([row["final_abs_error"] for row in results], [0, 1])
        self.assertEqual((baseline["mae"], baseline["rmse"], baseline["bias"]), (0.5, 0.7071, -0.5))
        self.assertEqual((final["bias"], final["exact_count_accuracy"], final["mean_processing_ms"]),
                         (0.5, 0.5, 20.0))


if __name__ == "__main__":
    unittest.main()

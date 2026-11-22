import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import verify_test_lock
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


if __name__ == "__main__":
    unittest.main()

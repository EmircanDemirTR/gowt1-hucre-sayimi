import tempfile
import unittest
from pathlib import Path

from pipelines import Pipeline
from validation import choose_winner, publish_once


class ValidationTests(unittest.TestCase):
    def test_validation_breaks_ties_by_rmse_time_and_steps(self):
        scores = [(4, 4, 2, 3), (3, 4, 2, 3), (3, 3, 12, 3),
                  (3, 3, 10, 5), (3, 3, 10, 4)]
        rows = [dict(experiment_id=key, validation_mae=mae, validation_rmse=rmse,
                     mean_processing_ms=ms, pipeline_steps=steps, selected="yes" if key == "E05" else "no")
                for key, (mae, rmse, ms, steps) in zip(("E01", "E02", "E03", "E04", "E05"), scores)]
        configs = {row["experiment_id"]: Pipeline() for row in rows}
        self.assertEqual(choose_winner(rows, configs), "E05")
        rows[-1]["selected"] = "no"
        rows[0]["selected"] = "yes"
        with self.assertRaisesRegex(ValueError, "metrik sırasıyla"):
            choose_winner(rows, configs)

    def test_publish_once_retains_first_complete_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "locked.csv"
            publish_once(target, b"first\n")
            publish_once(target, b"second\n")
            self.assertEqual(target.read_bytes(), b"first\n")
            self.assertEqual(list(target.parent.iterdir()), [target])


if __name__ == "__main__":
    unittest.main()

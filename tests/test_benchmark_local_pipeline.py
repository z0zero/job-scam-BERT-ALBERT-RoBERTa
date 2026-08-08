import unittest
from unittest.mock import patch

from scripts.benchmark_local_pipeline import (
    measure_stage,
    parse_test_samples,
    summarize_timings,
)


class LocalPipelineBenchmarkTests(unittest.TestCase):
    def test_parse_test_samples_preserves_labels_and_posting_text(self):
        source = """
        Test 1 - Expected Result: Legitimate Job
        ------------------------------------------------------------

        Stable engineering role with normal requirements.

        ------------------------------------------------------------
        Test 2 - Expected Result: Potential Scam
        ------------------------------------------------------------

        Pay a registration fee and send bank details immediately.
        """

        samples = parse_test_samples(source)

        self.assertEqual(
            samples,
            [
                {
                    "name": "test_1",
                    "expected_label": "Legitimate Job",
                    "text": "Stable engineering role with normal requirements.",
                },
                {
                    "name": "test_2",
                    "expected_label": "Potential Scam",
                    "text": (
                        "Pay a registration fee and send bank details "
                        "immediately."
                    ),
                },
            ],
        )

    def test_summarize_timings_reports_distribution_in_milliseconds(self):
        summary = summarize_timings([0.010, 0.020, 0.030, 0.040, 0.050])

        self.assertEqual(summary["count"], 5)
        self.assertAlmostEqual(summary["mean_ms"], 30.0)
        self.assertAlmostEqual(summary["median_ms"], 30.0)
        self.assertAlmostEqual(summary["stdev_ms"], 15.811388, places=6)
        self.assertAlmostEqual(summary["p95_ms"], 48.0)
        self.assertAlmostEqual(summary["min_ms"], 10.0)
        self.assertAlmostEqual(summary["max_ms"], 50.0)

    def test_measure_stage_excludes_warmups_from_recorded_trials(self):
        calls = []

        def operation():
            calls.append(len(calls) + 1)
            return calls[-1]

        with patch(
            "scripts.benchmark_local_pipeline.time.perf_counter",
            side_effect=[0.0, 0.01, 1.0, 1.02],
        ):
            durations, outputs = measure_stage(
                operation,
                warmups=1,
                repeats=2,
            )

        self.assertEqual(calls, [1, 2, 3])
        self.assertEqual(outputs, [2, 3])
        self.assertEqual(durations, [0.01, 0.02])


if __name__ == "__main__":
    unittest.main()

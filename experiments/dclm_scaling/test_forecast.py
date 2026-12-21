"""CPU-only checks for queued and completed states, including the 1B gate."""

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from forecast import forecast
import run_forecast as q


class Study(unittest.TestCase):
    def test_holdout(self):
        plan = q.jobs()
        self.assertEqual([x["steps"] for x in plan], [32, 1280, 5100, 5100, 5100])
        for x in plan:
            self.assertEqual(x["tokens"], x["steps"] * 48 * 2048)
        f = forecast()
        self.assertEqual(f["shared_alpha"], 0.52)
        for p, expect in zip(f["predictions"], [3.80005643, 3.35148252], strict=True):
            self.assertAlmostEqual(p["ce_1b"], expect)
        with self.assertRaises(ValueError):
            q.score(dict(plan[3], losses=[3.4]), [], f)

    def test_wait(self):
        with (
            patch.object(q, "locked", return_value=True),
            patch.object(q, "stop", side_effect=[False, True]),
            patch.object(q.time, "sleep"),
            patch.object(q.pilot, "status"),
            patch.object(q.subprocess, "run") as recover,
        ):
            self.assertIsNone(q.wait_for_matched(time.time() + 60))
            recover.assert_not_called()

    def test_recovery(self):
        prior = [None] * 30
        with (
            patch.object(q, "locked", return_value=False),
            patch.object(q, "uvm_blocked", return_value=False),
            patch.object(q, "stop", return_value=False),
            patch.object(q, "previous", side_effect=[prior[:27], prior, prior]),
            patch.object(q.pilot, "status"),
            patch.object(q.subprocess, "run") as recover,
        ):
            self.assertEqual(q.wait_for_matched(time.time() + 60), prior)
            self.assertEqual(recover.call_count, 1)

    def run_mock(self, peak):
        prior = [
            dict(x, arm="canonical", losses=[3.6], seconds=10, job="control")
            for x in q.jobs()[3:]
        ]

        def mock_run(row):
            return dict(
                row,
                ranks=[dict(rank=0), dict(rank=1)],
                peak_mib=[peak, peak],
                seconds=11,
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(q, "ROOT", Path(tmp)),
            patch.object(q, "wait_for_matched", return_value=prior),
            patch.object(q, "stop", return_value=False),
            patch.object(q.pilot, "run", side_effect=mock_run),
            patch.object(q, "exact_losses", return_value=[3.5] * 4),
            patch.object(q.pilot, "status") as status,
        ):
            q.execute(forecast(), 0)
            rows = json.loads((Path(tmp) / "scores.json").read_text())
            self.assertEqual(rows[-1]["comparison"]["wall_ratio"], 1.1)
            self.assertAlmostEqual(rows[-1]["comparison"]["gain_ce"], 0.1)
            return status.call_args, rows

    def test_complete(self):
        call, rows = self.run_mock(90000)
        self.assertEqual(len(rows), 5)
        self.assertEqual(call.args[1], "complete")
        self.assertFalse(call.kwargs["forecast_pass"])

    def test_high_memory_fallback(self):
        call, rows = self.run_mock(135001)
        self.assertEqual(len(rows), 3)
        self.assertIsNone(call.kwargs["forecast_pass"])
        self.assertEqual(call.args[1], "partial")


if __name__ == "__main__":
    unittest.main()

"""The reference suite must pass without a miss."""

from __future__ import annotations

import unittest

from evaluation import evaluate_all


class EvaluationSuiteTests(unittest.TestCase):
    def test_reference_suite_passes(self) -> None:
        for report in evaluate_all():
            missed = [case for case in report.cases if not case.passed]
            self.assertEqual(missed, [], report.name)


if __name__ == "__main__":
    unittest.main()

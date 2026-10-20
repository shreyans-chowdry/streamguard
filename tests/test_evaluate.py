import numpy as np
import pytest

from training.evaluate import report, threshold_at_precision


def test_threshold_is_lowest_score_meeting_precision():
    y = np.array([0, 0, 1, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    # >=0.4 gives precision 2/3, >=0.8 gives 1.0, >=0.3 gives 3/4
    assert threshold_at_precision(y, s, 0.75) == pytest.approx(0.3)
    assert threshold_at_precision(y, s, 0.9) == pytest.approx(0.8)


def test_report_counts():
    y = np.array([0, 0, 1, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    r = report(y, s, 0.8)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 0, 1, 3)
    assert r["precision"] == 1.0 and r["recall"] == pytest.approx(2 / 3)


def test_unreachable_precision_raises():
    with pytest.raises(ValueError):
        threshold_at_precision(np.array([1, 0]), np.array([0.1, 0.9]), 0.99)

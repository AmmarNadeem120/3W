import numpy as np
import pandas as pd

from process_sentinel.three_w.sensor_change import BLEND, RESCUE, SCREEN, ChangeRule, _change_features


def test_rescue_and_screen_only_change_borderline_decisions():
    components = pd.DataFrame({
        "base": [0.7, 0.9, 1.1, 1.3], "block_shift": [2.0, 2.0, 0.0, 0.0],
    })
    arguments = {"view": "block_shift", "band_or_weight": 0.2, "evidence": 1, "threshold": 1}
    np.testing.assert_array_equal(
        ChangeRule(RESCUE, **arguments).predict(components), [False, True, True, True],
    )
    np.testing.assert_array_equal(
        ChangeRule(SCREEN, **arguments).predict(components), [False, False, False, True],
    )
    np.testing.assert_array_equal(
        ChangeRule(BLEND, **arguments).predict(components), [False, True, False, True],
    )


def test_block_shift_respects_the_order_of_readings():
    windows = np.zeros((2, 180, 1))
    windows[0, -30:, 0] = 2
    windows[1, :30, 0] = 2
    shifts = _change_features(windows)["block_shift"]
    np.testing.assert_array_equal(shifts[:, 0], [2, 0])
    np.testing.assert_array_equal(shifts[:, 2], [2, -2])

# AI assistance: OpenAI Codex contributed to this file. See ATTRIBUTION.md.

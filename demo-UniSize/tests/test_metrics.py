"""Edge cases independent of any release. Do not use these as training data."""

import unittest

import numpy as np

from data_modules.unisize_dataset import limits
from evaluation.metrics import normalized, physical, relative, validation


class MetricTests(unittest.TestCase):
    def test_relative_units(self):
        y = np.array([[0.0, 1e-15], [1e-19, 1e-14], [100.0, 1e-13]])
        p = 1.1 * y
        re = relative(y, p, np.array([100.0, 1e-13]))
        self.assertTrue(np.isnan(re[:2, 0]).all())
        np.testing.assert_allclose(re[:, 1], 0.1)
        schema = {
            "parameters": [{"field": "r", "unit": "ohm"}, {"field": "c", "unit": "F"}]
        }
        m = physical(y, p, re, schema)
        self.assertEqual(m["r"]["undefined_re"], 2)
        self.assertEqual(m["c"]["undefined_re"], 0)
        self.assertEqual(m["c"]["re_lt_20pct"], 1)

    def test_aggregation(self):
        y = np.array([[1.0, 0.0], [1.0, 2.0]])
        m = normalized(y, y + [1.0, 0.0], ["constant", "varying"])
        self.assertEqual(m["r2"], 1.0)
        self.assertIsNone(m["per_parameter"]["constant"]["r2"])
        self.assertEqual(m["mse"], 0.5)
        self.assertAlmostEqual(m["rmse"], 0.5**0.5)

    def test_joint_box_and_step(self):
        schema = {
            "parameters": [
                {"min": 1.0, "max": 2.0, "step": 0.5},
                {"min": 1.0, "max": 2.0},
            ],
            "order": ["a", "b"],
            "sampling_boxes": {"low_a": [[0.5, 2], [1, 2]], "high_b": [[1, 2], [1, 3]]},
        }
        values = np.array([[0.5, 3.0], [1.35, 1.5]])
        raw, flags = limits(values, schema)
        np.testing.assert_array_equal(raw, values)
        self.assertFalse(flags["outside_sampling"].any())
        self.assertTrue(flags["off_grid"][1, 0])
        self.assertEqual(
            validation(values, schema)["any_joint_sampling_box_and_grid"], 0.0
        )
        processed, _ = limits(values, schema, True)
        np.testing.assert_allclose(processed, [[1.0, 2.0], [1.5, 1.5]])
        self.assertEqual(
            validation(processed, schema)["all_within_default_and_grid"], 1.0
        )

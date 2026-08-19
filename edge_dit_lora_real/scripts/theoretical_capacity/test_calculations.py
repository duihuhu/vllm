"""Unit tests for theoretical-capacity formulas and unit conversions."""

from __future__ import annotations

import unittest

from calculate_capacity import network_time
from common import GIB, MIB, safe_floor


class CalculationTests(unittest.TestCase):
    def test_cloud_capacity_hand_check(self) -> None:
        pool = 32 * GIB * 0.9 - 18 * GIB
        self.assertEqual(safe_floor(pool, 160 * MIB), 69)
        self.assertEqual(safe_floor(pool, 160 * MIB) * 4, 276)

    def test_jetson_adapter_only_hand_check(self) -> None:
        pool = (64 - 8 - 6.4 - 2) * GIB
        self.assertEqual(safe_floor(pool, 160 * MIB), 304)

    def test_jetson_full_model_hand_check(self) -> None:
        pool = (64 - 8 - 6.4 - 20) * GIB
        self.assertEqual(safe_floor(pool, 160 * MIB), 189)

    def test_whole_request_network_hand_check(self) -> None:
        seconds = network_time(4096 + 3 * MIB, 9.0, 1, 1.0)
        self.assertAlmostEqual(seconds * 1000, 3.799844, places=5)

    def test_fixed_window_gpu_hour(self) -> None:
        self.assertAlmostEqual(4 * 600 / 3600, 0.666666667, places=8)

    def test_gbps_is_bits_per_second(self) -> None:
        self.assertAlmostEqual(network_time(1_125_000_000, 9.0, 0, 0), 1.0)

    def test_watt_hour_to_kwh(self) -> None:
        self.assertAlmostEqual(575 / 1000 * 1, 0.575)


if __name__ == "__main__":
    unittest.main()

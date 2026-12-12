import time

import pytest

from measure import Phase


class FakeGPU:
    """Constant 10 W 'GPU' so the measurement logic can be tested without hardware."""
    ok = False
    has_energy_counter = False

    def power_w(self):
        return 10.0

    def util(self):
        return 50.0

    def mem_used_mb(self):
        return 100.0

    def energy_mj(self):
        return 0.0


def test_phase_measures_time_energy_and_ram():
    with Phase(FakeGPU(), tracker=None, name="t", device="cpu") as ph:
        time.sleep(0.3)
    r = ph.result
    assert r["time_s"] == pytest.approx(0.3, abs=0.1)
    # no hardware counter -> integrate the sampled 10 W over the sampled interval
    assert r["gpu_energy_j"] == pytest.approx(10 * 0.3, rel=0.35)
    assert r["gpu_util_avg"] == 50.0
    assert r["peak_ram_mb"] > 0
    assert r["peak_vram_nvml_mb"] == 100.0

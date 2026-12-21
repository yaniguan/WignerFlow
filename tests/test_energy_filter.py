"""FlashMD-style energy filter, inference switch S7 (issue #123)."""
import numpy as np
import pytest
import torch

from equitraj.energy import kinetic, lj_potential
from equitraj.rollout import rollout
from equitraj.thermostat import energy_rescale, lj_energy_fn
from equitraj.verdict import v0_not_applicable_reason

AR = 39.948


def _fcc(m=3, density_g_cm3=1.374, seed=0, temp_k=95.0):
    n = 4 * m ** 3
    side = (n * AR * 1.66053907 / density_g_cm3) ** (1 / 3)
    base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    cells = np.array([[i, j, k] for i in range(m) for j in range(m) for k in range(m)])
    x = (cells[:, None, :] + base[None]).reshape(-1, 3) * side / m
    rng = np.random.default_rng(seed)
    v = rng.normal(0, np.sqrt(0.83144626e-4 * temp_k / AR), (n, 3))
    v -= v.mean(0)
    return torch.tensor(x), torch.tensor(v), torch.eye(3, dtype=torch.float64) * side


def test_rescale_hits_target_energy_and_keeps_com():
    torch.manual_seed(0)
    n = 16
    masses = torch.full((n,), AR)
    v = torch.randn(2, n, 3, dtype=torch.float64) * 0.003 + torch.tensor([1e-4, 0.0, 0.0], dtype=torch.float64)
    u = torch.tensor([-10.0, -12.0], dtype=torch.float64)
    h = u + kinetic(v, masses) * torch.tensor([1.2, 0.8], dtype=torch.float64)
    v_new, fb = energy_rescale(v, masses, u, h)
    assert not fb.any()
    torch.testing.assert_close(u + kinetic(v_new, masses), h, rtol=1e-12, atol=1e-10)
    torch.testing.assert_close(v_new.mean(1), v.mean(1), rtol=0, atol=1e-15)  # equal masses: COM velocity kept


def test_fallback_is_counted_and_leaves_velocities_unchanged():
    n = 8
    masses = torch.full((n,), AR)
    v = torch.randn(1, n, 3, dtype=torch.float64) * 0.003
    u = torch.tensor([5.0], dtype=torch.float64)
    v_new, fb = energy_rescale(v, masses, u, torch.tensor([4.0], dtype=torch.float64))
    assert fb.all() and torch.equal(v_new, v)


class _CoolingPredictor:
    """Coasts positions and shrinks velocities by 5% per step: a model that runs cold."""

    def __init__(self, stride_fs=50.0):
        self.stride_fs = stride_fs
        self._p = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self._p])

    def predict(self, pos, vel, types, box, masses, noise=None, n_steps=1, **_):
        v = vel[:, -1]
        return v * 0.2, v * 0.95  # 10 fs of coasting keeps the configuration near the lattice


def test_rollout_filter_holds_reference_energy_and_reports_fallbacks():
    x, v, box = _fcc()
    n = x.shape[0]
    pos = torch.stack([x - (2 - f) * 10.0 * v for f in range(3)])[None].float()
    vel = torch.stack([v] * 3)[None].float()
    masses, types = torch.full((n,), AR), torch.zeros(n, dtype=torch.long)
    model = _CoolingPredictor()
    off = rollout(model, pos, vel, types, box[None], masses, 6, sampling_steps=1, min_dist=0.5)
    on = rollout(model, pos, vel, types, box[None], masses, 6, sampling_steps=1, min_dist=0.5,
                 energy_filter=lj_energy_fn())
    h = lambda o: (lj_potential(o["positions"][:, 0].double(), box) + kinetic(o["velocities"][:, 0], masses))  # noqa: E731
    h0 = on["energy_filter"]["H0_kJ_mol"][0]
    assert on["energy_filter"]["fallback_steps"] == [0] and on["energy_filter"]["steps"] == 6
    np.testing.assert_allclose(h(on).numpy(), h0, rtol=1e-5)
    assert h(off)[-1] < h0 - 1.0  # without the filter the cooling model loses energy
    with pytest.raises(ValueError, match="not both"):
        rollout(model, pos, vel, types, box[None], masses, 1, energy_filter=lj_energy_fn(),
                thermostat={"t_target": 95.0, "tau_fs": 500.0, "dt_fs": 50.0})


def test_learned_energy_offset_cancels():
    from equitraj.thermostat import learned_energy_fn

    class Shifted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("force_scale", torch.ones(1))
            self.w = torch.nn.Parameter(torch.ones(1))

        def atomic_energy(self, pos, types, box):
            return lj_potential(pos, box).float() + 1234.0

    x, v, box = _fcc()
    fn = learned_energy_fn(Shifted(), torch.zeros(x.shape[0], dtype=torch.long))
    u_lj = lj_potential(x[None], box)
    assert abs(float(fn(x[None].float(), box) - u_lj) - 1234.0) < 0.1


def test_filtered_runs_get_no_v0_verdict():
    assert v0_not_applicable_reason(10000, 15, 0.0, "ff") == "not applicable (energy filter)"
    assert v0_not_applicable_reason(10000, 15, 0.0, None) is None


def test_fallback_ignores_post_crash_steps_and_make_results_renders_fallback():
    from scripts.make_results import v0_cell

    class _CrashingThenFallback(torch.nn.Module):
        k = 3
        head_type = "flow"

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.calls = 0

        def predict(self, pos, vel, types, box, masses, n_steps=1, **_):
            self.calls += 1
            dx = torch.zeros_like(pos[:, -1])
            if self.calls == 1:
                # rollout 0 overlaps immediately (crash at step 1); rollout 1 stays healthy
                dx[0, 0] = pos[0, -1, 1] - pos[0, -1, 0]
            return dx, vel[:, -1] * 0.9

    x, v, box = _fcc()
    n = x.shape[0]
    pos = torch.stack([x - (2 - f) * 10.0 * v for f in range(3)])[None].repeat(2, 1, 1, 1).float()
    vel = torch.stack([v] * 3)[None].repeat(2, 1, 1, 1).float()
    masses, types = torch.full((n,), AR), torch.zeros(n, dtype=torch.long)
    out = rollout(_CrashingThenFallback(), pos, vel, types, box[None].repeat(2, 1, 1), masses,
                  4, sampling_steps=1, check_every=1, min_dist=1.0, energy_filter=lj_energy_fn())
    assert int(out["crash_step"][0]) == 1 and int(out["crash_step"][1]) == -1
    # rollout 0 crashed at step 1, so fallback_steps[0] cannot exceed 1 even though 4 steps ran
    assert out["energy_filter"]["fallback_steps"][0] <= 1

    cell = v0_cell({
        "steps": 10000, "n_rollouts": 15, "thermostat_tau_fs": 0.0,
        "energy_filter": {"kind": "lj", "fallback_frac": 0.003},
        "v0_verdict": "not applicable (energy filter)",
    })
    assert cell == "n/a (energy filter; fallback 0.3%)"

"""Equivariant vs plain vs rotation-augmented plain (issue #125): symmetry probe, augmentation, verdict."""
import torch

from equitraj.augment import (RandomRotationPredictor, augment_batch, equivariance_error, random_orthogonal,
                              rotate_windows)
from equitraj.energy import kinetic, lj_potential
from equitraj.model import make_model
from equitraj.rollout import min_pair_distance
from equitraj.symmetry_study import compare_arms
from scripts.plain_vs_equi import AR_MASS, fcc_argon_window

SMALL = dict(lmax=1, channels=8, heads=2, n_rbf=8, cutoff=4.0, n_spatial=1, n_fusion=1, n_denoiser=1)


def _window(m=2, k=2, jitter=0.2, seed=0):
    pos, vel, box = (t.double() for t in fcc_argon_window(m, k=k, seed=seed))
    g = torch.Generator().manual_seed(seed)
    pos = pos + jitter * torch.randn(pos.shape, generator=g, dtype=torch.float64)
    n = pos.shape[2]
    return pos, vel, box, torch.zeros(n, dtype=torch.long), torch.full((n,), AR_MASS, dtype=torch.float64)


def _model(arch):
    torch.manual_seed(0)
    model = make_model(n_types=1, k=2, stride_fs=50.0, arch=arch, **SMALL).double().eval()
    model.out_dx_std.fill_(0.05)
    model.out_v_std.fill_(0.001)
    return model


def _rotation(reflection):
    gen = torch.Generator().manual_seed(4)
    for _ in range(20):  # first draw with the requested determinant
        rot = random_orthogonal(1, reflections=True, generator=gen)
        if (float(torch.linalg.det(rot[0])) < 0) == reflection:
            return rot
    raise AssertionError("no rotation with the requested determinant")


def test_equivariant_model_has_float_rounding_rotation_error_and_plain_model_does_not():
    pos, vel, box, types, masses = _window()
    for reflection in (False, True):
        rot = _rotation(reflection)
        eq = equivariance_error(_model("equi"), pos, vel, types, box, masses, rot, n_steps=2,
                                generator=torch.Generator().manual_seed(1))
        pl = equivariance_error(_model("plain"), pos, vel, types, box, masses, rot, n_steps=2,
                                generator=torch.Generator().manual_seed(1))
        assert eq["dx_A"] < 1e-10 and eq["v_A_per_fs"] < 1e-12, (reflection, eq)
        assert pl["dx_A"] > 1e-4 and pl["v_A_per_fs"] > 1e-6, (reflection, pl)


def test_rotation_filter_leaves_the_equivariant_model_unchanged():
    pos, vel, box, types, masses = _window()
    torch.manual_seed(0)  # regression head: deterministic, so both calls see the same model output
    model = make_model(n_types=1, k=2, stride_fs=50.0, head="regression", **SMALL).double().eval()
    filt = RandomRotationPredictor(model, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        dx, v = model.predict(pos, vel, types, box, masses)
        dx_f, v_f = filt.predict(pos, vel, types, box, masses)
    assert torch.allclose(dx_f, dx, atol=1e-10) and torch.allclose(v_f, v, atol=1e-12)


def test_augmentation_preserves_physics_of_a_rotated_box():
    pos, vel, box, _, masses = _window(m=3, k=2, jitter=0.1)  # 108 atoms, box above twice the LJ cutoff
    for reflection in (False, True):
        rot = _rotation(reflection)
        p, v, bx = rotate_windows(pos, vel, box, rot)
        assert not torch.allclose(bx, box)  # the box really is rotated (no longer diagonal)
        for f in range(pos.shape[1]):
            e0, e1 = lj_potential(pos[:, f], box), lj_potential(p[:, f], bx)
            assert torch.allclose(e1, e0, rtol=1e-10, atol=1e-8)
            assert torch.allclose(min_pair_distance(p[:, f], bx), min_pair_distance(pos[:, f], box), atol=1e-10)
            assert torch.allclose(kinetic(v[:, f], masses), kinetic(vel[:, f], masses), rtol=1e-12)
        # relative vectors along the window (the displacement the model learns) rotate with the frame
        assert torch.allclose(p[:, 1] - p[:, 0], (pos[:, 1] - pos[:, 0]) @ rot[0].T, atol=1e-10)
    p, v, bx = augment_batch(pos.repeat(4, 1, 1, 1), vel.repeat(4, 1, 1, 1), box.repeat(4, 1, 1),
                             generator=torch.Generator().manual_seed(6))
    e = torch.stack([lj_potential(p[b, :1], bx[b]) for b in range(4)])
    assert torch.allclose(e, lj_potential(pos[:, 0], box).expand_as(e), rtol=1e-10, atol=1e-8)


def _metrics(ttf, t_rel_err, s_per_step, n_rollouts=5, t_gt=95.0):
    crashed = sum(s < 10000 for s in ttf)
    return {"stability": {"crashed": crashed, "steps_before_crash": list(ttf),
                          "median_steps_before_crash": float(sorted(ttf)[len(ttf) // 2])},
            "T_ground_truth_K": t_gt,
            "temperature": {"T_model_second_half_K": t_gt * (1 + t_rel_err)},
            "rdf": {"l1": 0.1},
            "speed": {"s_per_step_batch": s_per_step * n_rollouts},
            "n_rollouts": n_rollouts,
            "v0_verdict": {"all_pass": crashed == 0}}


def test_compare_arms_success_when_equivariance_clearly_helps():
    equi = [_metrics([10000] * 5, e, 0.02) for e in (0.01, 0.012, 0.009)]
    aug = [_metrics([800, 900, 1000, 1100, 1200], e, 0.01) for e in (0.2, 0.25, 0.3)]
    rep = compare_arms(equi, aug, n_boot=500)
    assert rep["verdict"].startswith("success")
    assert rep["equi_minus_aug_time_to_failure_steps"]["ci_lo"] > 0
    assert rep["equi_minus_aug_abs_T_rel_err"]["ci_hi"] < 0
    assert rep["arms"]["equi"]["stable_seeds"] == 3 and rep["arms"]["plain_aug"]["stable_seeds"] == 0


def test_compare_arms_kill_when_augmented_plain_matches_and_is_faster():
    equi = [_metrics([10000] * 5, 0.02, 0.02) for _ in range(3)]
    aug = [_metrics([10000] * 5, 0.02, 0.01) for _ in range(3)]
    plain = [_metrics([500] * 5, 0.5, 0.01) for _ in range(3)]
    rep = compare_arms(equi, aug, plain, n_boot=500)
    assert rep["aug_faster_per_step"]
    assert rep["verdict"].startswith("kill")
    assert set(rep["arms"]) == {"equi", "plain_aug", "plain"}


def test_compare_arms_inconclusive_when_matching_but_not_faster():
    equi = [_metrics([10000] * 5, 0.02, 0.01) for _ in range(3)]
    aug = [_metrics([10000] * 5, 0.02, 0.02) for _ in range(3)]
    assert compare_arms(equi, aug, n_boot=500)["verdict"] == "inconclusive"

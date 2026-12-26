"""When a v0 pass/fail verdict applies to an evaluation (issue #108). Pure Python, no torch.

The v0 criteria are defined for the full protocol only: model-only rollouts (no thermostat, no energy
filter, no rotation filter) of at least 15 rollouts x 10^4 steps. A short CPU audit or a thermostatted run still reports
every per-criterion number, but its verdict is "not applicable". A CSVR thermostat, for example,
pulls the temperature to its target, so the temperature criterion says little about the model.
"""

V0_MIN_STEPS = 10000
V0_MIN_ROLLOUTS = 15


def v0_not_applicable_reason(steps, n_rollouts, thermostat_tau_fs=0.0, energy_filter=None, rotation_filter=False):
    """None when the v0 verdict applies, else a label such as "not applicable (short run, thermostat)"."""
    reasons = []
    if int(steps) < V0_MIN_STEPS or int(n_rollouts) < V0_MIN_ROLLOUTS:
        reasons.append("short run")
    if thermostat_tau_fs is not None and float(thermostat_tau_fs) > 0:
        reasons.append("thermostat")
    if energy_filter not in (None, "", "none", False):
        reasons.append("energy filter")
    if rotation_filter:
        reasons.append("rotation filter")
    return None if not reasons else f"not applicable ({', '.join(reasons)})"


def v0_status(metrics):
    """Verdict of a metrics.json dict: True (pass), False (fail), a "not applicable (...)" string, or None
    when the file has no verdict.

    A full-protocol file without a stored verdict in which every rollout crashed (written before
    all-crashed runs stored one) is a fail, not a missing verdict.

    Older files store a v0_verdict dict even for short or thermostatted runs; the applicability rule
    is applied here as well, so they are reported the same way as new files.
    """
    reason = v0_not_applicable_reason(metrics.get("steps", 0), metrics.get("n_rollouts", 0),
                                      metrics.get("thermostat_tau_fs", 0.0), metrics.get("energy_filter"),
                                      metrics.get("rotation_filter", False))
    verdict = metrics.get("v0_verdict")
    if reason is not None:
        return reason
    if isinstance(verdict, str):
        return verdict
    if isinstance(verdict, dict) and "all_pass" in verdict:
        return bool(verdict["all_pass"])
    n_rollouts = int(metrics.get("n_rollouts", 0) or 0)
    crashed = (metrics.get("stability") or {}).get("crashed")
    if verdict is None and n_rollouts > 0 and crashed == n_rollouts:
        return False
    return None


def v0_passed(metrics):
    """True only for an applicable verdict that passes (used to count seeds meeting every v0 criterion)."""
    return v0_status(metrics) is True

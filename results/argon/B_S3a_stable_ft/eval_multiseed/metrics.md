# Multistart / multiseed evaluation

Per-rollout metrics; paired explicit RNG seeds across checkpoints. Percentile 95% cluster bootstrap of means over starts, retaining all seeds in each sampled start. Physical metrics use evaluate.py analysis conventions.

Physical metrics condition on survival; missing VACF zeros are excluded and counted. Errors are fractions; RDF L1 is in Å.

| Checkpoint | Metric | Mean | Bootstrap 95% CI | Valid / total |
|---|---|---:|---|---:|
| argon_flow_v0.pt | temperature_rel_err | 0.038201315 | [0.035479092, 0.040679513] | 24 / 24 |
| argon_flow_v0.pt | rdf_l1 | 0.078135717 | [0.076676812, 0.080017653] | 24 / 24 |
| argon_flow_v0.pt | vacf_zero_rel_err | 0.010038596 | [0.0068904905, 0.013199498] | 24 / 24 |
| argon_flow_v0.pt | D_rel_err | 0.08903013 | [0.065693489, 0.11034557] | 24 / 24 |
| argon_flow_v0.pt | crash_fraction | 0 | [0, 0] | 24 / 24 |
| argon_flow_v0.pt | steps_survived | 1000 | [1000, 1000] | 24 / 24 |
| argon_flow_v1_stable_ft_release.pt | temperature_rel_err | 0.098511161 | [0.094484469, 0.10284891] | 24 / 24 |
| argon_flow_v1_stable_ft_release.pt | rdf_l1 | 0.13531591 | [0.12876261, 0.14178216] | 24 / 24 |
| argon_flow_v1_stable_ft_release.pt | vacf_zero_rel_err | 0.012740442 | [0.0085734867, 0.016981506] | 24 / 24 |
| argon_flow_v1_stable_ft_release.pt | D_rel_err | 0.091796179 | [0.070063729, 0.11283392] | 24 / 24 |
| argon_flow_v1_stable_ft_release.pt | crash_fraction | 0 | [0, 0] | 24 / 24 |
| argon_flow_v1_stable_ft_release.pt | steps_survived | 1000 | [1000, 1000] | 24 / 24 |

Measured total wall time: 2697.781 s.

These intervals quantify start-window sampling, conditional on these checkpoints and test trajectories. Overlapping windows and few starts limit coverage. Short-time diffusion need not be in the diffusive regime; this is not a release certification.

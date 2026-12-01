# Bug classes and the property tests that guard them

This file lists the bugs we fixed in the past (from git history, merged PRs and closed
issues) and says which randomized rule in `tests/test_property_invariants.py` keeps each one
from coming back. Some fixes were docs, CI or notebook-only; they are listed but do not have
a property test, with the reason.

Run the tests:

```bash
pytest -q tests/test_property_invariants.py                     # default: 50 cases per rule
STRESS_EXAMPLES=200 pytest -q tests/test_property_invariants.py # longer local run
STRESS_SEED=123 pytest -q tests/test_property_invariants.py     # other random seed
```

Each failure message names the rule, the case index and the seed, so it can be replayed.

## Code bugs with a property test

| Source | Bug class | Rule that must always hold | Test |
|---|---|---|---|
| PR #87, PR #95 / #91 | minimum-image and periodic unwrapping errors | wrapped vector has fractional coordinates in [-0.5, 0.5], differs by a whole lattice vector, and ignores added lattice vectors | `test_minimum_image_lands_in_the_reference_cell_and_is_lattice_invariant` |
| PR #87 | numpy and torch minimum-image helpers drift apart | both helpers give the same vectors on random boxes | `test_numpy_minimum_image_matches_torch_for_orthorhombic_boxes` |
| #109, PR #113, PR #95 | overlap check using the wrong image | `min_pair_distance` equals an exhaustive 27-image search, with and without excluded pairs | `test_min_pair_distance_equals_exhaustive_image_search` |
| PR #111 | Verlet skin cache missing edges | cached neighbor list equals brute force on every frame of random walks, jumps and boundary crossings | `test_verlet_skin_cache_matches_brute_force_on_random_trajectories` |
| PR #111 | batched cache mixing replicas or skipping a rebuild | batched cache equals per-replica brute force; float64 min distance matches | `test_batched_verlet_cache_matches_per_replica_brute_force` |
| PR #87 | cell list dropping pairs near faces or in small boxes | cell list equals brute force | `test_cell_list_matches_brute_force` |
| PR #95 / #91 | per-graph COM removal mixing graphs | every graph has zero momentum after `remove_com`, for flat and batched layouts | `test_remove_com_zeroes_momentum_per_graph_for_every_layout` |
| PR #95, PR #87 | NaN or Inf temperature for 1 atom or too many constraints | temperature is finite, >= 0 and scales as v^2 | `test_temperature_is_finite_nonnegative_and_quadratic` |
| PR #87 | CSVR thermostat NaN at zero velocity or dof = 1 | output finite, same seed gives same output, direction and COM kept, dof < 1 rejected | `test_csvr_output_is_finite_reproducible_and_keeps_direction` |
| PR #95 / #91 | (B, 3, 3) box broadcast bug in `max_bond_deviation` | batched call equals per-system calls | `test_max_bond_deviation_batched_boxes_match_single_system_calls` |
| PR #95 / #91 | per-frame box broadcast bug in `lj_potential` | batched call equals per-frame calls | `test_lj_potential_batched_boxes_match_per_frame_calls` |
| #102, PR #105 | frozen rollouts counted as stable; NaN not flagged | NaN and frozen states are flagged; the first crash step is kept | `test_monitor_flags_nan_and_frozen_and_keeps_first_crash` |
| #102, PR #105 | frozen validation rollouts ranked as good checkpoints | lower crash fraction always ranks better; at the same crash fraction a frozen run ranks worse; score always finite | `test_selection_score_ranks_crashes_then_frozen_first` |
| #109, PR #113 | fixed 0.5 A overlap rule far below argon contact | threshold follows the data, scales with it, and keeps the override order | `test_overlap_threshold_follows_the_data_and_the_override_order` |
| #45, #101, #106, PR #52, PR #105, PR #112 | training snapshots silently run with the wrong attention | field-less training snapshots never fall back silently; they raise `MissingAttentionVersion` | `test_attention_version_never_silently_falls_back_for_training_snapshots` |
| PR #23 | resume replays or skips batches | resumed batch order equals the uninterrupted order | `test_epoch_sampler_resume_continues_the_exact_batch_order` |
| PR #23 | loss-spike guard state lost on resume | guard never accepts non-finite losses; state round-trips | `test_spike_guard_never_accepts_non_finite_and_round_trips` |
| PR #95, PR #87 | VACF/MSD/first-zero crash on short series | VACF of constant velocity equals <\|v\|^2>, MSD of straight motion is \|v\|^2 lag^2, first zero is None or inside the range | `test_vacf_msd_first_zero_handle_extreme_shapes` |
| PR #87 | bond exclusion wiring errors | hop matrix equals BFS; bad bonds rejected | `test_bond_hop_matrix_matches_bfs_and_rejects_bad_bonds` |
| PR #95, commit 3a34ab6 | wrapped context frames give fake jumps to the model | model output unchanged when context frames jump by whole box vectors | `test_model_predictions_ignore_whole_box_jumps_in_the_context` |

## Fixes without a property test (and why)

| Source | What was fixed | Why no property test |
|---|---|---|
| PR #1, PR #2 | test collection; cutoff discontinuity (envelope inside softmax) | needs real files, devices or services; left to the regression tests added with the fix |
| PR #55, PR #100, PR #89, #48 | stale docs, numbers and labels | docs only |
| PR #56, #49 | warn when INIT_SNAPSHOT is ignored on resume | notebook only |
| PR #60, #57 | Colab notebooks cloning deleted branches | covered by `tests/test_colab_branches.py` |
| #58, #59 | e3nn pin mismatch; checkpoint SHA-256 in CI | CI config, not a code rule |
| PR #78 | validation windows, position-only model | needs real files, devices or services; left to the regression tests added with the fix |
| PR #88 | CLI scripts, SLURM templates, packaging extras | scripts and packaging, not a numeric rule |
| PR #97 / #93, PR #98 / #94 | Studio API validation, standalone evaluation, packaging | needs real files, devices or services; left to the regression tests added with the fix |
| #103, #104 | position-velocity check, energy drift report | measurement and report work |

## Findings from the fuzzer

- `BatchedVerletSkinNeighborList.min_pair_distance_f64` must be called after `query_with_dist`
  on the same frame. This is the documented contract and `lab/surrogate_query.py` follows it.
  The test now follows it too. No code change.
- No new code bug was found at 50 or 200 cases per rule.

# spiral-selfcal
# (The previous CLAUDE.md guidelines apply, but adding project-specific context)

- Never implement or "fix" files marked STUB unless I explicitly ask.
- Before writing code, state the plan in 3–5 bullets and wait for confirmation on any change touching `physics/` or `recon/`.
- Prefer explaining over writing. When asked about the physics, give equations and references, not code.
- Every new function needs a test. Physics tests compare against analytical results.
- Never commit data, checkpoints, or secrets. Never push.
- **Do not show me code from `reference/ai-skeleton` unless I explicitly ask.** The reference branch exists as a comparison baseline only; all development happens on working branches.

## Development Rules
- Keep it minimal. No abstraction without a current use.
- Use SI units internally (s, T/m, 1/m). State units in every docstring.
- Document tensor shapes, e.g. `(n_coils, n_samples)`. Complex data uses `torch.complex64`.
- Ruff rules `E,F,I,UP,B,SIM,NPY`. Mypy `disallow_untyped_defs = true` for `src/`.
- If a test fails, verify it is an intentional xfail; if it's a regression in working code, fix it.

## STUB Files (learning modules — do not implement unless asked)
The following files are intentionally stubbed with `NotImplementedError("TODO(niklas), week N: <hint>")`. They contain signatures, type hints, and docstrings with shapes/units, but no implementation. The user will implement these as learning exercises.

- `src/selfcal/physics/operators.py` — week 2 (NUFFTOperator, create_operator)
- `src/selfcal/physics/trajectories.py` — week 2 (archimedean_spiral), week 3 (nominal_spiral, compute_zhao_weights)
- `src/selfcal/physics/coils.py` — week 2 (birdcage_coil_map, random_coil_phase), week 4 (estimate_coil_maps_from_acs)
- `src/selfcal/data/ixi.py` — week 3 (load_ixi_nifti, nifti_to_normalized_complex_slice, ixi_to_dataset_root)
- `src/selfcal/data/simulate.py` — week 3 (SpiralSimDataset.__init__, __len__, _phantom_image), week 4 (_apply_random_gradient, __getitem__)
- `src/selfcal/recon/unrolled.py` — week 5 (UnrolledRecon)
- `src/selfcal/train.py` — week 5 (train_one_epoch, train_loop)
- `src/selfcal/evaluate.py` — week 6 (evaluate_model)
- `src/selfcal/data/ismrmrd_io.py` — week 9 (ISMRMRDSliceReader, read_ismmrhd_slice)
- `src/selfcal/server/selfcal_mrd.py` — week 11 (SelfCalMRDServer, create_mrd_server)

Tests for these modules are marked `@pytest.mark.xfail(raises=NotImplementedError, strict=True)`.

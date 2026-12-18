# spiral-selfcal
# (The previous CLAUDE.md guidelines apply, but adding project-specific context)

- Never implement or "fix" files marked STUB unless I explicitly ask.
- Before writing code, state the plan in 3–5 bullets and wait for confirmation on any change touching `physics/` or `recon/`.
- Prefer explaining over writing. When asked about the physics, give equations and references, not code.
- Every new function needs a test. Physics tests compare against analytical results.
- Never commit data, checkpoints, or secrets. Never push.

## Development Rules
- Keep it minimal. No abstraction without a current use.
- Use SI units internally (s, T/m, 1/m). State units in every docstring.
- Document tensor shapes, e.g. `(n_coils, n_samples)`. Complex data uses `torch.complex64`.
- Ruff rules `E,F,I,UP,B,SIM,NPY`. Mypy `disallow_untyped_defs = true` for `src/`.
- If a test fails, verify it is an intentional xfail; if it's a regression in working code, fix it.

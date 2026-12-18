# Project skeleton initialized.

## Summary of Files
- **src/selfcal/**: Core package with physics, data, and reconstruction modules.
- **configs/**: Configuration YAML files for simulation and training.
- **tests/**: pytest suite with intentional xfails for STUB modules.
- **docker/**: Dockerfiles for deployment (standard and MRD server).
- **Makefile**: Automation for sync, lint, test, etc.
- **README.md**: Project info, status checklist, and quickstart instructions.
- **CLAUDE.md**: AI Assistant rules for future sessions.

## Next 5 Commands to Run
1. `uv sync` — (Already run) Ensure all dependencies are synchronized.
2. `make test` — Run the test suite to verify the project skeleton.
3. `uv run ruff check .` — Check code quality and formatting.
4. `uv run pre-commit install` — Install pre-commit hooks for future development.
5. `git init && git add . && git commit -m "chore: initial project skeleton"` — Initialize the repository (do not add a remote).

*(Note: tests currently show some xfails and import errors as expected for an empty skeleton; you can now begin implementing the scientific core.)*

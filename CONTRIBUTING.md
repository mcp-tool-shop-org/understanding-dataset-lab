# Contributing to understanding-dataset-lab

Contributions to `understanding-dataset-lab` (`udlab-gen`) are welcome. Keep changes focused, CPU-testable, and free of private seeds or sealed stores.

## Development Setup

Requirements:
- Python 3.15 or newer (`requires-python = ">=3.15"`)
- [`uv`](https://docs.astral.sh/uv/) for Python environment management
- Node.js 22+ (only if editing `site/` or running Atlas boundary checks)

```bash
git clone https://github.com/mcp-tool-shop-org/understanding-dataset-lab.git
cd understanding-dataset-lab
uv sync --frozen
```

## Linting, Testing, and Checks

Run the linter and CPU-only unit tests before opening a pull request:

```bash
uv run ruff check src tests fuzz scripts
uv run pytest -W error -m "not slow"
```

To run the full test suite (including slow Stage 5 pipeline and Gate 0 self-tests) and boundary checks:

```bash
uv run pytest -W error
npx --yes @dogfood-lab/atlas@1.28.0 check
```

To verify the CPU mock generator CLI end to end:

```bash
uv run udlab-gen --count 3 --out-dir artifacts/demo
uv run udlab-gen --probe-only artifacts/demo/sealed_store/keys.sealed.jsonl
```

If you add or reorganize directories or files, update `atlas/boundaries.yaml` if needed and regenerate the map:

```bash
npx --yes @dogfood-lab/atlas@1.28.0 map
npx --yes @dogfood-lab/atlas@1.28.0 check
```

## Privacy and Security Rules

- **Never commit secrets or sealed data:** Do not commit private sealing seeds, sealed stores, generation logs, run records, tokens, or local machine home paths.
- **No unpinned dependencies or telemetry:** Keep `uv.lock` and `site/package-lock.json` in sync; do not introduce network calls or telemetry into default CPU paths.
- **Report vulnerabilities privately:** See [SECURITY.md](SECURITY.md) for private disclosure channels and SLAs.

## Pull Request Process

1. Branch from `main` and keep changes scoped to a single concern.
2. Add or update tests in `tests/` for any bug fix or behavior change.
3. Ensure `ruff check`, `pytest -W error`, `atlas check`, and all GitHub Actions checks pass before requesting merge.

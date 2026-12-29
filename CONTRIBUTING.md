# Contributing to understanding-dataset-lab

Contributions to `understanding-dataset-lab` (`udlab-gen`) are welcome. Keep changes focused, CPU-testable, and free of private seeds or sealed stores.

## Development Setup

Requirements:
- Python 3.15 or newer (`requires-python = ">=3.15"`)
- [`uv`](https://docs.astral.sh/uv/) (pinned to `0.13.5` in CI) for Python environment management
- Node.js 22+ (for editing `site/` or running Atlas boundary checks)

```bash
git clone https://github.com/mcp-tool-shop-org/understanding-dataset-lab.git
cd understanding-dataset-lab
uv sync --frozen
```

For the Astro/Starlight landing and handbook site under `site/`:

```bash
cd site
npm ci
npm run build
```

## Linting, Testing, Audits, and Checks

Run the linter, dependency audits, site build, and CPU-only unit tests before opening a pull request (matching CI's parallel `checks` and `test` jobs):

```bash
uv run ruff check src tests fuzz scripts
uv export --frozen --no-emit-project --no-hashes -o /tmp/req.txt
uvx pip-audit -s osv --no-deps -r /tmp/req.txt
cd site && npm ci && npm audit --audit-level=high && npm run build && cd ..
npx --yes @dogfood-lab/atlas@1.28.0 check
uv run pytest -W error -m "not slow"
```

To run the full test suite (including slow Stage 5 pipeline and Gate 0 self-tests):

```bash
uv run pytest -W error -n auto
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

- **Never commit secrets or sealed data:** Do not commit private sealing seeds, sealed stores, generation logs, run records, tokens, `.env` files, keys/certificates, or local machine home paths.
- **No unpinned dependencies or telemetry:** Keep `uv.lock` and `site/package-lock.json` in sync; do not introduce network calls or telemetry into default CPU paths.
- **Workflow & security policies:**
  - Pin every GitHub Action in `.github/workflows/*.yml` to a 40-character commit SHA with a `# vX.Y.Z` comment, pin `astral-sh/setup-uv` to `version: "0.13.5"`, set `persist-credentials: false` on every `actions/checkout` step, and keep `fetch-depth: 0` on `test` so commit-range guard tests run.
  - Do not add a manual `.github/workflows/codeql.yml` — GitHub CodeQL Default Setup is already active (`actions`, `javascript-typescript`, `python`, `typescript`).
  - Do not raise `open-pull-requests-limit: 0` in `.github/dependabot.yml` (org OpenSSF Scorecard policy keeps Dependabot alerts active without automated PR churn; CI enforces `npm audit --audit-level=high` and `pip-audit -s osv`).
- **Report vulnerabilities privately:** See [SECURITY.md](SECURITY.md) for private disclosure channels and SLAs.

## Pull Request Process

1. Branch from `main` and keep changes scoped to a single concern.
2. Add or update tests in `tests/` for any bug fix or behavior change.
3. Ensure `ruff check`, `pip-audit`, `site/` `npm audit --audit-level=high && npm run build`, `atlas check`, `pytest -W error`, and all GitHub Actions checks pass before requesting merge.

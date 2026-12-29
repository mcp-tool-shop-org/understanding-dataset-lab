# Scorecard

**Repo:** understanding-dataset-lab
**Date:** 2026-12-29 (reconciled from 2026-11-04 baseline)
**Release:** v0.1.0 (prototype; version unchanged)
**Source:** `npx @mcptoolshop/shipcheck audit` against [SHIP_GATE.md](SHIP_GATE.md); exit 0, all hard gates pass.

| Gate | Checked | Skipped (with reason) | Unchecked |
|------|---------|-----------------------|-----------|
| A. Security baseline (hard) | 5 | 3 | 0 |
| B. Error handling (hard) | 3 | 4 | 0 |
| C. Operator docs (hard) | 4 | 3 | 0 |
| D. Shipping hygiene (hard) | 4 | 7 | 0 |
| E. Identity (soft) | 4 | 0 | 0 |
| Gate rules | 1 | 1 | 0 |
| **Total** | **21** | **18** | **0** |

Each skip names its reason in [SHIP_GATE.md](SHIP_GATE.md). Most skips cover surfaces udlab does not have (no npm
package, MCP server, desktop app, or operated service), `0.1.0` being a GitHub-only prototype release prior to PyPI
adoption, and the intentional org OpenSSF Scorecard policy keeping `open-pull-requests-limit: 0` in
`.github/dependabot.yml`.

## CI, site & release hardening update (2026-12-29, v0.1.0)

Hardening pass on `0.1.0` (version unchanged — Publisher cuts future releases):

- **Site dependencies & accessibility:** Added `domutils` (`^4.1.2`) and `postcss-selector-parser` (`^7.2.1`) overrides
  alongside `css-what` (`^8.1.0`) in `site/package.json` and refreshed `site/package-lock.json` (`0 vulnerabilities` at
  both `--audit-level=moderate` and `--audit-level=high`; clean `npm run build`). Scoped Starlight dark accent variables
  to `:root, :root[data-theme='dark']`, added WCAG 2.2 AA/AAA light-mode purple/violet tokens, set decorative
  `logo.alt: ''` in `site/astro.config.mjs`, and reconciled the handbook (`getting-started.md`, `reference.md`) with
  live `src/udlab_generator/cli.py` flags, defaults, environment variables, `--dry`/`--dry-run`, and `diagnose-paired`.
- **CI parallelization & hardening (`.github/workflows/ci.yml`):** Set top-level `permissions: {}`, added `site/**` to
  `push.paths`, pinned `astral-sh/setup-uv` `version: "0.13.5"`, enforced `persist-credentials: false` on every
  checkout, added `fetch-depth: 0` and `-rfEs` to `test` (un-skipping the two commit-range guard tests), split out a
  fast parallel `checks` job (`ruff check`, fail-closed `pip-audit -s osv`, `atlas@1.28.0 check`, `site/` `npm ci` +
  fail-closed `npm audit --audit-level=high` + `npm run build`), and isolated Codecov OIDC `id-token: write` into a
  dedicated downstream `codecov` job.
- **Pages & Release pipelines:** Hardened `.github/workflows/pages.yml` (`cancel-in-progress: false`, top-level
  `permissions: {}`, `persist-credentials: false`, explicit `10`/`5`-minute timeouts, npm caching, and pre-build
  fail-closed `npm audit --audit-level=high`). Added org-standard SHA-pinned `.github/workflows/release.yml`
  (`build -> stage-draft -> publish -> publish-release`) with tag verification, SHA-256 checksums, SLSA build
  provenance, keyless Cosign `.sigstore.json` bundles, OIDC Trusted Publishing to PyPI, and immutable GitHub Release
  sealing.
- **Repo hygiene & policy alignment:** Added `.env`, `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `*secret*.json`,
  `credentials*.json`, and `site/dist/` to `.gitignore` (`0` tracked files ignored). Reconciled `SECURITY.md`,
  `SHIP_GATE.md`, `SCORECARD.md`, and `CONTRIBUTING.md` with GitHub CodeQL Default Setup (`actions`,
  `javascript-typescript`, `python`, `typescript`) and intentional `.github/dependabot.yml` `open-pull-requests-limit: 0`.

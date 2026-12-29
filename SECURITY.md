# Security

## Reporting a Vulnerability

Report a vulnerability privately through [GitHub Security Advisories](https://github.com/mcp-tool-shop-org/understanding-dataset-lab/security/advisories/new) on this repository, or by email to
`64996768+mcp-tool-shop@users.noreply.github.com`. Please do not open a public issue for a security vulnerability.

We aim to acknowledge a report within 48 hours, assess its impact within 7 days, and ship a fix within 30 days.

Please also report, privately in the same way, anything in this repository or its history that would let someone
work out a sealed answer key: a private seed, a sealed store, or a held-out scenario.

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | Yes, as a prototype |

## Scope

`understanding-dataset-lab` (`udlab-gen`) is a local CLI that generates, writes, seals, verifies and probes test
scenarios. It is not a network server, does not listen on any public port, and collects no telemetry.

## Data and network

- **Reads:** its own prompt and legend files, and the files you point it at (`--probe-only`, `--verify-written`,
  `--recheck`).
- **Writes:** the output directory you give it (`--out-dir`).
- **Network:** with `--writer ollama` only, an Ollama server on loopback. Any endpoint other than plain
  `http://127.0.0.1:<port>` is refused before a request is sent. In GPU mode it starts and owns that server, and stops
  it if video memory goes over `--vram-halt-mib`. The Colab launcher in `scripts/colab/` is separate, and talks to Colab
  only when you run it.

## Threat model

- **A model's output trusted as an answer key.** Handled by design: keys come from the code's plan, are sealed with a
  private seed, and every rendering is checked by code against the plan before it counts.
- **A leaked seed or sealed store,** which would give the answers away. Sealed stores, private seeds, `.env` files,
  private keys/certificates, and credential JSON files are git-ignored, and the tests use synthetic seeds only.
- **A crafted input file.** Handled by validating it before use.

## Continuous Security & Release Integrity

- **Static analysis:** GitHub CodeQL Default Setup runs across `actions`, `javascript-typescript`, `python`, and
  `typescript` (no duplicate manual `codeql.yml` workflow), and `.github/workflows/scorecard.yml` publishes weekly
  OpenSSF Scorecard SARIF results.
- **Dependency auditing:** `.github/workflows/ci.yml` runs `pip-audit -s osv` against the frozen `uv.lock` export and
  fail-closed `npm audit --audit-level=high` (plus `npm run build`) on `site/`; `.github/workflows/pages.yml` also
  audits `site/` before deploy. Dependabot alerts stay active while `.github/dependabot.yml` retains
  `open-pull-requests-limit: 0` per org OpenSSF Scorecard policy.
- **Workflow isolation & signed releases:** CI jobs hold `contents: read` with `persist-credentials: false`, isolating
  Codecov OIDC `id-token: write` to a dedicated downstream job. Tagged releases (`v*`) via `.github/workflows/release.yml`
  stage SHA-256 checksums, SLSA build provenance attestations, and keyless Cosign (`.sigstore.json`) signatures onto a
  draft GitHub Release before OIDC Trusted Publishing to PyPI and sealing the immutable release.

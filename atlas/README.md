# understanding-dataset-lab: how it works

Mapped at 2026-12-29 from commit 4c8b5ef by Atlas 1.28.0.

## What this is

understanding-dataset-lab (a prototype) plans multi-party scenes in code, puts them into prose with a local writer model, checks every rendering against the plan, and seals the code-made answer keys with a private seed. (written by a person)

8 parts, mostly Python (27 files), CSS (2), TypeScript (2), shell (2), Astro (1) and JavaScript (1). Work enters through 5 doors; the busiest is ci, which reaches 5 parts. It publishes to PyPI. It deploys a site to GitHub Pages. People run udlab-gen.

## What changed since 2026-12-09 (56bbdad)

- ci's push trigger now also names `site/**` and no longer names `site/package*.json`.
- ci now also runs site/astro.config.mjs and site/src/.
- Release (.github/workflows/release.yml) is a new door. It starts when a tag matching `v*` is pushed. It checks src/udlab_generator/.
- pyproject.toml is now also read by .github/workflows/release.yml.
- 3 files added and 30 changed content, across 6 parts.

## What comes in

1. **ci.** On a pull request; on a push to main touching 11 paths; or by hand. Runs tests/, site/astro.config.mjs and site/src/; checks fuzz/, scripts/ and src/.
2. **Deploy site to GitHub Pages.** On a push to main touching 2 paths; or by hand. Runs site/astro.config.mjs and site/src/.
3. **Release.** When a tag matching `v*` is pushed. Checks src/udlab_generator/.
4. **OpenSSF Scorecard.** On a `branch_protection_rule` event; on a schedule (`7 3 * * 4`), Thursday at 03:07 UTC; or by hand. Runs no file this map can see.
5. **udlab-gen** (a command people run). Runs src/udlab_generator/cli.py.

## What happens through ci

1. The workflow runs site/astro.config.mjs and site/src/ in the site and tests/ in tests; it checks fuzz/ in fuzz, scripts/ in scripts and src/ in src.
2. It uploads coverage to Codecov.

## Who reads the results

ci writes nothing this map can see.

## The other doors

**Deploy site to GitHub Pages** runs site/astro.config.mjs and site/src/, and deploys the site.

**Release** checks src/udlab_generator/, publishes to PyPI, creates a GitHub release, and uploads release-assets/* and files named at run time to the release.

**OpenSSF Scorecard** runs no file this map can see and uploads a SARIF report to code scanning.

**udlab-gen** (a command people run) runs src/udlab_generator/cli.py.

## What breaks what

- **src** is imported by 1 part (fuzz), and by 1 more only from tests; it sits on the path of 3 doors.
- **the site** is imported by no other part and sits on the path of 2 doors.
- **fuzz** is imported only from tests, by 1 part (tests), and sits on the path of 1 door.
- **scripts** is imported only from tests, by 1 part (tests), and sits on the path of 1 door.

## What tends to change together

- **src/udlab_generator/render.py** and **tests/test_generator.py** changed together in 32 of 40 commits, and the tests part imports the src part.
- **src/udlab_generator/keys.py** and **src/udlab_generator/world.py** changed together in 6 of 9 commits, inside the src part.
- **src/udlab_generator/__init__.py** and **src/udlab_generator/render.py** changed together in 25 of 39 commits, inside the src part.
- **src/udlab_generator/__init__.py** and **tests/test_generator.py** changed together in 22 of 38 commits, and the tests part imports the src part.
- **src/udlab_generator/__init__.py** and **src/udlab_generator/cli.py** changed together in 16 of 30 commits, inside the src part.

Confidence is low: fewer than 25 source files reach 10 revisions in the window.

Window: 180 days; a pair counts from 3 shared commits, since 5 source files reach 10 revisions; the floor rises to 10 when 25 do.

## What no test touches

Every code part is imported by at least one test.

verify.sh runs in no workflow.

## Written but never read

No place this map can see is written, so none goes unread.

## Helpers that look duplicated

No two parts export a helper that looks alike.

## Generated, never hand-edited

Nothing in this repository writes to a tracked place this map can see.

## Hand-authored

People write .github/, prompts/, the repository root and site/. Nothing in this repository writes to them.

## Where to start

src/udlab_generator/cli.py → src/udlab_generator/render.py → src/udlab_generator/world.py → src/udlab_generator/keys.py → src/udlab_generator/errors.py

Read those in order to follow one run of udlab-gen end to end. This path follows udlab-gen (a command people run) from its entry, since ci runs only tests, scripts that import no code here and checks.

Beside the path, src/udlab_generator/cli.py also calls src/udlab_generator/stage5_pipeline.py and src/udlab_generator/sealing.py.

## What this map cannot see

- 7 reads use paths built at run time and are not named here.
- 26 writes and 59 reads go to a path their caller passes, not to this repository.
- 5 reads go to the directory the command is run in, not to this repository.
- Statistics confidence is low: fewer than 25 source files reach 10 revisions in the window.

Regenerate with `npx --yes @dogfood-lab/atlas map`.

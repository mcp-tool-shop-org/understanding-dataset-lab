---
title: Getting started
description: Install udlab and run the whole pipeline on a CPU, with no model and no GPU.
sidebar:
  order: 1
---

## What you need

- [uv](https://docs.astral.sh/uv/). It installs Python 3.15 for you if you don't have it.
- Git.

The default writer is a **CPU mock**: a template writer that needs no model. Everything below runs on any machine.

## Run it

```bash
git clone https://github.com/mcp-tool-shop-org/understanding-dataset-lab
cd understanding-dataset-lab
uv run udlab-gen --count 3 --out-dir artifacts/demo
```

That does three things:
- it plans three scenes and writes them with the mock;
- it seals each scene's key with a fresh private seed;
- it prints a JSON summary.

Git ignores the output folder (`artifacts/`):

```
artifacts/demo/
  part_public/        the public part: items.jsonl and part.json
  sealed_store/       the keys and responses, sealed with the private seed
  build_summary.json
  checkpoint.json
  generations.jsonl
```

## Probe it

```bash
uv run udlab-gen --probe-only artifacts/demo/sealed_store/keys.sealed.jsonl
```

The shortcut probe tests whether surface features of the scenes give the answers away. If they did, a model could
score well without tracking the people.

## Test it

```bash
uv run pytest -n auto
```

The test suite uses synthetic seeds and invented scenes only (772 tests). The full suite is long, so `-n auto` runs it
in parallel; pass `-m "not slow"` for the fast subset.

## Using the real writer

`--writer ollama` uses the pinned writer model, `qwen3.6:35b`, through a local Ollama server (default builds always run
the writer pass, so `--write` is not needed). That needs a GPU, a GPU grant ID (`--grant-id` or `UDLAB_GPU_GRANT_ID`),
and the options that size each prompt exactly (`--llama-tokenize` and `--writer-gguf`, or `UDLAB_LLAMA_TOKENIZE` and
`UDLAB_WRITER_GGUF`). udlab starts and owns the server itself. See the [command reference](../reference/).

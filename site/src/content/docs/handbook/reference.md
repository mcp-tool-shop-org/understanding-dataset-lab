---
title: Command reference
description: Every udlab-gen mode, option, default, and environment variable, grouped by what it does.
sidebar:
  order: 4
---

`udlab-gen` is the only command (prototype `0.1.0`). `uv run udlab-gen --help` prints the full list; this page groups
every option, default, positional alias, and environment variable.

## Generate and seal

| Option | Default | What it does |
|---|---|---|
| `--count N` | `300` | Number of scenarios to generate. |
| `--seed N` | `20261030` | Base deterministic generation seed. |
| `--private-seed HEX` | *(auto)* | Optional 256-bit hex private shuffle seed. If omitted, reads `UDLAB_PRIVATE_SEED`, or generates a fresh `secrets.token_hex(32)`. |
| `--out-dir DIR` | `artifacts/r1_300` | Output directory containing `part_public/` and `sealed_store/`. |

## Write (put scenes into prose)

Default builds always run the writer pass (`--writer mock` by default; pass `--writer ollama` for the real writer).
`--write` is kept only as a legacy compatibility flag and is not required.

| Option | Default | What it does |
|---|---|---|
| `--writer {mock,ollama}` | `mock` | Writer adapter: `mock` (CPU template) or `ollama` (pinned `qwen3.6:35b`). |
| `--num-predict N` | `4096` (`5120` with `--think`) | Total `num_predict` token budget per writer call. |
| `--max-num-ctx N` | `9216` | Maximum allowed `num_ctx` for writer calls (default and hard cap: `9216`). |
| `--think` / `--no-think` | `--no-think` | Enable or disable thinking mode for the writer pass (`think=False` by default). |
| `--max-retries N` | `0` | Number of repair retries per refused rendering. |
| `--retry-form {single_turn,multi_turn}` | `single_turn` | Repair retry prompt form. |
| `--multi-turn-retries` | off | Explicitly opt into multi-turn repair retries that include the refused draft. |
| `--short-circuit-dead-scenarios` / `--no-short-circuit-dead-scenarios` | off | Stop rendering a scenario as soon as one rendering fails all attempts (default: continue writing and checking the other rendering). |
| `--presence-penalty FLOAT` | *(unset)* | Optional `presence_penalty` passed in Ollama request options (omitted when not set). |
| `--vram-halt-mib N` | `26000` | VRAM ceiling in MiB above which the owned Ollama server PID tree is killed. |
| `--server-port N` | *(auto)* | Pin the port for the owned Ollama server (reused across every phase in `--stage5`). |
| `--llama-tokenize PATH` | *(env)* | Path to `llama.cpp`'s `llama-tokenize` executable (or env `UDLAB_LLAMA_TOKENIZE`). Required with `--writer-gguf` for `--writer ollama`. |
| `--writer-gguf PATH` | *(env)* | Path to the pinned writer GGUF blob (`sha256-<model_layer_digest>` in the Ollama blobs dir, or env `UDLAB_WRITER_GGUF`). Required for `--writer ollama`. |
| `--grant-id ID` | *(env)* | Publisher GPU grant ID required when running live `--writer ollama` (or env `UDLAB_GPU_GRANT_ID`). |
| `--resume` | off | Resume an interrupted writer build from the verified per-scenario sealed checkpoint. |

## Check and verify

| Option | What it does |
|---|---|
| `--probe-only FILE` | Run the shortcut probe directly on an existing sealed JSONL file and exit. |
| `--verify-written DIR` | Post-write verification: independent B2 re-derivation, all recounts, prose checks, and `--probe-only`. |
| `--recheck DIR` | Offline recheck: re-run every prose check on saved texts in `DIR`, with no model and no GPU. |

## Stage and paired options

| Option | Default | What it does |
|---|---|---|
| `--stage5` | off | Run the Stage 5 hybrid pipeline (`B -> rewrite-input rung -> swap & rewrite -> S >= B` check, keeping one owned Ollama server across phases, guarding both endpoints against partial GPU offload with owner attribution, and unloading only the run's own model on `127.0.0.1:11434` at the end while leaving foreign models untouched) and write `stage5_run_record.json` (with `model_endpoint`, `step_timings`, and `default_endpoint_end` recording `unloaded_models`, `foreign_models`, `own_models_absent`, and `foreign_models_present`). |
| `--dry`, `--dry-run` | off | Build worlds and the plan and print counts / context checks without constructing a writer or writing files (used with `--stage5` to print counts and per-20-event stream block balance). |
| `--stage5-seed-bank FILE` | *(unset)* | Optional JSON list of scenario seeds for `--stage5` (alias for `--paired-seed-bank` under `--stage5`). |
| `--stage5-plan-seed N`, `--stage5-rung-seed N` | *(random)* | Explicit replay/test seeds for `--stage5` (otherwise drawn via `secrets.randbelow(2**63)`). |
| `--stage5-redo-b [RENDERING ...]` | *(unset)* | Re-run B on `--resume` for `--stage5` (all renderings if no argument is given, or specific `scen_XXXX[:r]` rendering(s)), resetting downstream fields. |
| `--stage5-redo-rung` | off | Reset and re-run the Stage 5 rewrite-input rung on `--resume` (reusing `rung_seed`). |
| `--stage5-s-code` | off | Run the Stage 5 S-code fallback (`swap_all_say` instead of `rewrite_all_say`). |
| `--goal-mode {copy,splice}` | `copy` | Writer goal mode: `copy` or `splice` (`[[GOAL:<agent>]]` tokens expanded before checks). |
| `--constraint-layout {line,table}` | `line` | Writer prompt Paragraph 2 event-order constraint layout (`line` or `table`). |
| `--accepted-forms-line {off,on}` | `off` | Append four accepted-forms lines (`say`, `move`, occluded `see`, actor phrase) to the writer prompt. |
| `--checker-profile {c,d}` | `c` | Checker profile: `c` (Stage 2 rule surface + Corrections 1–3) or `d` (Profile C + Widenings M2, M3, V2, P1). |
| `--shape-plan {off,assigned,wildcard}` | `off` | Stage 4 shape-plan mode. |
| `--shape-plan-seed N` | *(unset)* | Optional deterministic seed for Stage 4 shape-plan assignment (defaults to bank/base seed). |
| `--paired-seed-bank FILE` | *(unset)* | Run attempt-0 only (`max_retries=0`) on a fixed JSON list of scenario seeds. |
| `--paired-compare RUN_A RUN_B` | *(unset)* | Pair two `--paired-seed-bank` outputs by `(scenario_seed, rendering_index)` and report McNemar stats. |
| `--paired-out FILE` | *(unset)* | Optional output JSON path for `--paired-seed-bank`, `--paired-compare`, or `--diagnose-paired`. |
| `--diagnose-paired FILE` | *(unset)* | Run the diagnostic alignment pass offline over a sealed paired run (CPU only, no model). Also available as the positional alias `udlab-gen diagnose-paired FILE`. |

## Environment variables

| Variable | Equivalent flag | Purpose |
|---|---|---|
| `UDLAB_PRIVATE_SEED` | `--private-seed` | 256-bit hex private shuffle/sealing seed when `--private-seed` is omitted. |
| `UDLAB_GPU_GRANT_ID` | `--grant-id` | Publisher GPU grant ID required for live `--writer ollama` runs. |
| `UDLAB_LLAMA_TOKENIZE` | `--llama-tokenize` | Path to `llama.cpp`'s `llama-tokenize` binary for exact prompt token counting. |
| `UDLAB_WRITER_GGUF` | `--writer-gguf` | Path to the pinned writer GGUF blob (`sha256-<model_layer_digest>`). |
| `OLLAMA_MODELS` | *(owned server)* | Optional Ollama models directory forwarded to the owned local Ollama server. |

## Exit codes

- **0:** done.
- **1:** a refusal (a prose check, sealing check, or safety guard failed).
- **2:** a usage error.
- **70:** an internal error, printed as `error: INTERNAL: …` with a hint and no traceback.

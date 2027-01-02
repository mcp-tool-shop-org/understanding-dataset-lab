#!/usr/bin/env bash
# Per-window Google Colab launcher for the understanding-dataset-lab scenario writer.
# Follows the colab skill: shared open lock, reconciler lock file convention,
# trap-guaranteed session stop on every exit path, neighbour-session preservation,
# token scrubbing, strict result tar allow-list, dual rig/VM wall caps, and
# Publisher outcome.draft.json output.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MODE="${UDLAB_MODE:-gpu}"
RESUME_FLAG=0
DRY_FLAG="${UDLAB_DRY:-0}"
SESSION_SMOKE_FLAG=0
CUSTOM_GRANT_ID="${UDLAB_GRANT_ID:-}"
CUSTOM_MAX_RATE="${UDLAB_MAX_RATE:-}"
CUSTOM_SHAPE="${UDLAB_SHAPE:-}"
OUT_DIR="${UDLAB_OUT_DIR:-}"
RUN_ID="${UDLAB_RUN_ID:-writer-$(date -u +%Y%m%dT%H%M%SZ)}"

usage() {
  cat <<'EOF'
Usage: scripts/colab/launch.sh [--stub] [--session-smoke] [--dry|--dry-run] [--resume] [--grant-id ID] [--max-rate RATE] [--shape standard|high-mem] [--out-dir DIR] [--run-id ID]

Options:
  --stub                  Run the CPU stub rung (CPU, wall 7200s, cap 0.16, --writer mock)
  --session-smoke         Run the first-rung CPU session smoke test only (no upload, no pull)
  --dry, --dry-run        Print every CLI command line with real values in order and exit
  --resume                Resume from an existing checkpoint in --out-dir
  --grant-id ID           Grant ID for GPU writer runs (or set UDLAB_GRANT_ID)
  --max-rate RATE         Maximum allowed live compute-units/hr rate for GPU runs (or set UDLAB_MAX_RATE; required on GPU)
  --shape SHAPE           Colab runtime shape: standard or high-mem (or set UDLAB_SHAPE; required on GPU)
  --out-dir DIR           Rig output directory for logs, result.tar.gz, and outcome.draft.json
  --run-id ID             Window identifier recorded in outcome.draft.json (session is udlab-<run-id>)
EOF
}

require_opt_arg() {
  if [[ "$2" -lt 2 ]]; then
    echo "Option '$1' requires an argument." >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stub)
      MODE="stub"
      shift
      ;;
    --session-smoke)
      SESSION_SMOKE_FLAG=1
      MODE="stub"
      shift
      ;;
    --dry|--dry-run)
      DRY_FLAG=1
      shift
      ;;
    --resume)
      RESUME_FLAG=1
      shift
      ;;
    --grant-id)
      require_opt_arg "$1" "$#"
      CUSTOM_GRANT_ID="$2"
      shift 2
      ;;
    --max-rate)
      require_opt_arg "$1" "$#"
      CUSTOM_MAX_RATE="$2"
      shift 2
      ;;
    --shape)
      require_opt_arg "$1" "$#"
      CUSTOM_SHAPE="$2"
      shift 2
      ;;
    --out-dir)
      require_opt_arg "$1" "$#"
      OUT_DIR="$2"
      shift 2
      ;;
    --run-id)
      require_opt_arg "$1" "$#"
      RUN_ID="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$MODE" == "stub" ]] && [[ -n "$CUSTOM_SHAPE" ]] && [[ "$CUSTOM_SHAPE" != "standard" ]]; then
  echo "SHAPE_NOT_FOR_CPU: --shape '$CUSTOM_SHAPE' is not supported in CPU/stub mode" >&2
  exit 2
fi

# --- Mode-specific configuration (stub vs GPU diff block) ---
if [[ "$MODE" == "stub" ]]; then
  CARD="CPU"
  SHAPE="standard"
  COLAB_NEW_FLAGS=()
  WALL_SECONDS="${UDLAB_WALL_SECONDS:-7200}"
  MAX_RATE_UNITS_PER_HOUR="${CUSTOM_MAX_RATE:-0.08}"
  CAP_UNITS="${UDLAB_CAP_UNITS:-0.16}"
  WRITER="mock"
  GRANT_ID="${CUSTOM_GRANT_ID:-cpu-stub-none-no-gpu}"
  VRAM_HALT_MIB="${UDLAB_VRAM_HALT_MIB:-0}"
else
  CARD="A100"
  SHAPE="${CUSTOM_SHAPE:?SHAPE_REQUIRED: GPU mode requires --shape standard|high-mem or UDLAB_SHAPE}"
  COLAB_NEW_FLAGS=(--gpu A100)
  WALL_SECONDS="${UDLAB_WALL_SECONDS:-5400}"
  MAX_RATE_UNITS_PER_HOUR="${CUSTOM_MAX_RATE:?MAX_RATE_REQUIRED: GPU mode requires --max-rate or UDLAB_MAX_RATE}"
  CAP_UNITS="${UDLAB_CAP_UNITS:-}"
  WRITER="ollama"
  GRANT_ID="${CUSTOM_GRANT_ID:?GPU mode requires --grant-id or UDLAB_GRANT_ID}"
  VRAM_HALT_MIB="${UDLAB_VRAM_HALT_MIB:-26000}"
fi

case "$SHAPE" in
  standard)
    EXPECTED_SESSION_SHAPE="Standard"
    ;;
  high-mem)
    EXPECTED_SESSION_SHAPE="High-RAM"
    if [[ "$MODE" != "stub" ]]; then
      COLAB_NEW_FLAGS=(--gpu A100 --high-mem)
    fi
    ;;
  *)
    echo "SHAPE_INVALID: --shape must be 'standard' or 'high-mem', got '$SHAPE'" >&2
    exit 2
    ;;
esac

COUNT="${UDLAB_COUNT:-3}"
SEED="${UDLAB_SEED:-5}"
OPEN_LOCK="${UDLAB_OPEN_LOCK:-/tmp/colab-window-open.lock}"
LOCK_DIR="${COLAB_LOCK_DIR:-/tmp/colab-locks}"
RECONCILE_SH="${COLAB_RECONCILE_SH:-}"
MAIN=$$
PYTHON_BIN="${UDLAB_PYTHON:-python3}"
COLAB_KILL_GRACE_SECONDS="${UDLAB_COLAB_KILL_GRACE_SECONDS:-15}"
NEW_TIMEOUT_SECONDS="${UDLAB_NEW_TIMEOUT_SECONDS:-180}"
SESSIONS_TIMEOUT_SECONDS="${UDLAB_SESSIONS_TIMEOUT_SECONDS:-60}"
USAGE_TIMEOUT_SECONDS="${UDLAB_USAGE_TIMEOUT_SECONDS:-60}"
STOP_TIMEOUT_SECONDS="${UDLAB_STOP_TIMEOUT_SECONDS:-90}"
GATE_TIMEOUT_SECONDS="${UDLAB_GATE_TIMEOUT_SECONDS:-180}"
UPLOAD_TIMEOUT_SECONDS="${UDLAB_UPLOAD_TIMEOUT_SECONDS:-600}"
DOWNLOAD_TIMEOUT_SECONDS="${UDLAB_DOWNLOAD_TIMEOUT_SECONDS:-300}"
GPU_RATE_FLOOR="${UDLAB_GPU_RATE_FLOOR:-1.00}"
RATE_STABLE_TOLERANCE="${UDLAB_RATE_STABLE_TOLERANCE:-0.05}"
RATE_POLL_MAX_READS="${UDLAB_RATE_POLL_MAX_READS:-6}"
RATE_POLL_SLEEP_SECONDS="${UDLAB_RATE_POLL_SLEEP_SECONDS:-1}"

if ! [[ "$RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "INVALID_RUN_ID: --run-id must match ^[A-Za-z0-9][A-Za-z0-9._-]*$, got '$RUN_ID'" >&2
  exit 2
fi
if ! [[ "$GRANT_ID" =~ ^[A-Za-z0-9._:@/-]+$ ]]; then
  echo "INVALID_GRANT_ID: --grant-id contains invalid characters" >&2
  exit 2
fi
for _int_pair in \
  "UDLAB_COUNT:$COUNT" \
  "UDLAB_SEED:$SEED" \
  "UDLAB_WALL_SECONDS:$WALL_SECONDS" \
  "UDLAB_VRAM_HALT_MIB:$VRAM_HALT_MIB" \
  "UDLAB_COLAB_KILL_GRACE_SECONDS:$COLAB_KILL_GRACE_SECONDS" \
  "UDLAB_NEW_TIMEOUT_SECONDS:$NEW_TIMEOUT_SECONDS" \
  "UDLAB_SESSIONS_TIMEOUT_SECONDS:$SESSIONS_TIMEOUT_SECONDS" \
  "UDLAB_USAGE_TIMEOUT_SECONDS:$USAGE_TIMEOUT_SECONDS" \
  "UDLAB_STOP_TIMEOUT_SECONDS:$STOP_TIMEOUT_SECONDS" \
  "UDLAB_GATE_TIMEOUT_SECONDS:$GATE_TIMEOUT_SECONDS" \
  "UDLAB_UPLOAD_TIMEOUT_SECONDS:$UPLOAD_TIMEOUT_SECONDS" \
  "UDLAB_DOWNLOAD_TIMEOUT_SECONDS:$DOWNLOAD_TIMEOUT_SECONDS" \
  "UDLAB_RATE_POLL_MAX_READS:$RATE_POLL_MAX_READS"; do
  _int_name="${_int_pair%%:*}"
  _int_val="${_int_pair#*:}"
  if ! [[ "$_int_val" =~ ^[0-9]+$ ]]; then
    echo "INVALID_INTEGER_CONFIG: $_int_name must be a non-negative integer, got '$_int_val'" >&2
    exit 2
  fi
done
if ! "$PYTHON_BIN" -c 'import math, sys; v = float(sys.argv[1]); sys.exit(0 if (math.isfinite(v) and v > 0.0) else 1)' "$MAX_RATE_UNITS_PER_HOUR" 2>/dev/null; then
  echo "MAX_RATE_INVALID: --max-rate must be a positive finite number, got '$MAX_RATE_UNITS_PER_HOUR'" >&2
  exit 2
fi
RATE_UNITS_PER_HOUR="$MAX_RATE_UNITS_PER_HOUR"

# --- Ordered timeout hierarchy derived from WALL_SECONDS in one place ---
# Order: VM_WALL_SECONDS < EXEC_TIMEOUT_SECONDS < WATCHDOG_SLEEP_SECONDS < RIG_TIMEOUT
#   1. WATCHDOG_SLEEP_SECONDS = WALL_SECONDS - FETCH_MARGIN (margin 180s before WALL_SECONDS for fetch + stop)
#   2. EXEC_TIMEOUT_SECONDS   = WATCHDOG_SLEEP_SECONDS - EXEC_MARGIN (margin 60s before rig watchdog)
#   3. VM_WALL_SECONDS        = EXEC_TIMEOUT_SECONDS - VM_SELF_STOP_MARGIN (margin 60s before colab exec --timeout)
#   4. RIG_TIMEOUT            = WALL_SECONDS + RIG_GRACE_SECONDS (margin 185s after rig watchdog / 5s after WALL_SECONDS)
FETCH_MARGIN="${UDLAB_FETCH_MARGIN_SECONDS:-180}"
EXEC_MARGIN="${UDLAB_EXEC_MARGIN_SECONDS:-60}"
VM_SELF_STOP_MARGIN="${UDLAB_VM_SELF_STOP_MARGIN_SECONDS:-60}"
RIG_GRACE_SECONDS="${UDLAB_RIG_GRACE_SECONDS:-5}"
WATCHDOG_FETCH_TIMEOUT="${UDLAB_WATCHDOG_FETCH_TIMEOUT_SECONDS:-$(( FETCH_MARGIN > 10 ? FETCH_MARGIN - 5 : (FETCH_MARGIN > 0 ? FETCH_MARGIN : 1) ))}"

if [[ "$WALL_SECONDS" -gt "$FETCH_MARGIN" ]]; then
  WATCHDOG_SLEEP_SECONDS=$(( WALL_SECONDS - FETCH_MARGIN ))
else
  WATCHDOG_SLEEP_SECONDS=1
fi
if [[ "$WATCHDOG_SLEEP_SECONDS" -gt "$EXEC_MARGIN" ]]; then
  EXEC_TIMEOUT_SECONDS=$(( WATCHDOG_SLEEP_SECONDS - EXEC_MARGIN ))
else
  EXEC_TIMEOUT_SECONDS=$(( WATCHDOG_SLEEP_SECONDS > 1 ? WATCHDOG_SLEEP_SECONDS - 1 : 1 ))
fi
if [[ "$EXEC_TIMEOUT_SECONDS" -gt "$VM_SELF_STOP_MARGIN" ]]; then
  VM_WALL_SECONDS=$(( EXEC_TIMEOUT_SECONDS - VM_SELF_STOP_MARGIN ))
else
  VM_WALL_SECONDS=$(( EXEC_TIMEOUT_SECONDS > 1 ? EXEC_TIMEOUT_SECONDS - 1 : 1 ))
fi
RIG_TIMEOUT=$(( WALL_SECONDS + RIG_GRACE_SECONDS ))
if [[ "$RIG_TIMEOUT" -le "$WATCHDOG_SLEEP_SECONDS" ]]; then
  RIG_TIMEOUT=$(( WATCHDOG_SLEEP_SECONDS + 1 ))
fi

if [[ "$RUN_ID" == udlab-* ]]; then
  SESSION_NAME="$RUN_ID"
else
  SESSION_NAME="udlab-$RUN_ID"
fi

if [[ -z "${UDLAB_CAP_UNITS:-}" ]]; then
  CAP_UNITS="$("$PYTHON_BIN" -c "import sys; w=float(sys.argv[1]); r=float(sys.argv[2]); print(f'{round(w * r / 3600.0, 4):g}')" "$WALL_SECONDS" "$RATE_UNITS_PER_HOUR")"
fi

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$REPO_ROOT/runs/$RUN_ID"
fi

if [[ "$OUT_DIR" == *"/content/drive"* ]] || [[ "$OUT_DIR" == *"/gdrive"* ]]; then
  echo "FORBIDDEN_STORAGE_PATH: Google Drive paths are forbidden: $OUT_DIR" >&2
  exit 2
fi

scrub_stream() {
  sed -E \
    -e 's/colab-runtime-proxy-token=[^ "'"'"'&;,)\]}]+/colab-runtime-proxy-token=[REDACTED]/g' \
    -e 's/([Bb][Ee][Aa][Rr][Ee][Rr][[:space:]]+)[A-Za-z0-9._~+\/=-]+/\1[REDACTED]/g' \
    -e 's/([Aa][Cc][Cc][Ee][Ss][Ss]_[Tt][Oo][Kk][Ee][Nn]|[Rr][Ee][Ff][Rr][Ee][Ss][Hh]_[Tt][Oo][Kk][Ee][Nn]|[Ii][Dd]_[Tt][Oo][Kk][Ee][Nn]|[Aa][Pp][Ii][_-]?[Kk][Ee][Yy]|[Cc][Ll][Ii][Ee][Nn][Tt]_[Ss][Ee][Cc][Rr][Ee][Tt])(["'"'"']?[[:space:]]*[:=][[:space:]]*["'"'"']?)[^ "'"'"'&,;}\\]+/\1\2[REDACTED]/g' \
    -e 's/ya29\.[A-Za-z0-9._-]+/[REDACTED_OAUTH_TOKEN]/g' \
    -e 's/1\/\/[A-Za-z0-9._-]+/[REDACTED_OAUTH_TOKEN]/g' \
    -e 's/eyJ[A-Za-z0-9_-]{5,}\.eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}/[REDACTED_JWT]/g' \
    -e 's/\bhf_(home|cache|low|match)\b/__UDLAB_HF_SAFE_\1__/g' \
    -e 's/\bhf_[A-Za-z0-9]{6,}\b/hf_[REDACTED]/g' \
    -e 's/__UDLAB_HF_SAFE_(home|cache|low|match)__/hf_\1/g' \
    -e 's/(^|[^A-Za-z0-9_])(gh[pousr]_|github_pat_)[A-Za-z0-9_]{16,}/\1\2[REDACTED]/g' \
    -e 's/\brpa_[A-Za-z0-9]{10,}\b/rpa_[REDACTED]/g' \
    -e 's/\bAKIA[0-9A-Z]{16}\b/[REDACTED_AWS_KEY]/g' \
    -e 's/(HF_TOKEN(_[A-Za-z0-9_]+)?|HUGGING_FACE_HUB_TOKEN|(GITHUB|GH)_TOKEN|GH_ENTERPRISE_TOKEN|GITHUB_PAT|OPENAI_API_KEY|ANTHROPIC_API_KEY|GOOGLE_API_KEY|GEMINI_API_KEY|RUNPOD_API_KEY|UDLAB_PRIVATE_SEED)=[^ "'"'"'&;]+/\1=[REDACTED]/g'
}

if [[ "$DRY_FLAG" == "1" ]]; then
  if [[ "$SESSION_SMOKE_FLAG" -eq 1 ]]; then
    printf 'colab sessions\n'
    printf 'colab new -s %s\n' "$SESSION_NAME"
    printf 'colab sessions\n'
    printf 'colab stop -s %s\n' "$SESSION_NAME"
    printf 'colab sessions\n'
    exit 0
  fi

  DRY_STAGE_DIR="${OUT_DIR}/stage"
  DRY_REPO_TAR="${DRY_STAGE_DIR}/repo_bundle.tar.gz"
  DRY_PROMPTS_TAR="${DRY_STAGE_DIR}/exact_ctx_prompts.tar.gz"
  DRY_RESUME_TAR="${DRY_STAGE_DIR}/resume_state.tar.gz"
  DRY_NEW_OPTS=""
  if [[ "${#COLAB_NEW_FLAGS[@]}" -gt 0 ]]; then
    DRY_NEW_OPTS=" ${COLAB_NEW_FLAGS[*]}"
  fi
  DRY_RESUME_VAL=0
  if [[ "$RESUME_FLAG" -eq 1 ]] || [[ -f "$OUT_DIR/checkpoint.json" ]]; then
    DRY_RESUME_VAL=1
  fi
  DRY_ENV_STR="--env UDLAB_STEP=run --env UDLAB_MODE=${MODE} --env UDLAB_WRITER=${WRITER} --env UDLAB_COUNT=${COUNT} --env UDLAB_SEED=${SEED} --env UDLAB_GRANT_ID=${GRANT_ID} --env UDLAB_VRAM_HALT_MIB=${VRAM_HALT_MIB} --env UDLAB_WALL_SECONDS=${VM_WALL_SECONDS} --env UDLAB_REPO_DIR=/content/udlab --env UDLAB_REPO_TAR=/content/repo_bundle.tar.gz --env UDLAB_PROMPTS_DIR=/content/udlab_prompts --env UDLAB_PROMPTS_TAR=/content/exact_ctx_prompts.tar.gz --env UDLAB_RUN_DIR=/content/udlab_run --env UDLAB_RESULT_TAR=/content/result.tar.gz --env UDLAB_STATUS_FILE=/content/vm_status.json --env UDLAB_RESUME=${DRY_RESUME_VAL}"
  if [[ "$DRY_RESUME_VAL" -eq 1 ]] && [[ -f "$OUT_DIR/checkpoint.json" ]]; then
    DRY_ENV_STR="${DRY_ENV_STR} --env UDLAB_RESUME_TAR=/content/resume_state.tar.gz"
  fi
  if [[ "${VM_DRYRUN:-0}" == "1" ]]; then
    DRY_ENV_STR="${DRY_ENV_STR} --env VM_DRYRUN=1"
  fi

  {
    printf 'colab sessions\n'
    if [[ "$MODE" != "stub" ]]; then
      printf 'colab usage\n'
    fi
    printf 'colab new%s -s %s\n' "$DRY_NEW_OPTS" "$SESSION_NAME"
    if [[ "$MODE" != "stub" ]]; then
      printf 'colab sessions\n'
      printf 'colab usage\n'
    fi
    printf 'colab exec -s %s --env UDLAB_STEP=gate -f %s --timeout=%s\n' "$SESSION_NAME" "$SCRIPT_DIR/vm_udlab.py" "$GATE_TIMEOUT_SECONDS"
    printf 'colab upload -s %s %s /content/repo_bundle.tar.gz\n' "$SESSION_NAME" "$DRY_REPO_TAR"
    printf 'colab upload -s %s %s /content/exact_ctx_prompts.tar.gz\n' "$SESSION_NAME" "$DRY_PROMPTS_TAR"
    if [[ "$DRY_RESUME_VAL" -eq 1 ]] && [[ -f "$OUT_DIR/checkpoint.json" ]]; then
      printf 'colab upload -s %s %s /content/resume_state.tar.gz\n' "$SESSION_NAME" "$DRY_RESUME_TAR"
    fi
    printf 'colab exec -s %s %s -f %s --timeout=%s\n' "$SESSION_NAME" "$DRY_ENV_STR" "$SCRIPT_DIR/vm_udlab.py" "$EXEC_TIMEOUT_SECONDS"
    printf 'colab download -s %s /content/result.tar.gz %s/result.tar.gz\n' "$SESSION_NAME" "$OUT_DIR"
    printf 'colab download -s %s /content/vm_status.json %s/vm_status.json\n' "$SESSION_NAME" "$OUT_DIR"
    printf 'colab download -s %s /content/udlab_run/vm_receipt.json %s/vm_receipt.json\n' "$SESSION_NAME" "$OUT_DIR"
    printf 'colab stop -s %s\n' "$SESSION_NAME"
  } | scrub_stream
  exit 0
fi

mkdir -p "$OUT_DIR"
CLI_LOG="$OUT_DIR/colab-cli.log"
OUTCOME_FILE="$OUT_DIR/outcome.draft.json"
FETCH_CLAIM_DIR="$OUT_DIR/.rig_fetch_claim"
FETCH_DONE_MARKER="$OUT_DIR/.rig_fetched"
DEADLINE_MARKER="$OUT_DIR/.rig_deadline_exceeded"
touch "$CLI_LOG"

log_msg() {
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | scrub_stream | tee -a "$CLI_LOG"
}

colab_timeout_for_verb() {
  case "${1:-}" in
    new) printf '%s\n' "$NEW_TIMEOUT_SECONDS" ;;
    sessions) printf '%s\n' "$SESSIONS_TIMEOUT_SECONDS" ;;
    usage) printf '%s\n' "$USAGE_TIMEOUT_SECONDS" ;;
    upload) printf '%s\n' "$UPLOAD_TIMEOUT_SECONDS" ;;
    download) printf '%s\n' "$DOWNLOAD_TIMEOUT_SECONDS" ;;
    stop) printf '%s\n' "$STOP_TIMEOUT_SECONDS" ;;
    exec) printf '%s\n' "${EXEC_TIMEOUT_SECONDS:-$GATE_TIMEOUT_SECONDS}" ;;
    *) printf '%s\n' "$SESSIONS_TIMEOUT_SECONDS" ;;
  esac
}

colab_rc_is_timeout() {
  local rc="${1:-0}"
  [[ "$rc" -eq 124 || "$rc" -eq 137 ]]
}

run_colab() {
  local verb="${1:-}" verb_timeout out err_file err rc=0
  verb_timeout="$(colab_timeout_for_verb "$verb")"
  err_file="$(mktemp)"
  out="$(timeout --signal=TERM --kill-after="$COLAB_KILL_GRACE_SECONDS" "$verb_timeout" colab "$@" </dev/null 2>"$err_file")" || rc=$?
  err="$(cat "$err_file" 2>/dev/null || true)"
  rm -f "$err_file"
  if colab_rc_is_timeout "$rc"; then
    log_msg "COLAB_CALL_TIMEOUT verb=${verb:-unknown} timeout_s=$verb_timeout kill_grace_s=$COLAB_KILL_GRACE_SECONDS rc=$rc"
  fi
  if [[ -n "$err" ]]; then
    printf '%s\n' "$err" | scrub_stream >> "$CLI_LOG"
  fi
  if [[ -n "$out" ]] && [[ "$verb" != "sessions" ]]; then
    printf '%s\n' "$out" | scrub_stream >> "$CLI_LOG"
  fi
  printf '%s\n' "$out" | scrub_stream
  return $rc
}

read_usage_rate_count() {
  local raw="" rc=0
  raw="$(run_colab usage </dev/null)" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    printf -- '- -\n'
    return "$rc"
  fi
  "$PYTHON_BIN" - "$raw" <<'PY'
import re
import sys

text = sys.argv[1]
rate_m = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", text, re.IGNORECASE)
count_m = re.search(r"Active assignments:\s*([0-9]+)", text, re.IGNORECASE)
rate_s = rate_m.group(1) if rate_m else "-"
count_s = count_m.group(1) if count_m else "-"
print(f"{rate_s} {count_s}")
PY
}

S=""
NEW_SUCCEEDED=0
PRE_SESSIONS=""
MID_SESSIONS=""
POST_SESSIONS=""
FETCHED=0
STOPPED=0
WATCHDOG_PID=""
STAGE_DIR=""
RUN_OUTCOME="fail"
RUN_WHY="window exited before completion"
START_EPOCH="$(date +%s)"

cleanup_stage() {
  if [[ -n "$STAGE_DIR" ]] && [[ -d "$STAGE_DIR" ]]; then
    rm -rf "$STAGE_DIR" 2>/dev/null || true
  fi
}

wait_for_fetch_done() {
  local wait_timeout="${1:-${WATCHDOG_FETCH_TIMEOUT:-175}}"
  if [[ "$wait_timeout" -le 0 ]]; then
    wait_timeout="${WATCHDOG_FETCH_TIMEOUT:-175}"
  fi
  local deadline=$(( $(date +%s) + wait_timeout ))
  while [[ ! -f "$FETCH_DONE_MARKER" ]]; do
    if [[ "$(date +%s)" -ge "$deadline" ]]; then
      break
    fi
    sleep 0.05
  done
}

fetch_results_once() {
  local fetch_timeout="${1:-0}"
  local wait_timeout="$fetch_timeout"
  if [[ "$wait_timeout" -le 0 ]]; then
    wait_timeout="${WATCHDOG_FETCH_TIMEOUT:-175}"
  fi
  if [[ "$NEW_SUCCEEDED" -ne 1 ]] || [[ -z "$S" ]] || [[ "$SESSION_SMOKE_FLAG" -eq 1 ]]; then
    return 0
  fi
  if [[ -f "$FETCH_DONE_MARKER" ]]; then
    FETCHED=1
    return 0
  fi
  if ! mkdir "$FETCH_CLAIM_DIR" 2>/dev/null; then
    wait_for_fetch_done "$wait_timeout"
    FETCHED=1
    return 0
  fi
  FETCHED=1
  log_msg "FETCH_START session=$S"
  if [[ "$fetch_timeout" -gt 0 ]]; then
    timeout --signal=TERM --kill-after=5 "${fetch_timeout}s" bash -c '
      colab download -s "$1" "/content/result.tar.gz" "$2/result.tar.gz" </dev/null >/dev/null 2>&1 || true
      colab download -s "$1" "/content/vm_status.json" "$2/vm_status.json" </dev/null >/dev/null 2>&1 || true
      colab download -s "$1" "/content/udlab_run/vm_receipt.json" "$2/vm_receipt.json" </dev/null >/dev/null 2>&1 || true
    ' _ "$S" "$OUT_DIR" </dev/null || true
  else
    timeout --signal=TERM --kill-after="$COLAB_KILL_GRACE_SECONDS" "$DOWNLOAD_TIMEOUT_SECONDS" colab download -s "$S" "/content/result.tar.gz" "$OUT_DIR/result.tar.gz" </dev/null >/dev/null 2>&1 || true
    timeout --signal=TERM --kill-after="$COLAB_KILL_GRACE_SECONDS" "$DOWNLOAD_TIMEOUT_SECONDS" colab download -s "$S" "/content/vm_status.json" "$OUT_DIR/vm_status.json" </dev/null >/dev/null 2>&1 || true
    timeout --signal=TERM --kill-after="$COLAB_KILL_GRACE_SECONDS" "$DOWNLOAD_TIMEOUT_SECONDS" colab download -s "$S" "/content/udlab_run/vm_receipt.json" "$OUT_DIR/vm_receipt.json" </dev/null >/dev/null 2>&1 || true
  fi
  log_msg "FETCH_DONE session=$S"
  touch "$FETCH_DONE_MARKER"
}

write_outcome_draft() {
  local end_epoch runtime_s
  end_epoch="$(date +%s)"
  runtime_s=$(( end_epoch - START_EPOCH ))
  if [[ "$runtime_s" -lt 0 ]]; then
    runtime_s=0
  fi
  UDLAB_SMOKE_FLAG="$SESSION_SMOKE_FLAG" \
  UDLAB_SMOKE_SESSION_NAME="$SESSION_NAME" \
  UDLAB_SMOKE_PRE_SESSIONS="$PRE_SESSIONS" \
  UDLAB_SMOKE_MID_SESSIONS="$MID_SESSIONS" \
  UDLAB_SMOKE_POST_SESSIONS="$POST_SESSIONS" \
  "$PYTHON_BIN" - "$OUTCOME_FILE" "$RUN_ID" "$CARD" "$CAP_UNITS" "$RATE_UNITS_PER_HOUR" "$runtime_s" "$RUN_OUTCOME" "$RUN_WHY" <<'PY'
import datetime
import json
import os
import re
import sys
from pathlib import Path

out_path = Path(sys.argv[1])
run_id = sys.argv[2]
hardware = sys.argv[3]
cap = float(sys.argv[4])
rate = float(sys.argv[5])
runtime_seconds = int(sys.argv[6])
outcome = sys.argv[7]
why = sys.argv[8]
cost = round((runtime_seconds / 3600.0) * rate, 4)

smoke_flag = os.environ.get("UDLAB_SMOKE_FLAG") == "1"
smoke_session_name = os.environ.get("UDLAB_SMOKE_SESSION_NAME", "")


def _mask_line_shape(line: str, target_session: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        return "<SESSION>" if (target_session and tok == target_session) else "<TOKEN>"

    return re.sub(r"[A-Za-z0-9_.-]+", _repl, line)


def _stage_shape(raw_text: str, target_session: str) -> dict[str, object]:
    non_empty = [ln for ln in raw_text.splitlines() if ln.strip()]
    return {
        "line_count": len(non_empty),
        "line_shapes": [_mask_line_shape(ln, target_session) for ln in non_empty],
        "contains_bracketed_session": bool(target_session and f"[{target_session}]" in raw_text),
        "matches_bracket_prefix": bool(
            target_session and any(ln.startswith(f"[{target_session}]") for ln in non_empty)
        ),
    }


def _is_format_verified_on_real_cli(mid_matches_bracket_prefix: bool, is_fake_cli: bool) -> bool:
    return bool(mid_matches_bracket_prefix) and not bool(is_fake_cli)


def _build_smoke_shape(
    pre_raw: str,
    mid_raw: str,
    post_raw: str,
    target_session: str,
    is_fake_cli: bool,
) -> dict[str, object]:
    pre_stage = _stage_shape(pre_raw, target_session)
    mid_stage = _stage_shape(mid_raw, target_session)
    post_stage = _stage_shape(post_raw, target_session)
    return {
        "format_verified_on_real_cli": _is_format_verified_on_real_cli(
            bool(mid_stage["matches_bracket_prefix"]),
            is_fake_cli,
        ),
        "pre_sessions": pre_stage,
        "mid_sessions": mid_stage,
        "post_sessions": post_stage,
    }


receipt_path = out_path.parent / "vm_receipt.json"
smoke_shape: dict[str, object] | None = None
if smoke_flag:
    is_fake_cli = os.environ.get("UDLAB_COLAB_IS_FAKE", "").strip() == "1"
    smoke_shape = _build_smoke_shape(
        os.environ.get("UDLAB_SMOKE_PRE_SESSIONS", ""),
        os.environ.get("UDLAB_SMOKE_MID_SESSIONS", ""),
        os.environ.get("UDLAB_SMOKE_POST_SESSIONS", ""),
        smoke_session_name,
        is_fake_cli,
    )
    smoke_receipt = {
        "status": outcome,
        "step": "session_smoke",
        "mode": "session_smoke",
        "hardware": hardware,
        "sessions_output_shape": smoke_shape,
    }
    receipt_path.write_text(json.dumps(smoke_receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
elif receipt_path.is_file():
    try:
        receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt_hw = receipt_data.get("hardware")
        if isinstance(receipt_hw, str) and receipt_hw.strip():
            hardware = receipt_hw.strip()
    except Exception:
        pass

payload: dict[str, object] = {
    "id": run_id,
    "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
    "venue": "colab",
    "hardware": hardware,
    "cap": cap,
    "cost": cost,
    "cost_unit": "colab_units",
    "cost_basis": "rate_x_runtime",
    "runtime_seconds": runtime_seconds,
    "outcome": outcome,
    "why": why,
}
if smoke_shape is not None:
    payload["sessions_output_shape"] = smoke_shape
out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
PY
}

stop_all() {
  local exit_code=$?
  set +e
  cleanup_stage
  if [[ "$NEW_SUCCEEDED" -eq 1 ]] && [[ -n "$S" ]] && [[ "$STOPPED" -eq 0 ]] && [[ ! -f "$OUT_DIR/.rig_stopped" ]]; then
    fetch_results_once "$WATCHDOG_FETCH_TIMEOUT"
  fi
  if [[ -n "$WATCHDOG_PID" ]]; then
    if [[ -f "$DEADLINE_MARKER" ]]; then
      wait "$WATCHDOG_PID" 2>/dev/null || true
    else
      pkill -P "$WATCHDOG_PID" 2>/dev/null || true
      kill "$WATCHDOG_PID" 2>/dev/null || true
      wait "$WATCHDOG_PID" 2>/dev/null || true
    fi
    WATCHDOG_PID=""
  fi
  if [[ "$NEW_SUCCEEDED" -eq 1 ]] && [[ -n "$S" ]] && [[ "$STOPPED" -eq 0 ]] && [[ ! -f "$OUT_DIR/.rig_stopped" ]]; then
    log_msg "STOP_SESSION session=$S"
    run_colab stop -s "$S" </dev/null >/dev/null 2>&1 || true
    rm -f "$LOCK_DIR/$S.lock"
    STOPPED=1
    touch "$OUT_DIR/.rig_stopped"
    if [[ "$SESSION_SMOKE_FLAG" -eq 1 ]]; then
      POST_SESSIONS="$(run_colab sessions </dev/null || true)"
      log_msg "SESSIONS_AFTER_STOP session=$S"
      if printf '%s\n' "$POST_SESSIONS" | grep -q "^\[$S\]"; then
        RUN_OUTCOME="fail"
        RUN_WHY="session $S still present after colab stop"
        exit_code=1
      fi
    fi
  elif [[ "$NEW_SUCCEEDED" -eq 1 ]] && [[ -n "$S" ]]; then
    rm -f "$LOCK_DIR/$S.lock"
  fi
  rm -rf "$DEADLINE_MARKER" "$FETCH_CLAIM_DIR" "$FETCH_DONE_MARKER" "$OUT_DIR/.rig_stopped" 2>/dev/null || true
  "$PYTHON_BIN" -c "import sys; from pathlib import Path; sys.path.insert(0, str(Path(sys.argv[1]) / 'scripts' / 'colab')); import vm_udlab; vm_udlab.scrub_log_file_in_place(Path(sys.argv[2]))" "$REPO_ROOT" "$CLI_LOG" >/dev/null 2>&1 || true
  write_outcome_draft
  exit "$exit_code"
}

trap stop_all EXIT
trap 'RUN_WHY="interrupted by signal"; exit 143' TERM INT

if [[ "$SESSION_SMOKE_FLAG" -eq 1 ]]; then
  log_msg "SESSION_SMOKE_START id=$RUN_ID session=$SESSION_NAME card=$CARD"
  mkdir -p "$(dirname "$OPEN_LOCK")"
  exec 9>"$OPEN_LOCK"
  flock -w 300 9 || {
    RUN_WHY="failed to acquire open lock $OPEN_LOCK"
    exit 1
  }
  log_msg "LOCK_ACQUIRED lock=$OPEN_LOCK"
  PRE_SESSIONS="$(run_colab sessions </dev/null || true)"
  # Verified on 2026-11-02 (CPU session-smoke `smoke-01`), real `colab sessions` shapes:
  # - live session row: `[<SESSION>] <TOKEN> | <TOKEN>: <TOKEN> | <TOKEN>: <TOKEN> | <TOKEN>: <TOKEN>`
  # - empty list: `[colab] No active sessions found on server.`
  # The `[<session>]` / `^\[<session>\]` match is confirmed for a live row, and `[colab] ...` is never a session.
  if printf '%s\n' "$PRE_SESSIONS" | grep -Fq "[$SESSION_NAME]"; then
    flock -u 9 || true
    RUN_WHY="session $SESSION_NAME already exists in colab sessions; refusing to reuse name"
    log_msg "SESSION_NAME_IN_USE session=$SESSION_NAME"
    echo "SESSION_NAME_IN_USE: session [$SESSION_NAME] already exists in colab sessions" >&2
    exit 1
  fi
  if ! run_colab new -s "$SESSION_NAME" </dev/null >/dev/null; then
    flock -u 9 || true
    RUN_WHY="colab new failed for $SESSION_NAME"
    exit 1
  fi
  S="$SESSION_NAME"
  NEW_SUCCEEDED=1
  mkdir -p "$LOCK_DIR"
  printf '%s\n' "$MAIN" > "$LOCK_DIR/$S.lock"
  log_msg "SESSION_LOCK_WRITTEN lock_file=$LOCK_DIR/$S.lock pid=$MAIN"
  MID_SESSIONS="$(run_colab sessions </dev/null || true)"
  log_msg "SESSION_OPENED session=$S"
  if ! printf '%s\n' "$MID_SESSIONS" | grep -q "^\[$S\]"; then
    flock -u 9 || true
    RUN_WHY="colab sessions did not list [$S] after colab new"
    exit 1
  fi
  flock -u 9 || true
  log_msg "LOCK_RELEASED session=$S"
  RUN_OUTCOME="ok"
  RUN_WHY="completed CPU session-smoke check for $S"
  log_msg "SESSION_SMOKE_OK id=$RUN_ID session=$S"
  exit 0
fi

log_msg "WINDOW_START id=$RUN_ID mode=$MODE card=$CARD wall_s=$WALL_SECONDS vm_wall_s=$VM_WALL_SECONDS exec_timeout_s=$EXEC_TIMEOUT_SECONDS watchdog_sleep_s=$WATCHDOG_SLEEP_SECONDS rig_timeout_s=$RIG_TIMEOUT rate_uh=$RATE_UNITS_PER_HOUR cap_units=$CAP_UNITS writer=$WRITER count=$COUNT seed=$SEED grant_id=$GRANT_ID vram_halt_mib=$VRAM_HALT_MIB"

PROMPTS_DIR="${UDLAB_EXACT_CTX_PROMPTS:-}"
if [[ "$PROMPTS_DIR" == *"/content/drive"* ]] || [[ "$PROMPTS_DIR" == *"/gdrive"* ]]; then
  RUN_WHY="Google Drive paths are forbidden for UDLAB_EXACT_CTX_PROMPTS"
  echo "FORBIDDEN_STORAGE_PATH: Google Drive paths are forbidden: $PROMPTS_DIR" >&2
  exit 2
fi
if [[ -z "$PROMPTS_DIR" ]] || [[ ! -d "$PROMPTS_DIR" ]]; then
  RUN_WHY="UDLAB_EXACT_CTX_PROMPTS directory is not set or missing"
  echo "EXACT_COUNT_PROMPT_MISSING: UDLAB_EXACT_CTX_PROMPTS must point to the out-of-repo exact-ctx prompts directory" >&2
  exit 2
fi
INDEX_JSON="${UDLAB_EXACT_CTX_INDEX:-$REPO_ROOT/tests/fixtures/exact_ctx/index.json}"

STAGE_DIR="$(mktemp -d)"
PROMPTS_TAR="$STAGE_DIR/exact_ctx_prompts.tar.gz"
REPO_TAR="$STAGE_DIR/repo_bundle.tar.gz"

if ! "$PYTHON_BIN" - "$INDEX_JSON" "$PROMPTS_DIR" "$PROMPTS_TAR" <<'PY'
import hashlib
import json
import sys
import tarfile
from pathlib import Path

index_path = Path(sys.argv[1])
prompts_dir = Path(sys.argv[2])
tar_out = Path(sys.argv[3])

entries = json.loads(index_path.read_text(encoding="utf-8"))
if len(entries) != 4:
    raise SystemExit(f"EXACT_COUNT_INDEX_MISMATCH: expected 4 entries, got {len(entries)}")

with tarfile.open(tar_out, "w:gz") as tf:
    for entry in entries:
        fname = entry.get("file") or entry.get("prompt_file")
        fpath = prompts_dir / fname
        if not fpath.is_file():
            raise SystemExit(f"EXACT_COUNT_PROMPT_MISSING: missing {fname} in {prompts_dir}")
        content = fpath.read_bytes().decode("utf-8")
        messages = [{"role": "user", "content": content}]
        actual_sha = hashlib.sha256(
            json.dumps(messages, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if actual_sha.lower() != entry["prompt_sha256"].lower():
            raise SystemExit(f"EXACT_COUNT_SHA256_MISMATCH: {fname} sha256 mismatch on rig")
        tf.add(fpath, arcname=fname, recursive=False)
PY
then
  RUN_WHY="exact-count prompt verification failed on rig before upload"
  exit 2
fi

"$PYTHON_BIN" - "$REPO_ROOT" "$REPO_TAR" "$INDEX_JSON" <<'PY'
import sys
import tarfile
from pathlib import Path

repo_root = Path(sys.argv[1])
tar_out = Path(sys.argv[2])
index_override = Path(sys.argv[3])
include_paths = [
    "pyproject.toml",
    ".python-version",
    "uv.lock",
    "README.md",
    "src",
    "scripts",
]

with tarfile.open(tar_out, "w:gz") as tf:
    for rel in include_paths:
        target = repo_root / rel
        if not target.exists():
            continue
        if target.is_file():
            tf.add(target, arcname=rel, recursive=False)
        else:
            for child in sorted(target.rglob("*")):
                if "__pycache__" in child.parts or child.suffix == ".pyc":
                    continue
                if child.is_file():
                    tf.add(child, arcname=child.relative_to(repo_root).as_posix(), recursive=False)
    tf.add(index_override, arcname="tests/fixtures/exact_ctx/index.json", recursive=False)
PY

mkdir -p "$(dirname "$OPEN_LOCK")"
exec 9>"$OPEN_LOCK"
flock -w 300 9 || {
  RUN_WHY="failed to acquire open lock $OPEN_LOCK"
  exit 1
}

log_msg "LOCK_ACQUIRED lock=$OPEN_LOCK"
if [[ -x "$RECONCILE_SH" ]]; then
  COLAB_LOCK_DIR="$LOCK_DIR" "$RECONCILE_SH" --live </dev/null | scrub_stream >> "$CLI_LOG" || true
fi
PRE_SESSIONS="$(run_colab sessions </dev/null)" || {
  SESS_RC=$?
  flock -u 9 || true
  if colab_rc_is_timeout "$SESS_RC"; then
    RUN_WHY="COLAB_SESSIONS_TIMEOUT: colab sessions timed out (${SESSIONS_TIMEOUT_SECONDS}s + ${COLAB_KILL_GRACE_SECONDS}s grace, rc=$SESS_RC)"
    echo "$RUN_WHY" >&2
    exit "$SESS_RC"
  fi
  PRE_SESSIONS=""
}
# Verified on 2026-11-02 (CPU session-smoke `smoke-01`), real `colab sessions` shapes:
# - live session row: `[<SESSION>] <TOKEN> | <TOKEN>: <TOKEN> | <TOKEN>: <TOKEN> | <TOKEN>: <TOKEN>`
# - empty list: `[colab] No active sessions found on server.`
# The `[<session>]` / `^\[<session>\]` match is confirmed for a live row, and `[colab] ...` is never a session.
if printf '%s\n' "$PRE_SESSIONS" | grep -Fq "[$SESSION_NAME]"; then
  flock -u 9 || true
  RUN_WHY="session $SESSION_NAME already exists in colab sessions; refusing to reuse name"
  log_msg "SESSION_NAME_IN_USE session=$SESSION_NAME"
  echo "SESSION_NAME_IN_USE: session [$SESSION_NAME] already exists in colab sessions" >&2
  exit 1
fi
PRE_ACCOUNT_RATE="0.0"
if [[ "$MODE" != "stub" ]]; then
  PRE_READ=""
  PRE_COUNT=""
  USAGE_OUT=""
  USAGE_RC=0
  USAGE_OUT="$(read_usage_rate_count)" || USAGE_RC=$?
  read -r PRE_READ PRE_COUNT <<< "${USAGE_OUT:-- -}"
  if colab_rc_is_timeout "$USAGE_RC"; then
    flock -u 9 || true
    RUN_WHY="COLAB_USAGE_TIMEOUT: pre-open colab usage timed out (${USAGE_TIMEOUT_SECONDS}s + ${COLAB_KILL_GRACE_SECONDS}s grace, rc=$USAGE_RC)"
    echo "$RUN_WHY" >&2
    exit "$USAGE_RC"
  fi
  if [[ "$PRE_READ" == "-" ]] || [[ -z "$PRE_READ" ]]; then
    flock -u 9 || true
    RUN_WHY="RATE_UNREAD: unable to read pre-open account usage rate from colab usage"
    log_msg "RATE_UNREAD phase=pre_open"
    echo "$RUN_WHY" >&2
    exit 2
  fi
  PRE_ACCOUNT_RATE="$PRE_READ"
  log_msg "USAGE_READ_PRE account_rate_uh=$PRE_ACCOUNT_RATE assignments=${PRE_COUNT:-unknown}"
fi
NEW_RC=0
run_colab new "${COLAB_NEW_FLAGS[@]+"${COLAB_NEW_FLAGS[@]}"}" -s "$SESSION_NAME" </dev/null >/dev/null || NEW_RC=$?
if [[ "$NEW_RC" -ne 0 ]]; then
  flock -u 9 || true
  if colab_rc_is_timeout "$NEW_RC"; then
    RUN_WHY="COLAB_NEW_TIMEOUT: colab new timed out for $SESSION_NAME (rc=$NEW_RC)"
    echo "$RUN_WHY" >&2
    exit "$NEW_RC"
  fi
  RUN_WHY="colab new failed for $SESSION_NAME"
  exit 1
fi
S="$SESSION_NAME"
NEW_SUCCEEDED=1

mkdir -p "$LOCK_DIR"
printf '%s\n' "$MAIN" > "$LOCK_DIR/$S.lock"
log_msg "SESSION_OPENED session=$S"

if [[ "$MODE" != "stub" ]]; then
  SESS_MID_RC=0
  MID_SESSIONS="$(run_colab sessions </dev/null)" || SESS_MID_RC=$?
  if colab_rc_is_timeout "$SESS_MID_RC"; then
    flock -u 9 || true
    RUN_WHY="COLAB_SESSIONS_TIMEOUT: post-open colab sessions timed out for $S (rc=$SESS_MID_RC)"
    echo "$RUN_WHY" >&2
    exit "$SESS_MID_RC"
  fi
  if ! printf '%s\n' "$MID_SESSIONS" | grep -q "^\[$S\]"; then
    flock -u 9 || true
    RUN_WHY="colab sessions did not list [$S] after colab new"
    exit 1
  fi
  SHAPE_CHECK_OUT=""
  SHAPE_CHECK_RC=0
  SHAPE_CHECK_OUT="$("$PYTHON_BIN" - "$MID_SESSIONS" "$S" "$CARD" "$EXPECTED_SESSION_SHAPE" <<'PY'
import re
import sys

sessions_text, session_name, expected_card, expected_shape = sys.argv[1:5]
row = None
prefix = f"[{session_name}]"
for line in sessions_text.splitlines():
    if line.startswith(prefix):
        row = line
        break
if row is None:
    print("CARD_TYPE_UNKNOWN|session row missing")
    raise SystemExit(2)

hw_m = re.search(r"Hardware:\s*([^|]+)", row, re.IGNORECASE)
shape_m = re.search(r"Shape:\s*([^|]+)", row, re.IGNORECASE)
hw = hw_m.group(1).strip() if hw_m else ""
shape = shape_m.group(1).strip() if shape_m else ""
if not hw or not shape:
    print(f"CARD_TYPE_UNKNOWN|missing Hardware/Shape in row (hw={hw!r}, shape={shape!r})")
    raise SystemExit(2)
if hw.upper() != expected_card.upper():
    print(f"CARD_MISMATCH|requested {expected_card}, got Hardware: {hw}")
    raise SystemExit(2)
if shape.upper() != expected_shape.upper():
    print(f"SHAPE_MISMATCH|requested Shape: {expected_shape}, got Shape: {shape}")
    raise SystemExit(2)
print(f"OK|{hw}|{shape}")
PY
)" || SHAPE_CHECK_RC=$?
  if [[ "$SHAPE_CHECK_RC" -ne 0 ]]; then
    flock -u 9 || true
    RUN_WHY="${SHAPE_CHECK_OUT}"
    log_msg "SESSION_SHAPE_REFUSED session=$S detail=$SHAPE_CHECK_OUT"
    echo "$SHAPE_CHECK_OUT" >&2
    exit 2
  fi
  log_msg "SESSION_SHAPE_VERIFIED session=$S detail=$SHAPE_CHECK_OUT"

  LIVE_RATE_UNITS_PER_HOUR=""
  PREV_WINDOW_RATE=""
  PREV_POST_COUNT=""
  RATE_POLL_ATTEMPT=0
  while (( RATE_POLL_ATTEMPT < RATE_POLL_MAX_READS )); do
    RATE_POLL_ATTEMPT=$(( RATE_POLL_ATTEMPT + 1 ))
    POST_READ=""
    POST_COUNT=""
    POST_USAGE_OUT=""
    POST_USAGE_RC=0
    POST_USAGE_OUT="$(read_usage_rate_count)" || POST_USAGE_RC=$?
    read -r POST_READ POST_COUNT <<< "${POST_USAGE_OUT:-- -}"
    if colab_rc_is_timeout "$POST_USAGE_RC"; then
      flock -u 9 || true
      RUN_WHY="COLAB_USAGE_TIMEOUT: post-open colab usage timed out on session $S (rc=$POST_USAGE_RC)"
      echo "$RUN_WHY" >&2
      exit "$POST_USAGE_RC"
    fi
    if [[ "$POST_READ" == "-" ]]; then POST_READ=""; fi
    if [[ "$POST_COUNT" == "-" ]]; then POST_COUNT=""; fi
    if [[ -n "$POST_READ" ]] && [[ "$POST_COUNT" =~ ^[0-9]+$ ]] && (( POST_COUNT > 0 )); then
      WIN_READ="$("$PYTHON_BIN" -c "import sys; print(f'{max(0.0, float(sys.argv[1]) - float(sys.argv[2])):.4f}')" "$POST_READ" "$PRE_ACCOUNT_RATE")"
      log_msg "USAGE_READ_POST session=$S attempt=${RATE_POLL_ATTEMPT}/${RATE_POLL_MAX_READS} account_rate_uh=$POST_READ assignments=$POST_COUNT window_rate_uh=$WIN_READ floor=$GPU_RATE_FLOOR"
      if [[ -n "$PREV_WINDOW_RATE" ]] && [[ "$POST_COUNT" == "$PREV_POST_COUNT" ]] \
        && "$PYTHON_BIN" -c "import sys; a, b, tol = map(float, sys.argv[1:]); sys.exit(0 if abs(a - b) <= tol + 1e-9 else 1)" "$WIN_READ" "$PREV_WINDOW_RATE" "$RATE_STABLE_TOLERANCE" \
        && "$PYTHON_BIN" -c "import sys; a, b, fl = map(float, sys.argv[1:]); sys.exit(0 if a >= fl and b >= fl else 1)" "$WIN_READ" "$PREV_WINDOW_RATE" "$GPU_RATE_FLOOR"; then
        LIVE_RATE_UNITS_PER_HOUR="$WIN_READ"
        break
      fi
      PREV_WINDOW_RATE="$WIN_READ"
      PREV_POST_COUNT="$POST_COUNT"
    else
      log_msg "USAGE_READ_POST session=$S attempt=${RATE_POLL_ATTEMPT}/${RATE_POLL_MAX_READS} not_yet account_rate_uh=${POST_READ:-unreadable} assignments=${POST_COUNT:-missing}"
      PREV_WINDOW_RATE=""
      PREV_POST_COUNT=""
    fi
    if (( RATE_POLL_ATTEMPT < RATE_POLL_MAX_READS )); then
      sleep "$RATE_POLL_SLEEP_SECONDS"
    fi
  done

  if [[ -z "$LIVE_RATE_UNITS_PER_HOUR" ]]; then
    flock -u 9 || true
    RUN_WHY="RATE_UNREAD: failed to obtain two consecutive stable colab usage reads >= ${GPU_RATE_FLOOR}/hr on session $S"
    log_msg "RATE_UNREAD session=$S"
    echo "$RUN_WHY" >&2
    exit 2
  fi
  if ! "$PYTHON_BIN" -c "import sys; live, max_r = float(sys.argv[1]), float(sys.argv[2]); sys.exit(0 if live <= max_r + 1e-9 else 1)" "$LIVE_RATE_UNITS_PER_HOUR" "$MAX_RATE_UNITS_PER_HOUR"; then
    flock -u 9 || true
    RUN_WHY="RATE_ABOVE_MAX: live rate ${LIVE_RATE_UNITS_PER_HOUR}/hr exceeds --max-rate ${MAX_RATE_UNITS_PER_HOUR}/hr on session $S"
    log_msg "RATE_ABOVE_MAX session=$S live_rate_uh=$LIVE_RATE_UNITS_PER_HOUR max_rate_uh=$MAX_RATE_UNITS_PER_HOUR"
    echo "$RUN_WHY" >&2
    exit 2
  fi
  RATE_UNITS_PER_HOUR="$("$PYTHON_BIN" -c "import sys; print(f'{max(float(sys.argv[1]), float(sys.argv[2])):g}')" "$MAX_RATE_UNITS_PER_HOUR" "$LIVE_RATE_UNITS_PER_HOUR")"
  if [[ -z "${UDLAB_CAP_UNITS:-}" ]]; then
    CAP_UNITS="$("$PYTHON_BIN" -c "import sys; w=float(sys.argv[1]); r=float(sys.argv[2]); print(f'{round(w * r / 3600.0, 4):g}')" "$WALL_SECONDS" "$RATE_UNITS_PER_HOUR")"
  fi
  log_msg "RATE_VERIFIED session=$S live_rate_uh=$LIVE_RATE_UNITS_PER_HOUR max_rate_uh=$MAX_RATE_UNITS_PER_HOUR effective_rate_uh=$RATE_UNITS_PER_HOUR cap_units=$CAP_UNITS"
fi

GATE_OUT="$(timeout --signal=TERM --kill-after="$COLAB_KILL_GRACE_SECONDS" "$GATE_TIMEOUT_SECONDS" colab exec -s "$S" --env UDLAB_STEP=gate -f "$SCRIPT_DIR/vm_udlab.py" --timeout="$GATE_TIMEOUT_SECONDS" </dev/null 2>&1 | scrub_stream | tee -a "$CLI_LOG")" || {
  flock -u 9 || true
  RUN_WHY="VM liveness gate failed on session $S"
  exit 1
}
if ! printf '%s\n' "$GATE_OUT" | grep -q '^VM_GATE_OK'; then
  flock -u 9 || true
  RUN_WHY="VM liveness gate did not print VM_GATE_OK on session $S"
  exit 1
fi
flock -u 9 || true
log_msg "LOCK_RELEASED session=$S"

# Start independent rig-side deadline watchdog (sleeps WATCHDOG_SLEEP_SECONDS, fetches, then stops by WALL_SECONDS)
rm -rf "$DEADLINE_MARKER" "$FETCH_CLAIM_DIR" "$FETCH_DONE_MARKER" "$OUT_DIR/.rig_stopped" "$OUT_DIR/vm_status.json"
(
  SLEEP_PID=""
  trap 'if [[ -n "$SLEEP_PID" ]]; then kill "$SLEEP_PID" 2>/dev/null || true; fi; exit 0' TERM INT
  sleep "$WATCHDOG_SLEEP_SECONDS" &
  SLEEP_PID="$!"
  wait "$SLEEP_PID" 2>/dev/null || exit 0
  SLEEP_PID=""
  touch "$DEADLINE_MARKER"
  printf '%s RIG_DEADLINE_EXCEEDED session=%s wall_s=%s fetch_margin_s=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$S" "$WALL_SECONDS" "$FETCH_MARGIN" >> "$CLI_LOG"
  fetch_results_once "$WATCHDOG_FETCH_TIMEOUT"
  printf '%s WATCHDOG_STOP_SESSION session=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$S" >> "$CLI_LOG"
  timeout --signal=TERM --kill-after="$COLAB_KILL_GRACE_SECONDS" "$STOP_TIMEOUT_SECONDS" colab stop -s "$S" </dev/null >/dev/null 2>&1 || true
  rm -f "$LOCK_DIR/$S.lock"
  touch "$OUT_DIR/.rig_stopped"
) </dev/null >/dev/null 2>&1 9>&- &
WATCHDOG_PID="$!"

timeout --signal=TERM --kill-after="$COLAB_KILL_GRACE_SECONDS" "$UPLOAD_TIMEOUT_SECONDS" colab upload -s "$S" "$REPO_TAR" "/content/repo_bundle.tar.gz" </dev/null 2>&1 | scrub_stream >> "$CLI_LOG"
timeout --signal=TERM --kill-after="$COLAB_KILL_GRACE_SECONDS" "$UPLOAD_TIMEOUT_SECONDS" colab upload -s "$S" "$PROMPTS_TAR" "/content/exact_ctx_prompts.tar.gz" </dev/null 2>&1 | scrub_stream >> "$CLI_LOG"
cleanup_stage

UPLOADED_RESUME_TAR=""
if [[ "$RESUME_FLAG" -eq 1 ]] || [[ -f "$OUT_DIR/checkpoint.json" ]]; then
  RESUME_FLAG=1
  if [[ -f "$OUT_DIR/checkpoint.json" ]]; then
    RESUME_TAR="$(mktemp -u).tar.gz"
    "$PYTHON_BIN" - "$OUT_DIR" "$RESUME_TAR" <<'PY'
import sys
import tarfile
from pathlib import Path

out_dir = Path(sys.argv[1])
tar_path = Path(sys.argv[2])
candidates = [
    "checkpoint.json",
    "generations.jsonl",
    "build_summary.json",
    "sealed_store/keys.sealed.jsonl",
    "sealed_store/sealing.sealed.json",
    "sealed_store/checkpoint.sealed.json",
    "sealed_store/responses.sealed.jsonl",
    "part_public/items.jsonl",
    "part_public/part.json",
]
with tarfile.open(tar_path, "w:gz") as tf:
    for rel in candidates:
        p = out_dir / rel
        if p.is_file():
            tf.add(p, arcname=rel, recursive=False)
PY
    timeout --signal=TERM --kill-after="$COLAB_KILL_GRACE_SECONDS" "$UPLOAD_TIMEOUT_SECONDS" colab upload -s "$S" "$RESUME_TAR" "/content/resume_state.tar.gz" </dev/null 2>&1 | scrub_stream >> "$CLI_LOG"
    rm -f "$RESUME_TAR"
    UPLOADED_RESUME_TAR="/content/resume_state.tar.gz"
  fi
fi

EXEC_ENV_ARGS=(
  --env "UDLAB_STEP=run"
  --env "UDLAB_MODE=$MODE"
  --env "UDLAB_WRITER=$WRITER"
  --env "UDLAB_COUNT=$COUNT"
  --env "UDLAB_SEED=$SEED"
  --env "UDLAB_GRANT_ID=$GRANT_ID"
  --env "UDLAB_VRAM_HALT_MIB=$VRAM_HALT_MIB"
  --env "UDLAB_WALL_SECONDS=$VM_WALL_SECONDS"
  --env "UDLAB_REPO_DIR=/content/udlab"
  --env "UDLAB_REPO_TAR=/content/repo_bundle.tar.gz"
  --env "UDLAB_PROMPTS_DIR=/content/udlab_prompts"
  --env "UDLAB_PROMPTS_TAR=/content/exact_ctx_prompts.tar.gz"
  --env "UDLAB_RUN_DIR=/content/udlab_run"
  --env "UDLAB_RESULT_TAR=/content/result.tar.gz"
  --env "UDLAB_STATUS_FILE=/content/vm_status.json"
  --env "UDLAB_RESUME=$RESUME_FLAG"
)
if [[ -n "$UPLOADED_RESUME_TAR" ]]; then
  EXEC_ENV_ARGS+=(--env "UDLAB_RESUME_TAR=$UPLOADED_RESUME_TAR")
fi
if [[ "${VM_DRYRUN:-0}" == "1" ]]; then
  EXEC_ENV_ARGS+=(--env "VM_DRYRUN=1")
fi
if [[ -n "${UDLAB_FAKE_API_PS_JSON:-}" ]]; then
  EXEC_ENV_ARGS+=(--env "UDLAB_FAKE_API_PS_JSON=$UDLAB_FAKE_API_PS_JSON")
fi

EXEC_RC=0
timeout --signal=TERM --kill-after=15 "${RIG_TIMEOUT}s" \
  colab exec -s "$S" "${EXEC_ENV_ARGS[@]}" -f "$SCRIPT_DIR/vm_udlab.py" --timeout="$EXEC_TIMEOUT_SECONDS" </dev/null 2>&1 | scrub_stream >> "$CLI_LOG" || EXEC_RC=$?

if [[ -f "$DEADLINE_MARKER" ]]; then
  if [[ -n "$WATCHDOG_PID" ]]; then
    wait "$WATCHDOG_PID" 2>/dev/null || true
    WATCHDOG_PID=""
  fi
  rm -f "$DEADLINE_MARKER"
  EXEC_RC=124
fi

fetch_results_once

if [[ "$EXEC_RC" -eq 124 ]] || [[ "$EXEC_RC" -eq 137 ]]; then
  RUN_WHY="wall-clock timeout exceeded (${WALL_SECONDS}s)"
  exit "$EXEC_RC"
fi

if [[ ! -f "$OUT_DIR/vm_status.json" ]]; then
  RUN_WHY="vm_status.json missing after VM run (exec_rc=$EXEC_RC)"
  if [[ "$EXEC_RC" -ne 0 ]]; then
    exit "$EXEC_RC"
  fi
  exit 1
fi

STATUS_CHECK_OUT=""
STATUS_CHECK_RC=0
STATUS_CHECK_OUT="$("$PYTHON_BIN" - "$OUT_DIR/vm_status.json" <<'PY'
import json
import sys
from pathlib import Path

status_path = Path(sys.argv[1])
try:
    data = json.loads(status_path.read_text(encoding="utf-8"))
except Exception as exc:
    print(f"invalid_json|{type(exc).__name__}")
    raise SystemExit(2)

if not isinstance(data, dict):
    print("invalid_payload|not_a_dict")
    raise SystemExit(2)

step = str(data.get("step") or "unknown")
rc = data.get("rc")
reason = str(data.get("reason") or "")
if not isinstance(rc, int) or isinstance(rc, bool):
    print(f"{step}|invalid_rc|{reason}")
    raise SystemExit(2)

print(f"{step}|{rc}|{reason}")
if rc != 0:
    raise SystemExit(rc if 1 <= rc <= 255 else 2)
PY
)" || STATUS_CHECK_RC=$?

if [[ "$STATUS_CHECK_RC" -ne 0 ]]; then
  RUN_WHY="VM status file reported failure (${STATUS_CHECK_OUT})"
  exit "$STATUS_CHECK_RC"
fi

if [[ "$EXEC_RC" -ne 0 ]]; then
  RUN_WHY="colab exec exited non-zero ($EXEC_RC)"
  exit "$EXEC_RC"
fi

if [[ ! -f "$OUT_DIR/result.tar.gz" ]]; then
  RUN_WHY="result.tar.gz missing after VM run"
  exit 1
fi

EXTRACT_DIR="$OUT_DIR/extracted"
mkdir -p "$EXTRACT_DIR"
if ! "$PYTHON_BIN" - "$REPO_ROOT" "$OUT_DIR/result.tar.gz" "$EXTRACT_DIR" "$CLI_LOG" <<'PY'
import json
import sys
import tarfile
from pathlib import Path

repo_root = Path(sys.argv[1])
tar_path = Path(sys.argv[2])
extract_dir = Path(sys.argv[3])
cli_log = Path(sys.argv[4])

sys.path.insert(0, str(repo_root / "scripts" / "colab"))
import vm_udlab

vm_udlab.validate_tar_file(tar_path)
vm_udlab.safe_extract_tar(tar_path, extract_dir)

prompt_line_hashes: list[str] = []
receipt_file = extract_dir / "vm_receipt.json"
if not receipt_file.is_file():
    raise SystemExit("vm_receipt.json missing inside result.tar.gz")
rdata = json.loads(receipt_file.read_text(encoding="utf-8"))
if rdata.get("status") != "ok":
    raise SystemExit(f"vm_receipt.json status is {rdata.get('status')!r}, expected 'ok'")
prompt_line_hashes = list(rdata.get("prompt_line_sha256s") or [])

vm_udlab.scrub_log_file_in_place(cli_log)
log_files = list((extract_dir / "logs").glob("*.log")) + [cli_log]
vm_udlab.verify_logs_clean(log_files, prompt_line_hashes=prompt_line_hashes)
PY
then
  RUN_WHY="result tar allow-list or log policy check failed on rig"
  exit 2
fi

RUN_OUTCOME="ok"
RUN_WHY="completed ${COUNT} scenario(s) in ${MODE} mode (${WRITER} writer)"
log_msg "WINDOW_OK id=$RUN_ID session=$S"
exit 0

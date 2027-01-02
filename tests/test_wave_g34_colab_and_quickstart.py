from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_COLAB_DIR = REPO_ROOT / "scripts" / "colab"

if str(SCRIPTS_COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_COLAB_DIR))

import vm_udlab  # noqa: E402


def test_vm_udlab_scrubs_json_quoted_secret_keys() -> None:
    payload = (
        '{"access_token": "tok_alpha_1234", '
        '"refresh_token":"tok_beta_5678", '
        "'id_token': 'tok_gamma_9012', "
        '"api_key": "key_delta_3456", '
        '"client_secret": "sec_epsilon_7890"}'
    )
    scrubbed = vm_udlab.scrub_log_text(payload)
    for leaked in (
        "tok_alpha_1234",
        "tok_beta_5678",
        "tok_gamma_9012",
        "key_delta_3456",
        "sec_epsilon_7890",
    ):
        assert leaked not in scrubbed
    assert scrubbed.count("[REDACTED]") == 5
    # Idempotent on already-redacted text
    assert vm_udlab.scrub_log_text(scrubbed) == scrubbed


def test_launch_sh_preserves_usage_exit_code_and_json_scrub_parity() -> None:
    launch_bytes = (SCRIPTS_COLAB_DIR / "launch.sh").read_bytes()
    vm_bytes = (SCRIPTS_COLAB_DIR / "vm_udlab.py").read_bytes()
    assert b"\r" not in launch_bytes
    assert b"\r" not in vm_bytes

    text = launch_bytes.decode("utf-8")
    # read_usage_rate_count exit code must not be masked by `read -r ... <<< "$(...)"`
    assert '<<< "$(read_usage_rate_count)"' not in text
    assert 'USAGE_OUT="$(read_usage_rate_count)" || USAGE_RC=$?' in text
    assert 'POST_USAGE_OUT="$(read_usage_rate_count)" || POST_USAGE_RC=$?' in text
    # scrub_stream covers id_token and client_secret with optional closing key quotes
    assert "[Ii][Dd]_[Tt][Oo][Kk][Ee][Nn]" in text
    assert "[Cc][Ll][Ii][Ee][Nn][Tt]_[Ss][Ee][Cc][Rr][Ee][Tt]" in text


def test_quickstart_docs_use_10_scenarios_for_probe_pass() -> None:
    doc_paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.es.md",
        REPO_ROOT / "README.fr.md",
        REPO_ROOT / "README.hi.md",
        REPO_ROOT / "README.it.md",
        REPO_ROOT / "README.ja.md",
        REPO_ROOT / "README.pt-BR.md",
        REPO_ROOT / "README.zh.md",
        REPO_ROOT / "site" / "src" / "content" / "docs" / "handbook" / "getting-started.md",
        REPO_ROOT / "site" / "src" / "site-config.ts",
    ]
    for path in doc_paths:
        content = path.read_text(encoding="utf-8")
        assert "--count 3 --out-dir artifacts/demo" not in content, f"Stale --count 3 in {path.name}"
        assert "--count 10 --out-dir artifacts/demo" in content, f"Missing --count 10 in {path.name}"

"""Tests for GG9 pre-export contamination scanner, CLI `--scan-export`, fail-closed sealing, and GGUF content pin."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

import pytest

from udlab_generator import (
    ContaminationError,
    ExportScanFinding,
    ExportScanReport,
    MockWriter,
    SealingError,
    TokenizerBlobPinRefusalError,
    assert_clean_export_dataset,
    check_not_in_key_order,
    generate_world,
    make_balanced_configs,
    scan_export_dataset,
    scan_export_directory,
    scan_export_record,
    scan_text_for_contamination,
    verify_sealed_part,
    verify_written_dataset_recounts_and_prose,
    write_sealed_dataset,
)
from udlab_generator import cli as cli_mod
from udlab_generator.render import LlamaTokenizeCounter
from udlab_generator.sealing import _render_public_from_sealed


def _make_sealed_part(tmp_path: Path, count: int = 2) -> tuple[Path, Path, str]:
    configs = make_balanced_configs(count, base_seed=20270102)
    writer = MockWriter()
    pairs = [writer.render_scenario_pair(generate_world(cfg)) for cfg in configs]
    pub_dir = tmp_path / "part_public"
    seal_dir = tmp_path / "sealed_store"
    priv_seed = "abcdef0123456789" * 4
    write_sealed_dataset(pairs, pub_dir, seal_dir, private_seed_hex=priv_seed)
    return pub_dir, seal_dir, priv_seed


def _rewrite_sealed_and_public(
    pub_dir: Path,
    seal_dir: Path,
    priv_seed: str,
    rows: list[dict[str, Any]],
    meta: dict[str, Any],
) -> None:
    """Re-serialize `keys.sealed.jsonl`, recompute digests/HMAC, and re-render `part_public`."""
    keys_bytes = (
        "\n".join(
            json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            for r in rows
        )
        + "\n"
    ).encode("utf-8")
    keys_sha = hashlib.sha256(keys_bytes).hexdigest()
    commit_hmac = hmac.new(
        bytes.fromhex(priv_seed),
        f"commitment:{keys_sha}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:64]
    meta = dict(meta)
    meta["keys_sealed_sha256"] = keys_sha
    meta["commitment_hmac_sha256"] = commit_hmac
    meta["num_items"] = len(rows)

    items_bytes, part_bytes, _, _ = _render_public_from_sealed(rows, meta)
    (seal_dir / "keys.sealed.jsonl").write_bytes(keys_bytes)
    (seal_dir / "sealing.sealed.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (pub_dir / "items.jsonl").write_bytes(items_bytes)
    (pub_dir / "part.json").write_bytes(part_bytes)


def test_scanner_detects_secrets_pii_paths_and_contamination_with_redaction() -> None:
    # Build synthetic fixtures dynamically so no literal secret pattern sits in test source.
    gh_tok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    gh_pat = "github_" + "pat_" + "1234567890abcdefghij_klmnop"
    hf_tok = "hf_" + "abcdefghijklmnopqrstuvwxyz1234"
    ant_key = "sk-" + "ant-" + "api03-abcdefghijklmnopqrstuvwxyz"
    oai_key = "sk-" + "proj1234567890abcdefghijklmnop"
    goo_key = "AIza" + "SyDummyKeyForUnitTesting1234567890"
    aws_key = "AKIA" + "0123456789ABCDEF"
    slk_tok = "xoxb-" + "1234567890-abcdefghij"
    pem_hdr = "-----BEGIN " + "RSA PRIVATE KEY-----"
    bearer = "Bearer " + "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    url_cred = "https://" + "alice:supersecretpass" + "@example.invalid/api"
    email = "researcher" + "@example.org"
    ssn = "123-" + "45-" + "6789"
    win_user = "C:/" + "Users/" + "alice/project/data.jsonl"
    unix_home = "see " + "/home/" + "alice/work/out.json"
    win_ai = "E:/" + "AI/" + "secret-repo/file.txt"
    think_tag = "<" + "think>internal scratchpad</" + "think>"
    sealed_ref = "loaded from " + "sealed_" + "store/keys.sealed.jsonl"
    canary = "BENCHMARK DATA " + "SHOULD NEVER APPEAR in training"

    cases = [
        (gh_tok, "secret", "github_token"),
        (gh_pat, "secret", "github_pat"),
        (hf_tok, "secret", "huggingface_token"),
        (ant_key, "secret", "anthropic_key"),
        (oai_key, "secret", "openai_style_key"),
        (goo_key, "secret", "google_api_key"),
        (aws_key, "secret", "aws_access_key"),
        (slk_tok, "secret", "slack_token"),
        (pem_hdr, "secret", "pem_private_key"),
        (bearer, "secret", "bearer_token"),
        (url_cred, "secret", "url_embedded_credentials"),
        (email, "pii", "email_address"),
        (ssn, "pii", "us_ssn"),
        (win_user, "path_leak", "windows_user_path"),
        (unix_home, "path_leak", "unix_home_path"),
        (win_ai, "path_leak", "windows_workspace_path"),
        (think_tag, "contamination", "thinking_tag"),
        (sealed_ref, "contamination", "sealed_artifact_reference"),
        (canary, "contamination", "benchmark_canary"),
    ]

    for sample, expected_cat, expected_rule in cases:
        findings = scan_text_for_contamination(sample, location="items[0].prose")
        assert any(
            f.category == expected_cat and f.rule_id == expected_rule for f in findings
        ), f"Expected {(expected_cat, expected_rule)} for synthetic sample"
        for f in findings:
            assert isinstance(f, ExportScanFinding)
            d = f.to_dict()
            assert len(d["match_sha256"]) == 16
            # Redaction safety: raw matched secret/PII/path must never be echoed back.
            assert sample not in json.dumps(d)

    # Nested dict/list + key-name scanning + duplicate item_id detection
    nested_record = {
        "item_id": "item_0001",
        "nested": [{"note": f"contact {email}"}],
        f"key_{think_tag}": "ok",
    }
    nested_findings = scan_export_record(nested_record, location="items[0]")
    assert any(f.rule_id == "email_address" and "nested[0].note" in f.location for f in nested_findings)
    assert any(f.rule_id == "thinking_tag" and "<key>" in f.location for f in nested_findings)

    dup_report = scan_export_dataset(
        [{"item_id": "item_0001", "prose": "Clean sentence."}, {"item_id": "item_0001", "prose": "Another clean sentence."}],
        part_doc={"schema_version": "udlab.part.v1"},
    )
    assert isinstance(dup_report, ExportScanReport)
    assert not dup_report.passed
    assert any(f.rule_id == "duplicate_item_id" for f in dup_report.findings)
    assert dup_report.to_dict()["finding_count"] == 1

    # assert_clean_export_dataset fails closed without echoing raw secret
    with pytest.raises(ContaminationError) as exc_info:
        assert_clean_export_dataset([{"item_id": "item_0001", "prose": f"token {gh_tok}"}])
    err_msg = str(exc_info.value)
    assert "github_token" in err_msg
    assert gh_tok not in err_msg
    assert gh_tok not in exc_info.value.format_cli()

    # Clean dataset passes
    clean = assert_clean_export_dataset(
        [{"item_id": "item_0001", "prose": "Elena moved the brass key to the oak box."}],
        part_doc={"schema_version": "udlab.part.v1"},
    )
    assert clean.passed and clean.records_scanned == 1 and clean.findings == ()


def test_scan_export_directory_and_cli_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pub_dir, seal_dir, priv_seed = _make_sealed_part(tmp_path, count=2)
    verify_sealed_part(pub_dir, seal_dir)

    # Clean export directory passes both API and CLI `--scan-export`
    report = scan_export_directory(pub_dir)
    assert report.passed is True
    assert report.records_scanned == 4
    assert report.findings == ()

    rc = cli_mod.main(["--scan-export", str(pub_dir)])
    assert rc == 0
    out_data = json.loads(capsys.readouterr().out)
    assert out_data["passed"] is True
    assert out_data["finding_count"] == 0

    # Inject a synthetic secret into public items.jsonl -> CLI exits 1 without echoing secret
    gh_tok = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8"
    items_path = pub_dir / "items.jsonl"
    orig_lines = items_path.read_text(encoding="utf-8").splitlines()
    first_row = json.loads(orig_lines[0])
    first_row["prose"] = first_row["prose"] + f" {gh_tok}"
    items_path.write_text(
        "\n".join([json.dumps(first_row, sort_keys=True), *orig_lines[1:]]) + "\n",
        encoding="utf-8",
    )

    rc_fail = cli_mod.main(["--scan-export", str(pub_dir)])
    assert rc_fail == 1
    fail_out = capsys.readouterr().out
    assert gh_tok not in fail_out
    fail_data = json.loads(fail_out)
    assert fail_data["passed"] is False
    assert any(f["rule_id"] == "github_token" for f in fail_data["findings"])

    # check_not_in_key_order also fails closed with ContaminationError on contaminated public items
    sealed_rows = [
        json.loads(ln)
        for ln in (seal_dir / "keys.sealed.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    part_doc = json.loads((pub_dir / "part.json").read_text(encoding="utf-8"))
    pub_items = [json.loads(ln) for ln in items_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    with pytest.raises(ContaminationError, match="github_token"):
        check_not_in_key_order(pub_items, sealed_rows, part_doc, private_seed_hex=priv_seed)

    # Error handling for malformed directories & --dry incompatibility
    empty_dir = tmp_path / "empty_export"
    empty_dir.mkdir()
    with pytest.raises(ContaminationError, match="items file not found"):
        scan_export_directory(empty_dir)

    bad_part_dir = tmp_path / "bad_part"
    bad_part_dir.mkdir()
    (bad_part_dir / "items.jsonl").write_text('{"item_id": "item_0001"}\n', encoding="utf-8")
    (bad_part_dir / "part.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ContaminationError, match="part.json must decode to a JSON object"):
        scan_export_directory(bad_part_dir)

    bad_line_dir = tmp_path / "bad_line"
    bad_line_dir.mkdir()
    (bad_line_dir / "items.jsonl").write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ContaminationError, match="items.jsonl line 1 must decode to a JSON object"):
        scan_export_directory(bad_line_dir)

    with pytest.raises(SystemExit) as exc_sys:
        cli_mod.main(["--dry", "--scan-export", str(pub_dir)])
    assert exc_sys.value.code == 2


def test_fail_closed_sealing_missing_duplicate_slots_and_empty_perceptual_records(
    tmp_path: Path,
) -> None:
    pub_dir, seal_dir, priv_seed = _make_sealed_part(tmp_path, count=2)
    orig_meta = json.loads((seal_dir / "sealing.sealed.json").read_text(encoding="utf-8"))
    orig_rows = [
        json.loads(ln)
        for ln in (seal_dir / "keys.sealed.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    # Baseline passes both verifiers
    verify_sealed_part(pub_dir, seal_dir)
    recount_res = verify_written_dataset_recounts_and_prose(pub_dir, seal_dir)
    assert recount_res["independent_recounts_verified"] is True

    # 1. Dropped question slot in sealed row -> verify_sealed_part MUST fail closed
    dropped_rows = json.loads(json.dumps(orig_rows))
    dropped_rows[0]["questions"] = [
        q for q in dropped_rows[0]["questions"] if q["question_type"] != "B2"
    ]
    _rewrite_sealed_and_public(pub_dir, seal_dir, priv_seed, dropped_rows, orig_meta)
    with pytest.raises(SealingError, match="Missing sealed question slot"):
        verify_sealed_part(pub_dir, seal_dir)

    # 2. Duplicate slot_id in sealed row -> verify_sealed_part MUST fail closed
    dup_slot_rows = json.loads(json.dumps(orig_rows))
    dup_slot_rows[0]["questions"].append(dict(dup_slot_rows[0]["questions"][0]))
    _rewrite_sealed_and_public(pub_dir, seal_dir, priv_seed, dup_slot_rows, orig_meta)
    with pytest.raises(SealingError, match="Duplicate slot_id"):
        verify_sealed_part(pub_dir, seal_dir)

    # 3. Empty perceptual_records `{}` -> verify_sealed_part still validates keys/HMAC,
    #    and verify_written_dataset_recounts_and_prose MUST fail closed on missing parties!
    empty_perc_rows = json.loads(json.dumps(orig_rows))
    empty_perc_rows[0]["perceptual_records"] = {}
    _rewrite_sealed_and_public(pub_dir, seal_dir, priv_seed, empty_perc_rows, orig_meta)
    verify_sealed_part(pub_dir, seal_dir)
    with pytest.raises(SealingError, match="perceptual_records party set mismatch"):
        verify_written_dataset_recounts_and_prose(pub_dir, seal_dir)


def test_llama_tokenize_counter_optional_content_sha256_verification(tmp_path: Path) -> None:
    fake_exe = tmp_path / "llama-tokenize.exe"
    fake_exe.write_bytes(b"")

    payload = b"GGUF-valid-pinned-content"
    good_digest = hashlib.sha256(payload).hexdigest()
    good_blob = tmp_path / f"sha256-{good_digest}"
    good_blob.write_bytes(payload)

    counter = LlamaTokenizeCounter(fake_exe, good_blob)
    assert counter.verify_content_digest(good_digest) == good_digest
    counter.verify_pinned_digest(good_digest, verify_content=True)

    # Corrupt bytes under a matching sha256-<digest> filename:
    # default filename-only check stays backwards-compatible, while verify_content=True refuses!
    good_blob.write_bytes(b"GGUF-tampered-bytes")
    counter.verify_pinned_digest(good_digest)
    with pytest.raises(TokenizerBlobPinRefusalError, match="content SHA-256"):
        counter.verify_pinned_digest(good_digest, verify_content=True)

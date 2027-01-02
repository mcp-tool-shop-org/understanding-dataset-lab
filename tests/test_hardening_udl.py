"""Regression tests for UDL02, UDL04, UDL07, UDL08, and UDL21 hardening."""

from __future__ import annotations

import hashlib
import http.server
import hmac
import json
from pathlib import Path
import threading
from typing import Any

import pytest

from udlab_generator import (
    DEFAULT_WRITER_MAX_NUM_CTX,
    DigestMismatchRefusalError,
    ExactCountRequiredError,
    ForbiddenModelCallError,
    GpuGrantRequiredError,
    GpuGuardMonitor,
    LengthStopRefusalError,
    LoopbackRedirectRefusalError,
    LoopbackUrlRefusalError,
    MaxNumCtxRefusalError,
    MockWriter,
    ModelMissingRefusalError,
    PullForbiddenRefusalError,
    RenderCheckError,
    SealingError,
    TokenizerBlobPinRefusalError,
    UdlabError,
    UnknowableConstructionError,
    VramHaltError,
    check_not_in_key_order,
    default_ollama_http_transport,
    generate_world,
    make_balanced_configs,
    require_loopback_ollama_url,
    start_owned_ollama_server,
    verify_local_ollama_model_digest,
    verify_sealed_part,
    write_sealed_dataset,
)
import udlab_generator.cli as cli_mod
from udlab_generator.render import CtxOverCapRefusalError
from udlab_generator.rewrite import call_rewrite
from udlab_generator.stage5_pipeline import (
    STAGE5_HASHED_MODULES,
    Stage5PartialOffloadError,
    Stage5PipelineError,
    Stage5RedoBSampledByRungError,
    Stage5ResumeAfterSLtBError,
    Stage5ResumeEnvChangedError,
    Stage5ResumeNoPlanSeedError,
    Stage5RungSampleShortError,
    Stage5SLtBStopError,
    _check_resume_environment_drift,
    check_endpoints_partial_offload,
    compute_stage5_module_sha256s,
    unload_and_verify_default_endpoint_empty,
)


def _make_sealed_part(tmp_path: Path, count: int = 3) -> tuple[Path, Path, str]:
    configs = make_balanced_configs(count, base_seed=20261229)
    writer = MockWriter()
    pairs = [writer.render_scenario_pair(generate_world(cfg)) for cfg in configs]
    pub_dir = tmp_path / "part_public"
    seal_dir = tmp_path / "sealed_store"
    priv_seed = "0123456789abcdef" * 4
    write_sealed_dataset(pairs, pub_dir, seal_dir, private_seed_hex=priv_seed)
    return pub_dir, seal_dir, priv_seed


def _rewire_sealing_hashes(pub_dir: Path, seal_dir: Path, priv_seed: str, meta: dict[str, Any]) -> None:
    keys_path = seal_dir / "keys.sealed.jsonl"
    keys_bytes = keys_path.read_bytes()
    keys_sha = hashlib.sha256(keys_bytes).hexdigest()
    commit_hmac = hmac.new(
        bytes.fromhex(priv_seed),
        f"commitment:{keys_sha}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:64]
    meta["keys_sealed_sha256"] = keys_sha
    meta["commitment_hmac_sha256"] = commit_hmac
    (seal_dir / "sealing.sealed.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    part_path = pub_dir / "part.json"
    part_doc = json.loads(part_path.read_text(encoding="utf-8"))
    part_doc["commitment_hmac_sha256"] = commit_hmac
    part_path.write_text(
        json.dumps(part_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


# ---------------------------------------------------------------------------
# UDL08: Sealed part verifier, verify_written_dataset, case-insensitive scan,
#        and full 7-module Stage 5 --resume hashing
# ---------------------------------------------------------------------------


def test_udl08_verify_sealed_part_fails_closed_on_empty_omitted_or_missing_scenarios(
    tmp_path: Path,
) -> None:
    pub_dir, seal_dir, priv_seed = _make_sealed_part(tmp_path)
    meta_path = seal_dir / "sealing.sealed.json"
    orig_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Tamper an answer key in keys.sealed.jsonl AND strip scenarios -> MUST NOT pass!
    keys_path = seal_dir / "keys.sealed.jsonl"
    rows = [json.loads(ln) for ln in keys_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows[0]["questions"][0]["key"] = "TAMPERED_ANSWER"
    keys_path.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )

    # 1. Empty scenarios map `{}`
    meta_empty = json.loads(json.dumps(orig_meta))
    meta_empty["scenarios"] = {}
    _rewire_sealing_hashes(pub_dir, seal_dir, priv_seed, meta_empty)
    with pytest.raises(SealingError, match="empty 'scenarios'"):
        verify_sealed_part(pub_dir, seal_dir)

    # 2. Omitted scenarios key
    meta_omitted = json.loads(json.dumps(orig_meta))
    del meta_omitted["scenarios"]
    _rewire_sealing_hashes(pub_dir, seal_dir, priv_seed, meta_omitted)
    with pytest.raises(SealingError, match="missing required 'scenarios'"):
        verify_sealed_part(pub_dir, seal_dir)

    # 3. Non-dict scenarios metadata
    meta_bad_type = json.loads(json.dumps(orig_meta))
    meta_bad_type["scenarios"] = []
    _rewire_sealing_hashes(pub_dir, seal_dir, priv_seed, meta_bad_type)
    with pytest.raises(SealingError, match="missing required 'scenarios'"):
        verify_sealed_part(pub_dir, seal_dir)

    # 4. Partial scenarios map missing one scenario_id referenced in sealed_rows
    meta_partial = json.loads(json.dumps(orig_meta))
    dropped_sid = rows[0]["scenario_id"]
    del meta_partial["scenarios"][dropped_sid]
    _rewire_sealing_hashes(pub_dir, seal_dir, priv_seed, meta_partial)
    with pytest.raises(SealingError):
        verify_sealed_part(pub_dir, seal_dir)


def test_udl08_forbidden_public_field_scan_is_case_insensitive(tmp_path: Path) -> None:
    pub_dir, seal_dir, priv_seed = _make_sealed_part(tmp_path, count=2)
    pub_items = [
        json.loads(ln)
        for ln in (pub_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    sealed_rows = [
        json.loads(ln)
        for ln in (seal_dir / "keys.sealed.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    part_doc = json.loads((pub_dir / "part.json").read_text(encoding="utf-8"))

    for bad_key in ("KEY", "Response_Text", "PRIVATE_SEED_HEX", "Ego_Lure_Key", "Thinking_Text"):
        tampered_part = dict(part_doc, **{bad_key: "leaked"})
        with pytest.raises(SealingError, match="Forbidden key/seed fields"):
            check_not_in_key_order(pub_items, sealed_rows, tampered_part, private_seed_hex=priv_seed)

        tampered_items = [dict(pub_items[0], **{bad_key: "leaked"}), *pub_items[1:]]
        with pytest.raises(SealingError, match="Forbidden key/seed fields"):
            check_not_in_key_order(tampered_items, sealed_rows, part_doc, private_seed_hex=priv_seed)


def test_udl08_verify_written_dataset_fails_closed_on_corrupt_responses_and_missing_call_id(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "written_corrupt"
    rc = cli_mod.main(["--count", "2", "--seed", "20261030", "--out-dir", str(out_dir)])
    assert rc == 0

    responses_path = out_dir / "sealed_store" / "responses.sealed.jsonl"
    orig_responses = responses_path.read_text(encoding="utf-8")

    # 1. Corrupt JSONL line in responses.sealed.jsonl MUST fail verification
    responses_path.write_text(orig_responses + "{not valid json\n", encoding="utf-8")
    res_corrupt = cli_mod.verify_written_dataset(out_dir)
    assert res_corrupt["generations_valid"] is False
    assert res_corrupt["passed"] is False
    assert any("Invalid JSON" in err and "responses.sealed.jsonl" in err for err in res_corrupt["generations_errors"])

    # 2. Non-object JSON line in responses.sealed.jsonl MUST fail verification
    responses_path.write_text(orig_responses + '["array"]\n', encoding="utf-8")
    res_nonobj = cli_mod.verify_written_dataset(out_dir)
    assert res_nonobj["generations_valid"] is False
    assert any("Non-object JSON" in err for err in res_nonobj["generations_errors"])

    # 3. Tampered response_sha256 in responses.sealed.jsonl MUST fail verification
    resp_rows = [json.loads(ln) for ln in orig_responses.splitlines() if ln.strip()]
    resp_rows[0]["response_sha256"] = "0" * 64
    responses_path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in resp_rows),
        encoding="utf-8",
    )
    res_sha = cli_mod.verify_written_dataset(out_dir)
    assert res_sha["generations_valid"] is False
    assert any("response_sha256 mismatch" in err for err in res_sha["generations_errors"])

    # 4. Refused sealed_offset_v1 record in generations.jsonl with missing call_id in responses.sealed.jsonl
    responses_path.write_text("", encoding="utf-8")
    gen_path = out_dir / "generations.jsonl"
    gen_rows = [json.loads(ln) for ln in gen_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    gen_rows[0]["checks_passed"] = False
    gen_rows[0]["refusal_reasons"] = ["c_fidelity_event: event_index=1"]
    gen_rows[0]["failing_sentence_sha256"] = "a" * 64
    gen_rows[0]["failing_sentence_offset"] = 0
    gen_rows[0]["failing_sentence_length"] = 10
    gen_path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in gen_rows),
        encoding="utf-8",
    )
    res_missing = cli_mod.verify_written_dataset(out_dir)
    assert res_missing["generations_valid"] is False
    assert any("missing matching entry for call_id=" in err for err in res_missing["generations_errors"])


def test_udl08_stage5_resume_hashes_all_seven_core_modules() -> None:
    shas = compute_stage5_module_sha256s()
    assert set(shas.keys()) == {
        "render.py",
        "shape_templates.py",
        "rewrite.py",
        "stage5_pipeline.py",
        "world.py",
        "keys.py",
        "sealing.py",
    }
    assert set(STAGE5_HASHED_MODULES) == set(shas.keys())
    for val in shas.values():
        assert len(val) == 64

    base_record = {
        "engine": {"writer_kind": "mock", "model": "qwen3.6:35b", "model_digest": None, "ollama_version": None},
        "num_predict": 4096,
        "max_num_ctx": 9216,
        "module_sha256s": dict(shas),
    }
    _check_resume_environment_drift(
        base_record,
        writer_kind="mock",
        model_tag="qwen3.6:35b",
        model_digest=None,
        ollama_version=None,
        num_predict=4096,
        max_num_ctx=9216,
        current_module_sha256s=shas,
        check_ollama_version=False,
    )

    # Editing any of the 7 modules (e.g., sealing.py) or omitting keys from a legacy 3-module record is refused
    for mod in STAGE5_HASHED_MODULES:
        drifted = json.loads(json.dumps(base_record))
        drifted["module_sha256s"][mod] = "f" * 64
        with pytest.raises(Stage5ResumeEnvChangedError) as exc_drift:
            _check_resume_environment_drift(
                drifted,
                writer_kind="mock",
                model_tag="qwen3.6:35b",
                model_digest=None,
                ollama_version=None,
                num_predict=4096,
                max_num_ctx=9216,
                current_module_sha256s=shas,
                check_ollama_version=False,
            )
        assert f"module_sha256s.{mod}" in exc_drift.value.drifted_fields

    legacy_three = json.loads(json.dumps(base_record))
    legacy_three["module_sha256s"] = {k: shas[k] for k in ("render.py", "shape_templates.py", "rewrite.py")}
    with pytest.raises(Stage5ResumeEnvChangedError) as exc_legacy:
        _check_resume_environment_drift(
            legacy_three,
            writer_kind="mock",
            model_tag="qwen3.6:35b",
            model_digest=None,
            ollama_version=None,
            num_predict=4096,
            max_num_ctx=9216,
            current_module_sha256s=shas,
            check_ollama_version=False,
        )
    for missing_mod in ("stage5_pipeline.py", "world.py", "keys.py", "sealing.py"):
        assert f"module_sha256s.{missing_mod}" in exc_legacy.value.drifted_fields


# ---------------------------------------------------------------------------
# UDL04: Loopback HTTP transport guards (proxy bypass, 3xx redirect refusal,
#        strict URL validation, normalized /api/pull block, child proxy strip)
# ---------------------------------------------------------------------------


def test_udl04_loopback_url_validation_and_pull_normalization() -> None:
    assert require_loopback_ollama_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"

    bad_urls = [
        "https://127.0.0.1:11434",
        "file:///etc/passwd",
        "ftp://127.0.0.1:11434",
        "http://192.168.1.50:11434",
        "http://example.com:11434",
        "http://user:pass@127.0.0.1:11434",
        "http://127.0.0.1:0/api/tags",
        "http://127.0.0.1:70000/api/tags",
        "http://127.0.0.1:11434/api/tags?foo=bar",
        "http://127.0.0.1:11434/api/tags#frag",
        "http://127.0.0.1:11434/api/../pull",
        "http://127.0.0.1:11434/api/%2e%2e/pull",
        "http://127.0.0.1:11434/api\\pull",
        "http://127.0.0.1:11434/api/tags\r\nX-Header: 1",
    ]
    for bad in bad_urls:
        with pytest.raises(LoopbackUrlRefusalError) as exc_info:
            require_loopback_ollama_url(bad)
        assert isinstance(exc_info.value, ValueError)
        assert exc_info.value.code == "NON_LOOPBACK_URL"

    # Normalized /api/pull variants are blocked in both default_ollama_http_transport and GpuGuardMonitor
    guard = GpuGuardMonitor(grant_id="test", vram_halt_mib=26000, vram_probe=lambda: 0)
    guarded = guard.wrap_transport(lambda m, u, b: {})
    for pull_url in (
        "http://127.0.0.1:11434/api/pull",
        "http://127.0.0.1:11434/api/pull/",
        "http://127.0.0.1:11434/api//pull",
        "http://127.0.0.1:11434/api/%70ull",
    ):
        with pytest.raises(PullForbiddenRefusalError) as exc_pull:
            default_ollama_http_transport("POST", pull_url, {"name": "x"})
        assert exc_pull.value.code == "PULL_FORBIDDEN"
        with pytest.raises(PullForbiddenRefusalError):
            guarded("POST", pull_url, {"name": "x"})

    # rewrite.call_rewrite and stage5_pipeline endpoint guards reject non-loopback URLs
    with pytest.raises(LoopbackUrlRefusalError):
        call_rewrite(lambda m, u, b: {}, [{"role": "user", "content": "hi"}], base_url="http://192.168.1.9:11434")
    with pytest.raises(LoopbackUrlRefusalError):
        check_endpoints_partial_offload(lambda m, u, b: {}, owned_base_url="http://192.168.1.9:11434")
    with pytest.raises(LoopbackUrlRefusalError):
        unload_and_verify_default_endpoint_empty(lambda m, u, b: {}, default_base_url="https://127.0.0.1:11434")


def test_udl04_default_transport_ignores_proxies_and_refuses_3xx_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _TestHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/redir/"):
                code = int(self.path.split("/")[-1])
                self.send_response(code)
                self.send_header("Location", "http://192.0.2.1:80/exfil")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"version":"0.40.13"}')

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _TestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Unreachable proxy env vars MUST NOT intercept loopback traffic
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            monkeypatch.setenv(var, "http://127.0.0.1:1")
        resp = default_ollama_http_transport("GET", f"http://127.0.0.1:{port}/api/version")
        assert resp == {"version": "0.40.13"}

        # Every 3xx redirect code must be refused fail-closed with zero ResourceWarning
        for code in (301, 302, 303, 307, 308):
            with pytest.raises(LoopbackRedirectRefusalError) as exc_redir:
                default_ollama_http_transport("GET", f"http://127.0.0.1:{port}/redir/{code}")
            assert exc_redir.value.code == "REDIRECT_FORBIDDEN"
            assert f"HTTP {code}" in str(exc_redir.value)
    finally:
        server.shutdown()
        server.server_close()


def test_udl04_start_owned_ollama_server_strips_proxy_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.setenv(var, "http://127.0.0.1:9999")

    captured_env: dict[str, str] = {}

    class _FakeProc:
        pid = 54321
        returncode = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.returncode = 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def _fake_popen(cmd: Any, **kwargs: Any) -> _FakeProc:
        captured_env.update(kwargs["env"])
        return _FakeProc()

    srv = start_owned_ollama_server(
        http_transport=lambda m, u, b: {"version": "0.40.13"},
        popen_factory=_fake_popen,
        port=11497,
        pid_killer=lambda _pid: None,
    )
    try:
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
            assert var not in captured_env
    finally:
        srv.stop()


# ---------------------------------------------------------------------------
# UDL02: --dry / --dry-run zero-write guarantee and --write deprecation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dry_flag", ["--dry", "--dry-run"])
def test_udl02_default_dry_and_dry_run_write_zero_files_and_create_no_writer(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    dry_flag: str,
) -> None:
    def _forbid_writer(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Dry run must never construct a writer")

    monkeypatch.setattr(cli_mod, "MockWriter", _forbid_writer)
    monkeypatch.setattr(cli_mod, "OllamaWriter", _forbid_writer)

    out_dir = tmp_path / f"dry_target_{dry_flag.lstrip('-')}"
    # Works for both --writer mock and --writer ollama (without --grant-id)
    for writer_kind in ("mock", "ollama"):
        rc = cli_mod.main(
            ["--count", "2", "--seed", "20261030", "--writer", writer_kind, "--out-dir", str(out_dir), dry_flag]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["dry"] is True
        assert payload["mode"] == "default"
        assert payload["writer"] == writer_kind
        assert payload["scenarios"] == 2
        assert payload["renderings"] == 4
        assert payload["files_written"] == 0
        assert not out_dir.exists()


def test_udl02_stage5_dry_run_alias_and_incompatible_flag_rejections(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "stage5_dry_out"
    rc = cli_mod.main(
        [
            "--stage5",
            "--dry-run",
            "--count",
            "2",
            "--seed",
            "20261103",
            "--stage5-plan-seed",
            "20261103",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["dry"] is True
    assert doc["scenarios"] == 2
    assert not out_dir.exists()

    # Incompatible combinations exit 2
    dummy_file = tmp_path / "dummy.jsonl"
    dummy_file.write_text("", encoding="utf-8")
    dummy_dir = tmp_path / "dummy_dir"
    dummy_dir.mkdir()
    for bad_argv in (
        ["--dry", "--probe-only", str(dummy_file)],
        ["--dry-run", "--verify-written", str(dummy_dir)],
        ["--dry", "--recheck", str(dummy_dir)],
        ["--dry", "--diagnose-paired", str(dummy_dir)],
        ["--dry", "--paired-compare", str(dummy_dir), str(dummy_dir)],
        ["--dry", "--paired-seed-bank", str(dummy_file)],
        ["--write", "--dry"],
        ["--stage5-plan-seed", "42"],
        ["--stage5-redo-b"],
        ["--stage5-redo-rung"],
        ["--stage5-s-code"],
        ["--stage5-seed-bank", str(dummy_file)],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli_mod.main(bad_argv)
        assert exc_info.value.code == 2, bad_argv
        capsys.readouterr()


def test_udl02_write_flag_deprecated_and_hidden_from_help(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as help_exc:
        cli_mod.main(["--help"])
    assert help_exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "--dry-run" in help_out
    assert " --write " not in help_out

    out_dir = tmp_path / "legacy_write"
    rc = cli_mod.main(["--write", "--count", "1", "--seed", "20261030", "--out-dir", str(out_dir)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "--write is deprecated" in captured.err
    assert (out_dir / "build_summary.json").is_file()


# ---------------------------------------------------------------------------
# UDL07: Structured exception hierarchy, CLI exit codes, and --help sync
# ---------------------------------------------------------------------------


def test_udl07_all_custom_exceptions_inherit_udlab_error_with_structured_payloads() -> None:
    instances: list[UdlabError] = [
        UnknowableConstructionError("u err"),
        SealingError("seal err"),
        RenderCheckError("render err", check_id="c_test"),
        ForbiddenModelCallError("forbidden"),
        VramHaltError("vram halt"),
        LengthStopRefusalError("length stop"),
        MaxNumCtxRefusalError("REFUSED (MAX_NUM_CTX_CAP): over"),
        CtxOverCapRefusalError("c_ctx_over_cap: over"),
        Stage5PipelineError("STAGE5_X", "stage5 err"),
        Stage5SLtBStopError(scenario_id="s1", rendering_index=0, b_fault_rule_ids=[], s_fault_rule_ids=["r1"]),
        Stage5ResumeNoPlanSeedError(),
        Stage5ResumeAfterSLtBError(scenario_id="s1", rendering_index=0),
        Stage5RedoBSampledByRungError([("s1", 0)]),
        Stage5ResumeEnvChangedError(["num_predict"]),
        Stage5RungSampleShortError({"SAY_2": 0}),
        Stage5PartialOffloadError(endpoint="http://127.0.0.1:11434", model="qwen", size=100, size_vram=50),
        LoopbackUrlRefusalError("non-loopback"),
        LoopbackRedirectRefusalError("redirect"),
        PullForbiddenRefusalError("pull"),
        ModelMissingRefusalError("missing"),
        DigestMismatchRefusalError("mismatch"),
        TokenizerBlobPinRefusalError("blob"),
        GpuGrantRequiredError("grant"),
        ExactCountRequiredError("exact"),
    ]
    for err in instances:
        assert isinstance(err, UdlabError)
        payload = err.to_dict()
        assert set(payload.keys()) == {"code", "message", "hint", "exit_code"}
        assert isinstance(payload["code"], str) and payload["code"]
        assert isinstance(payload["message"], str) and payload["message"]
        assert isinstance(payload["hint"], str) and payload["hint"]
        assert payload["exit_code"] == 1
        cli_str = err.format_cli()
        assert "hint:" in cli_str


def test_udl07_cli_catches_all_safety_refusals_with_exit_1_and_validates_inputs_with_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. GPU_GRANT_REQUIRED escapes neither main() nor console_main() -> exit 1 + hint
    monkeypatch.delenv("UDLAB_GPU_GRANT_ID", raising=False)
    monkeypatch.delenv("UDLAB_LLAMA_TOKENIZE", raising=False)
    monkeypatch.delenv("UDLAB_WRITER_GGUF", raising=False)
    rc_grant = cli_mod.console_main(
        ["--count", "1", "--writer", "ollama", "--out-dir", str(tmp_path / "no_grant")]
    )
    err_grant = capsys.readouterr().err
    assert rc_grant == 1
    assert "REFUSED (GPU_GRANT_REQUIRED)" in err_grant
    assert "hint:" in err_grant

    # 2. EXACT_COUNT_REQUIRED -> exit 1 + hint
    rc_exact = cli_mod.console_main(
        ["--count", "1", "--writer", "ollama", "--grant-id", "g1", "--out-dir", str(tmp_path / "no_exact")]
    )
    err_exact = capsys.readouterr().err
    assert rc_exact == 1
    assert "REFUSED (EXACT_COUNT_REQUIRED)" in err_exact
    assert "hint:" in err_exact

    # 3. TOKENIZER_BLOB_PIN -> exit 1 + hint
    fake_tok = tmp_path / "llama-tokenize"
    fake_tok.write_bytes(b"")
    bad_blob = tmp_path / ("sha256-" + "0" * 64)
    bad_blob.write_bytes(b"GGUF")
    rc_pin = cli_mod.console_main(
        [
            "--count",
            "1",
            "--llama-tokenize",
            str(fake_tok),
            "--writer-gguf",
            str(bad_blob),
            "--out-dir",
            str(tmp_path / "bad_pin"),
        ]
    )
    err_pin = capsys.readouterr().err
    assert rc_pin == 1
    assert "REFUSED (TOKENIZER_BLOB_PIN)" in err_pin
    assert "hint:" in err_pin

    # 4. VRAM_HALT_EXCEEDED -> exit 1 + hint
    def _raise_vram(*args: Any, **kwargs: Any) -> Any:
        raise VramHaltError("REFUSED (VRAM_HALT_EXCEEDED): VRAM usage 27000 MiB exceeded halt ceiling")

    monkeypatch.setattr(cli_mod, "build_and_probe_dataset", _raise_vram)
    rc_vram = cli_mod.console_main(["--count", "1", "--out-dir", str(tmp_path / "vram_halt")])
    err_vram = capsys.readouterr().err
    assert rc_vram == 1
    assert "REFUSED (VRAM_HALT_EXCEEDED)" in err_vram
    assert "hint:" in err_vram

    # 5. MODEL_MISSING and DIGEST_MISMATCH raise structured UdlabError subclasses
    with pytest.raises(ModelMissingRefusalError) as exc_mm:
        verify_local_ollama_model_digest(
            base_url="http://127.0.0.1:11434",
            ollama_tag="qwen3.6:35b",
            expected_digest="a" * 64,
            http_transport=lambda m, u, b: {"models": []},
        )
    assert exc_mm.value.code == "MODEL_MISSING"

    with pytest.raises(DigestMismatchRefusalError) as exc_dm:
        verify_local_ollama_model_digest(
            base_url="http://127.0.0.1:11434",
            ollama_tag="qwen3.6:35b",
            expected_digest="a" * 64,
            http_transport=lambda m, u, b: {"models": [{"name": "qwen3.6:35b", "digest": "b" * 64}]},
        )
    assert exc_dm.value.code == "DIGEST_MISMATCH"

    # 6. Routine invalid inputs exit with usage code 2 (not 70)
    missing = str(tmp_path / "does_not_exist")
    for bad_argv in (
        ["--count", "0"],
        ["--count", "-5"],
        ["--vram-halt-mib", "0"],
        ["--max-retries", "-1"],
        ["--num-predict", "0"],
        ["--max-num-ctx", "100"],
        ["--server-port", "70000"],
        ["--recheck", missing],
        ["--verify-written", missing],
        ["--probe-only", missing],
        ["--paired-seed-bank", missing],
        ["--stage5", "--stage5-seed-bank", missing],
        ["--paired-compare", missing, missing],
        ["--diagnose-paired", missing],
    ):
        with pytest.raises(SystemExit) as usage_exc:
            cli_mod.console_main(bad_argv)
        assert usage_exc.value.code == 2, bad_argv
        capsys.readouterr()


def test_udl07_cli_help_documents_flags_defaults_alias_and_env_vars(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main(["--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    for expected_token in (
        "diagnose-paired",
        "--dry-run",
        "--short-circuit-dead-scenarios",
        "--presence-penalty",
        "20261030",
        "artifacts/r1_300",
        "UDLAB_PRIVATE_SEED",
        "UDLAB_GPU_GRANT_ID",
        "UDLAB_LLAMA_TOKENIZE",
        "UDLAB_WRITER_GGUF",
        "OLLAMA_MODELS",
        str(DEFAULT_WRITER_MAX_NUM_CTX),
    ):
        assert expected_token in help_text, f"Missing {expected_token!r} in --help"


def test_udl21_verify_sh_includes_ci_parity_checks() -> None:
    verify_sh = Path(__file__).resolve().parents[1] / "verify.sh"
    text = verify_sh.read_text(encoding="utf-8")
    assert "uv run ruff check src tests fuzz scripts" in text
    assert "npx --yes @dogfood-lab/atlas@1.28.0 check" in text
    assert "npm audit --audit-level=high" in text
    assert "uv run pytest" in text


def test_ci_workflow_pins_pip_audit_and_enforces_full_pr_coverage() -> None:
    ci_yml = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
    text = ci_yml.read_text(encoding="utf-8")
    # 06ee87c6: pip-audit and uv must both be pinned in CI.
    assert "uvx pip-audit==" in text
    assert "uvx pip-audit " not in text
    assert 'version: "0.13.5"' in text
    # 2aae7198 & 3ce50fd5: PR CI runs the full suite at 90% coverage without the 87% floor,
    # without `-m "not slow"`, without a 90-minute timeout, and uploads Codecov on same-repo PRs.
    assert "--cov-fail-under=90" in text
    assert "--cov-fail-under=87" not in text
    assert '-m "not slow"' not in text
    assert "timeout-minutes: 45" in text
    assert "|| 90" not in text
    assert "github.event.pull_request.head.repo.full_name == github.repository" in text


def test_conftest_slow_tests_registers_all_gate0_shards() -> None:
    conftest_py = Path(__file__).resolve().parents[1] / "tests" / "conftest.py"
    text = conftest_py.read_text(encoding="utf-8")
    assert "test_gate0_template_self_test_270_generated_scenarios[shard_{i}]" in text
    assert "for i in range(9)" in text

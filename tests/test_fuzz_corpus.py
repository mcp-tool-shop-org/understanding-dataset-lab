"""Cross-platform regression tests exercising the Atheris fuzz target and parser hardening."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from udlab_generator import (
    SealingError,
    check_not_in_key_order,
    run_shortcut_probe,
    verify_sealed_part,
)
from udlab_generator.cli import run_probe_only
from udlab_generator.render import _load_seed_bank_seeds
from udlab_generator.sealing import _deserialize_world

REPO_ROOT = Path(__file__).resolve().parents[1]
FUZZ_SCRIPT = REPO_ROOT / "fuzz" / "fuzz_understanding_dataset_lab.py"


def _load_fuzz_module():
    spec = importlib.util.spec_from_file_location("fuzz_understanding_dataset_lab", FUZZ_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fuzz_corpus_smoke_across_all_selectors() -> None:
    """Exercise TestOneInput across every selector and malformed input shape without Atheris installed."""
    fuzz_mod = _load_fuzz_module()
    test_one_input = fuzz_mod.TestOneInput

    # Empty input must be a fast no-op.
    test_one_input(b"")

    payloads: list[bytes] = [
        # Selector 0: modelfile parameters
        b"\x00PARAMETER temperature 0.7\nnum_ctx 8192\nstop \"<|end|>\"\n# comment\nbad_line\n",
        b"\x00temperature " + b"9" * 5000 + b"\n",
        # Selector 1: writer prompt requirements
        b"\x01HARD CONSTRAINTS (MANDATORY):\n- (bad_id) text\nINPUT SPECIFICATION:\n",
        b"\x01not a valid prompt",
        # Selector 2: prose checker (fast-fail + collect-all + template prefix)
        b"\x02Cara nervously opened [step 1] and F0.",
        b"\x02\xff\xfe\xfd",
        # Selector 3: sealed failing sentence slicer
        b"\x03\x00\x00\x05\x00hello world",
        b"\x03\xff\xff\xff\xffabc",
        # Selector 4: JSON dict -> refusal metadata + _deserialize_world
        b"\x04" + json.dumps({"checks_passed": False, "refusal_reasons": ["c_foo: event #1 kind=see"]}).encode("utf-8"),
        b"\x04" + json.dumps({"scenario_id": "s1", "objects": ["a"]}).encode("utf-8"),
        b"\x04{bad json",
        # Selector 5: run_probe_only + _load_seed_bank_seeds with invalid UTF-8 / JSON / schemas
        b"\x05\xff\xfeinvalid-utf8",
        b"\x05[1, 2, 3]\n",
        b"\x05" + json.dumps({"scenario_id": "s1", "prose": "hi", "questions": []}).encode("utf-8"),
        # Selector 6: run_shortcut_probe + check_not_in_key_order
        b"\x06" + json.dumps([{"scenario_id": "s1", "prose": "p", "questions": [], "perceptual_records": None}]).encode("utf-8"),
        b"\x06" + json.dumps([123, None]).encode("utf-8"),
        b"\x06" + json.dumps({"pass_index": "not_an_int"}).encode("utf-8"),
        # Selector 7: verify_sealed_part with corrupt files
        b"\x07\x80\x81not-json",
        b"\x07" + json.dumps([1, 2]).encode("utf-8"),
    ]

    # Run deterministic selector sweep across edge-case byte patterns.
    for selector_byte in range(8):
        for body in (b"", b"{}", b"[]", b"null", b"123", b"\xff\xfe\x00", b'{"a": null}'):
            test_one_input(bytes([selector_byte]) + body)

    for payload in payloads:
        test_one_input(payload)


def test_run_shortcut_probe_handles_empty_questions_and_rejects_malformed_rows() -> None:
    """Regression: empty questions must not crash max(), and malformed rows/null dicts raise ValueError."""
    report = run_shortcut_probe(
        [
            {
                "scenario_id": "scen_0000",
                "prose": "Eva entered room A.",
                "perceptual_records": None,
                "known_facts_by_agent": None,
                "questions": [],
            }
        ]
    )
    assert report.num_scenarios == 1
    assert report.num_renderings == 1

    with pytest.raises(ValueError, match="mapping"):
        run_shortcut_probe([123])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="Missing required field"):
        run_shortcut_probe([{"scenario_id": "scen_0000"}])

    with pytest.raises(ValueError, match="sequence"):
        run_shortcut_probe([{"scenario_id": "scen_0000", "prose": "hi", "questions": "bad"}])  # type: ignore[dict-item]


def test_run_probe_only_rejects_malformed_jsonl_with_sealing_error(tmp_path: Path) -> None:
    """Regression: run_probe_only raises SealingError on invalid UTF-8, invalid JSON, or non-object rows."""
    bad_utf8 = tmp_path / "bad_utf8.jsonl"
    bad_utf8.write_bytes(b"\xff\xfe\xfd\n")
    with pytest.raises(SealingError, match="Malformed sealed JSONL"):
        run_probe_only(bad_utf8)

    bad_json = tmp_path / "bad_json.jsonl"
    bad_json.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(SealingError, match="Malformed sealed JSONL"):
        run_probe_only(bad_json)

    non_obj = tmp_path / "non_obj.jsonl"
    non_obj.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(SealingError, match="JSON object"):
        run_probe_only(non_obj)

    bad_schema = tmp_path / "bad_schema.jsonl"
    bad_schema.write_text('{"scenario_id": "s1"}\n', encoding="utf-8")
    with pytest.raises(SealingError, match="Invalid sealed JSONL schema"):
        run_probe_only(bad_schema)


def test_sealing_and_seed_bank_parsers_raise_clean_domain_errors(tmp_path: Path) -> None:
    """Regression: _deserialize_world, verify_sealed_part, check_not_in_key_order, and _load_seed_bank_seeds raise clean errors."""
    with pytest.raises(SealingError, match="mapping"):
        _deserialize_world(["not", "a", "dict"])  # type: ignore[arg-type]

    with pytest.raises(SealingError, match="Malformed serialized world"):
        _deserialize_world({"scenario_id": "s1"})

    with pytest.raises(SealingError, match="pass_index"):
        check_not_in_key_order([{}], [{"pass_index": "bad", "questions": []}], {})

    with pytest.raises(SealingError, match="questions"):
        check_not_in_key_order([{}], [{"pass_index": 1, "questions": None}], {})

    pub_dir = tmp_path / "pub"
    seal_dir = tmp_path / "seal"
    pub_dir.mkdir()
    seal_dir.mkdir()
    (seal_dir / "keys.sealed.jsonl").write_bytes(b"{}\n")
    (seal_dir / "sealing.sealed.json").write_bytes(b"[1, 2]\n")
    (pub_dir / "items.jsonl").write_bytes(b"")
    (pub_dir / "part.json").write_bytes(b"{}")
    with pytest.raises(SealingError, match="JSON object"):
        verify_sealed_part(pub_dir, seal_dir)

    bad_seeds = tmp_path / "bad_seeds.json"
    bad_seeds.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="valid UTF-8 JSON"):
        _load_seed_bank_seeds(bad_seeds)

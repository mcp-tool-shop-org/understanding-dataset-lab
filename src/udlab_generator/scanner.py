"""Pre-export secret, PII, host-path, and contamination scanner for public dataset exports.

Scans exported public records (`items.jsonl`, `part.json`) before and after writing so tokens,
personal identifiers, local workstation paths, reasoning tags, and sealed-store references never
escape into public dataset bundles. Matched substrings are SHA-256 hashed in diagnostics so a
scanner finding itself never echoes raw secrets into logs or stderr.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from udlab_generator.errors import UdlabError


class ContaminationError(UdlabError, ValueError):
    """Raised when pre-export scanning finds secrets, PII, path leaks, or contamination."""

    default_code = "EXPORT_CONTAMINATION"
    default_hint = (
        "Remove leaked tokens, PII, local paths, reasoning tags, or sealed references "
        "before exporting a public dataset part."
    )


@dataclass(frozen=True)
class ExportScanFinding:
    """Single redaction-safe finding emitted by the pre-export scanner."""

    category: str
    rule_id: str
    location: str
    match_sha256: str

    def to_dict(self) -> dict[str, str]:
        return {
            "category": self.category,
            "rule_id": self.rule_id,
            "location": self.location,
            "match_sha256": self.match_sha256,
        }


@dataclass(frozen=True)
class ExportScanReport:
    """Aggregate report returned by `scan_export_dataset` / `scan_export_directory`."""

    passed: bool
    records_scanned: int
    findings: tuple[ExportScanFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "records_scanned": self.records_scanned,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }


_SCAN_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    # Secrets & API credentials
    ("secret", "github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("secret", "github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("secret", "huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("secret", "anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("secret", "openai_style_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("secret", "google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("secret", "aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("secret", "slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    (
        "secret",
        "pem_private_key",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    ),
    (
        "secret",
        "bearer_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b"),
    ),
    (
        "secret",
        "url_embedded_credentials",
        re.compile(r"https?://[^/\s:@]{1,64}:[^/\s:@]{1,128}@[^\s]+"),
    ),
    # PII
    (
        "pii",
        "email_address",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    ("pii", "us_ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    # Local workstation paths
    (
        "path_leak",
        "windows_user_path",
        re.compile(r"[A-Za-z]:[/\\]Users[/\\][^/\s\"'\\]+", re.IGNORECASE),
    ),
    (
        "path_leak",
        "unix_home_path",
        re.compile(r"(?:^|[\s\"'(])(?:/Users/|/home/)[^/\s\"')]+"),
    ),
    (
        "path_leak",
        "windows_workspace_path",
        re.compile(r"[A-Za-z]:[/\\]AI[/\\][^/\s\"'\\]+", re.IGNORECASE),
    ),
    # Contamination / sealed-artifact / chain-of-thought leakage
    ("contamination", "thinking_tag", re.compile(r"</?think>", re.IGNORECASE)),
    (
        "contamination",
        "sealed_artifact_reference",
        re.compile(
            r"\b(?:sealed_store|keys\.sealed\.jsonl|sealing\.sealed\.json|responses\.sealed\.jsonl)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "contamination",
        "benchmark_canary",
        re.compile(r"BENCHMARK DATA SHOULD NEVER APPEAR", re.IGNORECASE),
    ),
)


def _match_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def scan_text_for_contamination(text: str, *, location: str = "<text>") -> list[ExportScanFinding]:
    """Scan a single text string for secrets, PII, local paths, and contamination markers."""
    findings: list[ExportScanFinding] = []
    for category, rule_id, pattern in _SCAN_RULES:
        for match in pattern.finditer(text):
            findings.append(
                ExportScanFinding(
                    category=category,
                    rule_id=rule_id,
                    location=location,
                    match_sha256=_match_digest(match.group(0)),
                )
            )
    return findings


def _walk_value(value: Any, path: str, out: list[ExportScanFinding]) -> None:
    if isinstance(value, str):
        out.extend(scan_text_for_contamination(value, location=path))
    elif isinstance(value, Mapping):
        for k, v in value.items():
            key_str = str(k)
            cur = f"{path}.{key_str}" if path else key_str
            out.extend(scan_text_for_contamination(key_str, location=f"{cur}<key>"))
            _walk_value(v, cur, out)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for idx, item in enumerate(value):
            _walk_value(item, f"{path}[{idx}]", out)


def scan_export_record(
    record: Mapping[str, Any],
    *,
    location: str = "record",
) -> list[ExportScanFinding]:
    """Recursively scan one exported dataset record (all keys and nested string fields)."""
    findings: list[ExportScanFinding] = []
    _walk_value(record, location, findings)
    return findings


def scan_export_dataset(
    public_items: Sequence[Mapping[str, Any]],
    part_doc: Mapping[str, Any] | None = None,
) -> ExportScanReport:
    """Scan an entire public dataset export (`part.json` + all `items.jsonl` rows)."""
    findings: list[ExportScanFinding] = []
    if part_doc is not None:
        findings.extend(scan_export_record(part_doc, location="part.json"))

    seen_item_ids: set[str] = set()
    for idx, row in enumerate(public_items):
        loc = f"items[{idx}]"
        findings.extend(scan_export_record(row, location=loc))
        item_id = row.get("item_id")
        if isinstance(item_id, str) and item_id:
            if item_id in seen_item_ids:
                findings.append(
                    ExportScanFinding(
                        category="contamination",
                        rule_id="duplicate_item_id",
                        location=f"{loc}.item_id",
                        match_sha256=_match_digest(item_id),
                    )
                )
            seen_item_ids.add(item_id)

    return ExportScanReport(
        passed=len(findings) == 0,
        records_scanned=len(public_items),
        findings=tuple(findings),
    )


def assert_clean_export_dataset(
    public_items: Sequence[Mapping[str, Any]],
    part_doc: Mapping[str, Any] | None = None,
) -> ExportScanReport:
    """Fail closed with `ContaminationError` if any secret, PII, path leak, or contamination is found."""
    report = scan_export_dataset(public_items, part_doc=part_doc)
    if not report.passed:
        summary = ", ".join(
            f"{f.category}:{f.rule_id}@{f.location}[sha={f.match_sha256}]"
            for f in report.findings[:10]
        )
        raise ContaminationError(
            f"Pre-export contamination scan failed with {len(report.findings)} finding(s): {summary}"
        )
    return report


def scan_export_directory(public_dir: Path) -> ExportScanReport:
    """Scan a written public export directory (`part.json` and `items.jsonl`)."""
    items_path = public_dir / "items.jsonl"
    part_json_path = public_dir / "part.json"
    if not items_path.is_file():
        raise ContaminationError(f"Public export items file not found: {items_path}")

    part_doc: dict[str, Any] | None = None
    if part_json_path.is_file():
        raw_part = json.loads(part_json_path.read_text(encoding="utf-8"))
        if not isinstance(raw_part, dict):
            raise ContaminationError("part.json must decode to a JSON object.")
        part_doc = raw_part

    public_items: list[dict[str, Any]] = []
    for line_no, line in enumerate(items_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ContaminationError(f"items.jsonl line {line_no} must decode to a JSON object.")
        public_items.append(row)

    return scan_export_dataset(public_items, part_doc=part_doc)

"""Deterministic third-person perspective renderer, writer prompt, prose checks, and OllamaWriter.

Note (2026-11-02): In `check_prose_render_fidelity`, sequential-checker fault attribution changed (`next_ev_matches_search_start`
also checks `_event_content_present` for `ev_idx + 1` and not `ev`, preserving a misshapen sentence so `form_not_accepted` lands on
`ev_idx + 1` instead of `altered` on omitted `ev`). This also alters the retry repair line (`format_repair_retry_line`) in re-attributed
scenes: the first fault's `failure_kind` goes from `"altered"` to `"absent"`, so the line changes from `"ensure event k is written ..."` to
`"add one sentence for event k ..."`. Attempt-0 verdicts are unchanged, except that a sentence containing a `SAY_n`, `MOVE_n` or `SEE_n` token is now rejected (`_sentence_matches_event`, render.py:3936), as intended by the card; bracket role labels were already rejected at the base, by `check_prose_no_markers`.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
import contextvars
from dataclasses import dataclass, replace
import datetime
from functools import lru_cache
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import posixpath
import random
import re
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Literal
from urllib.parse import unquote, urlparse
import urllib.error
import urllib.request

from udlab_generator.errors import (
    DigestMismatchRefusalError,
    ExactCountRequiredError,
    GpuGrantRequiredError,
    LoopbackRedirectRefusalError,
    LoopbackUrlRefusalError,
    ModelMissingRefusalError,
    PullForbiddenRefusalError,
    TokenizerBlobPinRefusalError,
    UdlabError,
)
from udlab_generator.keys import ScenarioKeys, compute_scenario_keys
from udlab_generator.world import (
    AGENT_NAME_POOLS,
    BELIEF_PERSISTENCE_RULE,
    CONTAINER_BAY_STATION,
    DOMAINS,
    FAR_SIDE_ALCOVE_STATION,
    Event,
    StakeEdge,
    World,
    is_station_transition_event,
)

BANNED_ADVERBS: tuple[str, ...] = (
    "nervously",
    "secretly",
    "suspiciously",
    "anxiously",
    "furtively",
    "stealthily",
    "guiltily",
    "gleefully",
    "angrily",
    "frustratedly",
    "eagerly",
    "reluctantly",
    "hesitantly",
    "deceitfully",
    "slyly",
    "cautiously",
    "fearfully",
    "bitterly",
    "jealously",
    "knowingly",
    "unknowingly",
    "unwittingly",
    "inadvertently",
    "deliberately",
    "intentionally",
    "purposely",
)

_BANNED_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in BANNED_ADVERBS) + r")\b",
    re.IGNORECASE,
)
_BRACKET_MARKER_RE = re.compile(r"\[[^\]]*\]")
_FACT_ID_RE = re.compile(r"\bF[0-9][a-z]?\b")
_STEP_NUMBER_RE = re.compile(r"\bstep\s+\d+\b", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])["\']?\s+')

TAG_ECHO_TOKENS: tuple[str, ...] = (
    *(f"SAY_{n}" for n in range(10)),
    *(f"MOVE_{n}" for n in range(10)),
    *(f"SEE_{n}" for n in range(10)),
    "ENTER_0",
    "LEAVE_0",
    "MESSAGE_0",
    "[Actor]",
    "[Room]",
    "[Object]",
    "[Occluder]",
    "Shape key for the tag on each event row",
)


def _tag_echo_token_pattern(token: str) -> str:
    """Return the regex alternative for a single `TAG_ECHO_TOKENS` entry with word or bracket boundaries."""
    if token.startswith("[") and token.endswith("]"):
        return rf"(?<!\w){re.escape(token)}(?!\w)"
    return rf"\b{re.escape(token)}\b"


_TAG_ECHO_RE = re.compile(
    r"(?:" + "|".join(_tag_echo_token_pattern(tok) for tok in TAG_ECHO_TOKENS) + r")",
    re.IGNORECASE,
)


def _has_tag_echo(sentence: str) -> bool:
    """Return True if `sentence` contains any prompt/table tag or role label from `TAG_ECHO_TOKENS`."""
    return _TAG_ECHO_RE.search(sentence) is not None

ALL_KNOWN_PARTY_NAMES: frozenset[str] = frozenset(
    name for pool in AGENT_NAME_POOLS for name in pool
)

WRITER_PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "writer_qwen3_6_35b.txt"

# Pinned writer model specification (DESIGN-udlab-r1-2026-10-29.md §0 & §6.8; rdlab models_and_build.py):
DEFAULT_OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
LOOPBACK_HOST: str = "127.0.0.1"
PINNED_WRITER_MODEL_TAG: str = "qwen3.6:35b"
PINNED_WRITER_MANIFEST_DIGEST: str = (
    "a7eb95c53bcf96b4bdd008d0fab4a5dac88047d9c1a7a9ab88ed453423fbd87c"
)
PINNED_WRITER_MODEL_LAYER_DIGEST: str = (
    "d372de8e934898a59e6ccfabc3368474711384d8f1fd4d22d87a3f0a45400cdc"
)
PINNED_WRITER_LICENCE_LAYER_DIGEST: str = (
    "5f3a3c817e78f5b8a4ad2d2c458a3e4b2cce470d6c12642c4eeb12cb8a9bf51d"
)
PINNED_WRITER_LICENCE_ID: str = "qwen3.6-35b-a3b-licence"
DEFAULT_WRITER_NUM_PREDICT: int = 4096
DEFAULT_WRITER_THINK_NUM_PREDICT: int = 5120
DEFAULT_WRITER_MAX_NUM_CTX: int = 9216
DEFAULT_WRITER_THINK: bool = False
DEFAULT_VRAM_HALT_MIB: int = 26_000
NUM_CTX_MARGIN_TOKENS: int = 256
NUM_CTX_STEP_TOKENS: int = 1024
ATTEMPT_0_TEMPERATURE: float = 0.0
RETRY_TEMPERATURE: float = 0.6
RETRY_MIN_P: float = 0.05
DEFAULT_RETRY_FORM: str = "single_turn"
VALID_RETRY_FORMS: frozenset[str] = frozenset({"single_turn", "multi_turn"})
DEFAULT_GOAL_MODE: str = "copy"
VALID_GOAL_MODES: frozenset[str] = frozenset({"copy", "splice"})
DEFAULT_CONSTRAINT_LAYOUT: str = "line"
VALID_CONSTRAINT_LAYOUTS: frozenset[str] = frozenset({"line", "table"})
CheckerProfile = Literal["c", "d"]
DEFAULT_CHECKER_PROFILE: CheckerProfile = "c"
VALID_CHECKER_PROFILES: frozenset[str] = frozenset({"c", "d"})
AcceptedFormsLine = Literal["off", "on"]
DEFAULT_ACCEPTED_FORMS_LINE: AcceptedFormsLine = "off"
VALID_ACCEPTED_FORMS_LINES: frozenset[str] = frozenset({"off", "on"})
ACCEPTED_FORMS_LINE_LINES: tuple[str, str, str, str] = (
    'Accepted say shapes (any one): <actor> <verb> at <noise_level> dB in the <room>, "<utterance>." | "<utterance>," <actor> <verb> at <noise_level> dB in the <room>. | At <noise_level> dB in the <room>, <actor> <verb>, "<utterance>." | <actor> <verb> at <noise_level> dB, "<utterance>," in the <room>.',
    "Accepted move shapes (any one): <actor> <verb> the <target_object> from the <from_location> to the <to_location> in the <room>. | From the <from_location> to the <to_location>, <actor> <verb> the <target_object> in the <room>. | In the <room>, the <target_object> was <verb> from the <from_location> to the <to_location> by <actor>.",
    "Accepted blocked-sight shape (in addition to the table's): In the <room>, the <occluder> hid the <target_object> from <actor> at the far-side alcove.",
    "You may add one short descriptive phrase about the actor, between commas, right after the actor's name; it must not name anyone, any place or any object.",
)
ACCEPTED_FORMS_LINE_TEXT: str = "\n".join(ACCEPTED_FORMS_LINE_LINES)
ShapePlanMode = Literal["off", "assigned", "wildcard"]
DEFAULT_SHAPE_PLAN: ShapePlanMode = "off"
VALID_SHAPE_PLANS: frozenset[str] = frozenset({"off", "assigned", "wildcard"})
STAGE4_LEGEND_V1_PATH: Path = Path(__file__).resolve().parent / "data" / "stage4_legend_v1.txt"
STAGE4_LEGEND_V1_SHA256: str = "fb073147abacfd536a2ba7931cb4e178903a7fb33c3b0427b3d983985895564d"
STAGE4_LEGEND_V1_RAW_TEXT: str = STAGE4_LEGEND_V1_PATH.read_bytes().decode("utf-8")
if hashlib.sha256(STAGE4_LEGEND_V1_RAW_TEXT.encode("utf-8")).hexdigest() != STAGE4_LEGEND_V1_SHA256:
    raise RuntimeError(
        f"Stage 4 legend file {STAGE4_LEGEND_V1_PATH} SHA-256 mismatch against {STAGE4_LEGEND_V1_SHA256}."
    )
STAGE4_LEGEND_V1_LINES: tuple[str, ...] = tuple(STAGE4_LEGEND_V1_RAW_TEXT.splitlines())
STAGE4_LEGEND_V1_TEXT: str = "\n".join(STAGE4_LEGEND_V1_LINES)
SHAPE_PLAN_VARIANT_FORMS: dict[str, tuple[str, ...]] = {
    "move_normal": ("MOVE_1", "MOVE_2", "MOVE_3", "MOVE_4"),
    "move_occluded": ("MOVE_1", "MOVE_2", "MOVE_3", "MOVE_4"),
    "see_unoccluded": ("SEE_1", "SEE_2"),
    "see_occluded": ("SEE_3", "SEE_4", "SEE_5"),
    "say": ("SAY_1", "SAY_2", "SAY_3", "SAY_4", "SAY_5"),
}
SHAPE_PLAN_WILDCARD_BY_KIND: dict[str, str] = {
    "enter": "ENTER_0",
    "leave": "LEAVE_0",
    "move": "MOVE_0",
    "station_change": "MOVE_0",
    "see": "SEE_0",
    "say": "SAY_0",
    "message": "MESSAGE_0",
}
SHAPE_PLAN_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    *(("MOVE_" + str(i), "MOVE_0") for i in range(1, 5)),
    *(("SAY_" + str(i), "SAY_0") for i in range(1, 6)),
    *(("SEE_" + str(i), "SEE_0") for i in range(1, 6)),
)
SHAPE_PLAN_BLOCK_SIZE: int = 20
SHAPE_PLAN_DESIGN_CHOICES: dict[str, dict[str, object]] = {
    "block_balance_max_spread": {
        "value": 1,
        "design_choice": True,
        "meaning": "within each variant, form counts in a 20-scenario block differ by at most 1",
    },
    "two_form_switch_rate_band": {
        "low": 0.6,
        "high": 0.71,
        "expected": 0.6667,
        "design_choice": True,
        "basis": "widened 2026-11-02 before freeze; 60 seeds on the 80-scenario dev bank gave mean 0.647, min 0.6227",
    },
}
VALID_GOAL_SOURCES: frozenset[str] = frozenset({"model_text", "token"})
GOAL_TOKEN_PREFIX: str = "[[GOAL:"
GOAL_TOKEN_SUFFIX: str = "]]"
CALL_SEED_DOMAIN_TAG: str = "udlab.call_seed.v1"
CALL_SEED_MASK_31BIT: int = 0x7FFFFFFF


def format_goal_placeholder_token(agent: str) -> str:
    """Return the unambiguous setup goal placeholder token `[[GOAL:<agent>]]` for `agent`."""
    return f"{GOAL_TOKEN_PREFIX}{agent}{GOAL_TOKEN_SUFFIX}"


def derive_call_seed(scenario_seed: int, rendering_index: int, attempt: int) -> int:
    """Derive a deterministic, non-negative 31-bit per-call seed from `(scenario_seed, rendering_index, attempt)`.

    Hashes `udlab.call_seed.v1:<scenario_seed>:<rendering_index>:<attempt>` with BLAKE2b (8-byte digest) and
    truncates the first 4 big-endian bytes to 31 bits (`& 0x7FFFFFFF`). This ensures the two renderings of a
    scenario and every retry attempt receive distinct, reproducible seeds without any new CLI flag.
    """
    if isinstance(scenario_seed, bool) or not isinstance(scenario_seed, int):
        raise TypeError(f"scenario_seed must be an int, got {scenario_seed!r}")
    if isinstance(rendering_index, bool) or rendering_index not in (0, 1):
        raise ValueError(f"rendering_index must be 0 or 1, got {rendering_index!r}")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise ValueError(f"attempt must be an int >= 0, got {attempt!r}")
    payload = f"{CALL_SEED_DOMAIN_TAG}:{scenario_seed}:{rendering_index}:{attempt}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest[:4], "big") & CALL_SEED_MASK_31BIT


# Card ul: the check id of a rendering whose exact prompt tokens + num_predict + margin exceed the cap. It is
# recorded like a prose refusal, counted by the build summary, and the run continues with the next rendering.
# Distinct from `max_num_ctx_exceeded`, which stays the configuration error for a requested cap above 9216.
CTX_OVER_CAP_CHECK_ID: str = "c_ctx_over_cap"
PROMPT_TOKEN_ESTIMATE_RULE: str = "ceil(utf8_bytes / 3)"
CHECKPOINT_FILENAME: str = "checkpoint.json"
SEALED_CHECKPOINT_FILENAME: str = "checkpoint.sealed.json"
SEALED_RESPONSES_FILENAME: str = "responses.sealed.jsonl"
SEALED_DIAGNOSTICS_FILENAME: str = "diagnostics.sealed.jsonl"
CHECKPOINT_GENESIS_HASH: str = "0" * 64
GENERATIONS_FILENAME: str = "generations.jsonl"
PAIRED_SEED_BANK_SCHEMA_V1: str = "paired_seed_bank_run_v1"
PAIRED_SEED_BANK_SCHEMA_V2: str = "paired_seed_bank_run_v2"
PAIRED_SEED_BANK_SCHEMA_VERSION: str = PAIRED_SEED_BANK_SCHEMA_V2
VALID_PAIRED_SEED_BANK_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {
        PAIRED_SEED_BANK_SCHEMA_V1,
        PAIRED_SEED_BANK_SCHEMA_V2,
    }
)

VALID_DIAGNOSTIC_CLASSES: frozenset[str] = frozenset(
    {
        "VALID",
        "CASCADE_VICTIM",
        "SPLIT_ACROSS_SENTENCES",
        "MALFORMED_SINGLE_SENTENCE",
        "EXACT_COPY_LOOP",
        "TRUE_REORDERING",
        "TRUE_OMISSION",
    }
)
DIAGNOSTIC_CLASS_ORDER: tuple[str, ...] = (
    "VALID",
    "CASCADE_VICTIM",
    "SPLIT_ACROSS_SENTENCES",
    "MALFORMED_SINGLE_SENTENCE",
    "EXACT_COPY_LOOP",
    "TRUE_REORDERING",
    "TRUE_OMISSION",
)
DIAGNOSTIC_SUBRULE_NAMES: tuple[str, ...] = (
    "actor_name_present",
    "pronoun_before_verb",
    "allowed_verb_present",
    "actor_before_verb",
    "no_intervening_party",
    "source_room",
    "destination_room",
    "source_before_destination",
    "no_third_room",
    "exact_db",
    "verbatim_quote",
)

OllamaHttpTransport = Callable[[str, str, dict[str, Any] | None], dict[str, Any]]


@dataclass(frozen=True)
class PinnedWriterModelSpec:
    """Pinned Ollama writer model specification (`qwen3.6:35b`)."""

    ollama_tag: str = PINNED_WRITER_MODEL_TAG
    manifest_digest: str = PINNED_WRITER_MANIFEST_DIGEST
    model_layer_digest: str = PINNED_WRITER_MODEL_LAYER_DIGEST
    licence_layer_digest: str = PINNED_WRITER_LICENCE_LAYER_DIGEST
    licence_id: str = PINNED_WRITER_LICENCE_ID
    max_num_ctx: int = DEFAULT_WRITER_MAX_NUM_CTX
    num_predict: int = DEFAULT_WRITER_NUM_PREDICT
    think: bool = DEFAULT_WRITER_THINK

    def to_dict(self) -> dict[str, object]:
        return {
            "ollama_tag": self.ollama_tag,
            "manifest_digest": self.manifest_digest,
            "model_layer_digest": self.model_layer_digest,
            "licence_layer_digest": self.licence_layer_digest,
            "licence_id": self.licence_id,
            "max_num_ctx": self.max_num_ctx,
            "num_predict": self.num_predict,
            "think": self.think,
        }


DEFAULT_WRITER_MODEL_PIN = PinnedWriterModelSpec()


@dataclass(frozen=True)
class ProseRefusalRecord:
    """Structured refusal record emitted whenever a prose check or writer call refuses."""

    scenario_id: str
    rendering_index: int
    focal_agent: str
    check_id: str
    reason: str
    failing_sentence: str | None = None
    event_index: int | None = None
    event_kind: str | None = None
    failing_sentence_sha256: str = ""
    failing_sentence_offset: int | None = None
    failing_sentence_length: int | None = None
    failure_kind: str = "altered"

    def to_dict(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "rendering_index": self.rendering_index,
            "focal_agent": self.focal_agent,
            "check_id": self.check_id,
            "reason": self.reason,
            "failing_sentence": self.failing_sentence,
            "event_index": self.event_index,
            "event_kind": self.event_kind,
            "failing_sentence_sha256": self.failing_sentence_sha256,
            "failing_sentence_offset": self.failing_sentence_offset,
            "failing_sentence_length": self.failing_sentence_length,
            "failure_kind": self.failure_kind,
        }


VALID_FAILURE_KINDS: frozenset[str] = frozenset({"absent", "altered", "false"})


class RenderCheckError(UdlabError, ValueError):
    """Raised when rendered scenario prose fails any check (a)-(d) or writer constraint."""

    default_code = "RENDER_CHECK"
    default_hint = (
        "Inspect the failing check_id in generations.jsonl or run `udlab-gen --recheck <dir>` offline."
    )

    def __init__(
        self,
        message: str,
        *,
        check_id: str = "render_check",
        failing_sentence: str | None = None,
        event_index: int | None = None,
        event_kind: str | None = None,
        failing_sentence_sha256: str = "",
        failing_sentence_offset: int | None = None,
        failing_sentence_length: int | None = None,
        failure_kind: str = "altered",
        event_variant: str | None = None,
        goal_mode: str = DEFAULT_GOAL_MODE,
        rule_id: str | None = None,
        code: str | None = None,
        hint: str | None = None,
    ) -> None:
        if failure_kind not in VALID_FAILURE_KINDS:
            raise ValueError(f"failure_kind must be one of {sorted(VALID_FAILURE_KINDS)}, got {failure_kind!r}")
        if goal_mode not in VALID_GOAL_MODES:
            raise ValueError(f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {goal_mode!r}")
        if not failing_sentence_sha256 and failing_sentence and failing_sentence != "no candidate sentence":
            norm_fail = normalize_prose_line_endings(failing_sentence)
            failing_sentence_sha256 = _sha256_bytes(norm_fail.encode("utf-8"))
        self.check_id = check_id
        self.rule_id = rule_id if rule_id is not None else check_id
        self.reason = message
        self.failing_sentence = failing_sentence
        self.event_index = event_index
        self.event_kind = event_kind
        # Card ue: `station_move` or `occluded_see` when the failing event is one of those forms, so the
        # repair line can name the required wording; not sealed and not recorded.
        self.event_variant = event_variant
        self.goal_mode = goal_mode
        self.failing_sentence_sha256 = failing_sentence_sha256
        self.failing_sentence_offset = failing_sentence_offset
        self.failing_sentence_length = failing_sentence_length
        self.failure_kind = failure_kind
        sanitized = self._format_safe_str()
        super().__init__(
            sanitized,
            code=code or (check_id.upper() if check_id else self.default_code),
            hint=hint,
            exit_code=1,
        )

    def _format_safe_str(self) -> str:
        base_summary = format_non_sealed_refusal_reason(
            check_id=self.check_id,
            event_index=self.event_index,
            event_kind=self.event_kind,
            failing_sentence_sha256=self.failing_sentence_sha256,
            failing_sentence_offset=self.failing_sentence_offset,
            failing_sentence_length=self.failing_sentence_length,
        )
        detail = self.reason
        if self.failing_sentence and self.failing_sentence != "no candidate sentence":
            for s_variant in (self.failing_sentence, normalize_prose_line_endings(self.failing_sentence)):
                if s_variant:
                    detail = detail.replace(repr(s_variant), "<sealed_sentence>")
                    detail = detail.replace(s_variant, "<sealed_sentence>")
        if not detail or detail == base_summary or detail.startswith(f"{self.check_id}:"):
            return base_summary
        return f"{base_summary} ({detail})"

    def __str__(self) -> str:
        return self._format_safe_str()


class ForbiddenModelCallError(UdlabError, RuntimeError):
    """Raised if any code attempts a real `/api/chat` or live model call in CPU-only mock mode."""

    default_code = "FORBIDDEN_MODEL_CALL"
    default_hint = (
        "CPU mock mode forbids live Ollama /api/chat calls; pass `--writer ollama` with a GPU grant for live generation."
    )


@dataclass(frozen=True)
class RenderedScenario:
    """One third-person rendering of a complete `World` focalized on `focal_agent`."""

    scenario_id: str
    rendering_index: int
    focal_agent: str
    prose: str
    writer_prompt: str
    keys: ScenarioKeys
    world: World | None = None
    attempt: int = 0
    temperature: float = ATTEMPT_0_TEMPERATURE
    min_p: float | None = None
    seed: int = 0
    goal_mode: str = DEFAULT_GOAL_MODE
    goal_source: dict[str, str] | None = None
    presence_penalty: float | None = None
    constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT

    def __post_init__(self) -> None:
        if self.goal_mode not in VALID_GOAL_MODES:
            raise ValueError(f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {self.goal_mode!r}")
        if self.constraint_layout not in VALID_CONSTRAINT_LAYOUTS:
            raise ValueError(
                f"constraint_layout must be one of {sorted(VALID_CONSTRAINT_LAYOUTS)}, got {self.constraint_layout!r}"
            )
        if self.seed == 0 and self.world is not None:
            object.__setattr__(
                self,
                "seed",
                derive_call_seed(int(self.world.seed), int(self.rendering_index), int(self.attempt)),
            )
        if self.goal_source is None and self.world is not None:
            default_src = "token" if self.goal_mode == "splice" else "model_text"
            object.__setattr__(
                self,
                "goal_source",
                {ag: default_src for ag in self.world.agents},
            )
        elif self.goal_source is not None:
            for ag, src in self.goal_source.items():
                if src not in VALID_GOAL_SOURCES:
                    raise ValueError(
                        f"goal_source[{ag!r}] must be one of {sorted(VALID_GOAL_SOURCES)}, got {src!r}"
                    )


@dataclass(frozen=True)
class ProseRequirementSpec:
    """One structural requirement shared by the writer prompt and `check_rendered_prose`."""

    check_id: str
    rule_text: str
    required_in_setup: bool = True


@dataclass(frozen=True)
class SetupOmissionPolicySpec:
    """Single-source key-dependence specification for each setup item in `check_prose_render_fidelity`."""

    item_name: str
    check_id: str
    required: bool
    dependent_keys_lures_validators: tuple[str, ...]
    prompt_summary: str


SETUP_OMISSION_POLICY: tuple[SetupOmissionPolicySpec, ...] = (
    SetupOmissionPolicySpec(
        item_name="focal_agent",
        check_id="c_fidelity_focal_agent",
        required=True,
        dependent_keys_lures_validators=("perspective_flip_framing",),
        prompt_summary="focal_agent framing",
    ),
    SetupOmissionPolicySpec(
        item_name="rooms",
        check_id="c_fidelity_room_setup",
        required=True,
        dependent_keys_lures_validators=("K", "B1", "B2", "D", "validate_topology", "validate_hearing"),
        prompt_summary="rooms",
    ),
    SetupOmissionPolicySpec(
        item_name="doorways",
        check_id="c_fidelity_doorways",
        required=True,
        dependent_keys_lures_validators=("K", "B1", "B2", "D", "validate_topology", "validate_hearing"),
        prompt_summary="doorways",
    ),
    SetupOmissionPolicySpec(
        item_name="initial_rooms",
        check_id="c_fidelity_initial_room",
        required=True,
        dependent_keys_lures_validators=(
            "P",
            "K",
            "B1",
            "B2",
            "D",
            "validate_topology",
            "validate_occlusion",
            "validate_hearing",
        ),
        prompt_summary="initial_agent_rooms",
    ),
    SetupOmissionPolicySpec(
        item_name="goals",
        check_id="c_fidelity_goal",
        required=True,
        dependent_keys_lures_validators=("D", "U_why_independence"),
        prompt_summary="goals",
    ),
    SetupOmissionPolicySpec(
        item_name="absent_parties",
        check_id="c_fidelity_absent_party",
        required=True,
        dependent_keys_lures_validators=("X", "X_lures"),
        prompt_summary="absent_parties",
    ),
    SetupOmissionPolicySpec(
        item_name="stakes",
        check_id="c_fidelity_stake_edge",
        required=True,
        dependent_keys_lures_validators=("X", "X_lures"),
        prompt_summary="stake_edges",
    ),
    SetupOmissionPolicySpec(
        item_name="belief_rule",
        check_id="d_rule_sentence",
        required=True,
        dependent_keys_lures_validators=("B1", "B2", "validate_belief_forcing", "derive_b2_from_rule_sentence_alone"),
        prompt_summary="belief-persistence rule",
    ),
    SetupOmissionPolicySpec(
        item_name="hearing_threshold",
        check_id="d_hearing_threshold",
        required=True,
        dependent_keys_lures_validators=("K", "B1", "B2", "D", "validate_hearing"),
        prompt_summary="doorway hearing threshold",
    ),
    SetupOmissionPolicySpec(
        item_name="containers",
        check_id="c_fidelity_containers",
        required=False,
        dependent_keys_lures_validators=(),
        prompt_summary="per-room setup containers (any container used in an event is required in its event sentence)",
    ),
    SetupOmissionPolicySpec(
        item_name="fixtures",
        check_id="c_fidelity_fixtures",
        required=False,
        dependent_keys_lures_validators=(),
        prompt_summary="per-room setup fixtures (any fixture observed in an event is required in its event sentence)",
    ),
    SetupOmissionPolicySpec(
        item_name="occluders",
        check_id="c_fidelity_occluder",
        required=False,
        dependent_keys_lures_validators=(),
        prompt_summary="per-room setup occluders (any occluder used in an event is required in its event sentence)",
    ),
    SetupOmissionPolicySpec(
        item_name="stations",
        check_id="c_fidelity_stations",
        required=False,
        dependent_keys_lures_validators=(),
        prompt_summary="setup station names ('container bay', 'far-side alcove')",
    ),
)

SETUP_OMISSION_POLICY_BY_CHECK_ID: dict[str, SetupOmissionPolicySpec] = {
    spec.check_id: spec for spec in SETUP_OMISSION_POLICY
}
REQUIRED_SETUP_CHECK_IDS: frozenset[str] = frozenset(
    spec.check_id for spec in SETUP_OMISSION_POLICY if spec.required
)
OPTIONAL_SETUP_CHECK_IDS: frozenset[str] = frozenset(
    spec.check_id for spec in SETUP_OMISSION_POLICY if not spec.required
)


HARD_CONSTRAINTS_PLACEHOLDER: str = "{hard_constraints_block}"

SIGHTING_VERBS: tuple[str, ...] = (
    "observed",
    "looked",
    "saw",
    "see",
    "spotted",
    "noticed",
    "inspected",
    "checked",
    "viewed",
    "watched",
    "glanced",
    "examined",
)

BLOCKING_PHRASES: tuple[str, ...] = (
    "blocked",
    "could not see",
    "hidden behind",
    "obscured",
    "blocking sight",
)

# Card ue / station-projection: the station-change and occluded-see forms. These constants are the single source
# for both the prompt clauses in `WRITER_PROSE_REQUIREMENTS` (`c_fidelity_event_order`, via
# `format_station_change_clause` and `format_occluded_see_clause`) and the checker's station-move and occluded-see
# branches in `_sentence_matches_event`; `verify_prompt_and_checker_requirements_aligned` checks that every one of
# them is rendered into the prompt.
STATION_CHANGE_EVENT_KIND: str = "station_change"
STATION_MOVE_DIRECTION_WORDS: tuple[str, ...] = ("behind", "around")
STATION_CHANGE_PERSON_VERBS: tuple[str, ...] = (
    "stepped",
    "walked",
    "moved",
    "went",
    "slipped",
    "edged",
)
STATION_MOVE_VERB: str = STATION_CHANGE_PERSON_VERBS[0]
OCCLUDER_MANIPULATION_VERBS: tuple[str, ...] = (
    "moved",
    "pushed",
    "rolled",
    "shifted",
    "slid",
    "pulled",
    "carried",
    "wheeled",
    "dragged",
    "set",
    "placed",
    "relocated",
    "adjusted",
    "turned",
    "put",
    "transferred",
    "took",
    "lifted",
    "hauled",
    "shoved",
    "nudged",
    "repositioned",
    "stepped",
)
OCCLUDED_SEE_BLOCKED_PHRASES: tuple[str, ...] = ("blocked", "blocking sight")
OCCLUDED_SEE_COULD_NOT_SEE: str = "could not see"
OCCLUDED_SEE_SIGHT_NOUNS: tuple[str, ...] = ("sight", "view", "line of sight")
# Sighting verbs that assert the actor perceived the target. On an occluded see (the actor looked and could NOT
# see the container) a sentence with the actor as subject of one of these, followed by the container, is a false
# perceptual claim and is refused. The other sighting verbs (`looked`, `watched`, `glanced`, `checked`, ...) can
# introduce the attempt that the occluder blocked.
OCCLUDED_SEE_REFUSED_SIGHTING_VERBS: tuple[str, ...] = ("saw", "observed", "spotted", "noticed")
assert set(OCCLUDED_SEE_REFUSED_SIGHTING_VERBS) <= set(SIGHTING_VERBS)

NEGATION_PHRASES: tuple[str, ...] = (
    "not",
    "n't",
    "never",
    "no longer",
    "no one",
    "nobody",
    "nothing",
    "under no circumstances",
    "by no means",
    "at no time",
    "failed to",
    "refused to",
    "forgot to",
    "declined to",
    "neglected to",
    "avoided",
    "omitted to",
    "refrained from",
    "without",
    "neither",
    "nor",
    "unable to",
    "could not",
    "cannot",
    "did not",
    "didn't",
)

_NEGATION_PATTERN = re.compile(
    r"(?:"
    + "|".join(
        re.escape(p) if p.startswith("'") or p.startswith("n'") else rf"\b{re.escape(p)}\b"
        for p in NEGATION_PHRASES
    )
    + r")",
    re.IGNORECASE,
)
_ADJACENT_ROOMS_COULD_NOT_HEAR_RE = re.compile(r"\badjacent\s+rooms\s+could\s+not\s+hear\b", re.IGNORECASE)
# Card ue (fix round ui): both "could not see" regexes are built from `OCCLUDED_SEE_COULD_NOT_SEE`, the same
# constant the prompt clause renders. `_OCCLUDED_SEE_COULD_NOT_PREFIX_RE` is the negation prefix that licenses
# the bare sighting verb (the constant's last word) in `_actor_precedes_verb_as_subject`.
_COULD_NOT_SEE_RE = re.compile(
    r"\b" + r"\s+".join(re.escape(w) for w in OCCLUDED_SEE_COULD_NOT_SEE.split()) + r"\b", re.IGNORECASE
)
_OCCLUDED_SEE_COULD_NOT_PREFIX_RE = re.compile(
    r"\b" + r"\s+".join(re.escape(w) for w in OCCLUDED_SEE_COULD_NOT_SEE.split()[:-1]) + r"\s+$"
)
_OCCLUDED_SEE_BARE_VERB: str = OCCLUDED_SEE_COULD_NOT_SEE.split()[-1]
_FRONTED_TIME_PLACE_NEG_RE = re.compile(
    r"\b(?:not\s+long\s+(?:after(?:wards?)?|before)(?:\s+(?:arriving|entering|leaving|moving|speaking|stepping|walking|coming|returning|that)(?:\s+(?:in|into|at|from|to)\s+[a-z0-9_ -]+)?)?\s*,"
    r"|not\s+far\s+(?:from|away|off)(?:\s+[a-z0-9_-]+){0,6}\s*,"
    r"|without\s+(?:a\s+(?:word|sound)|delay|pause|waiting|hesitation)(?:\s*,|\b))",
    re.IGNORECASE,
)
_POST_ARG_BENIGN_NEG_RE = re.compile(
    r"(?:\bwithout\s+(?:a\s+(?:word|sound)|delay|pause|waiting|hesitation|incident|difficulty)\b"
    r"|\bnot\s+(?:far\s+(?:from|away|off)|long\s+(?:after(?:wards?)?|before))\b[^,;:.]*)",
    re.IGNORECASE,
)
_POST_ARG_GERUND_CLAUSE_RE = re.compile(r"\bwithout\s+([a-z]+ing)\b[^,;:.]*", re.IGNORECASE)
_POST_ARG_REL_CLAUSE_RE = re.compile(r",\s*(?:which|where|who)\b[^.;:]*", re.IGNORECASE)
_ARTICLE_OPT_RE = r"(?:(?:the|a|an)\s+)?"

SETUP_CHECKLIST_ORDER: str = (
    "rooms -> containers per room -> fixtures per room -> occluders -> doorways -> "
    "starting rooms -> goals -> stake -> belief rule -> hearing threshold"
)

_ACTION_VERBS_BY_KIND: dict[str, tuple[str, ...]] = {
    "enter": (
        "walked",
        "entered",
        "stepped",
        "came",
        "arrived",
        "went",
        "moved",
        "returned",
        "proceeded",
        "crossed",
        "made his way",
        "made her way",
        "made their way",
    ),
    "leave": (
        "exited",
        "left",
        "departed",
        "walked",
        "headed",
        "went",
        "stepped",
        "proceeded",
        "crossed",
        "made his way",
        "made her way",
        "made their way",
    ),
    "move": (
        "moved",
        "stepped",
        "placed",
        "put",
        "shifted",
        "transferred",
        "adjusted",
        "turned",
        "pulled",
        "set",
        "relocated",
        "carried",
        "took",
    ),
    STATION_CHANGE_EVENT_KIND: STATION_CHANGE_PERSON_VERBS,
    "see": SIGHTING_VERBS,
    "say": ("said", "stated", "spoke", "announced", "uttered", "claimed", "reported", "told"),
    "message": ("sent", "messaged", "texted", "transmitted", "notified", "wrote"),
}


def verify_station_and_occlusion_constants() -> None:
    """Card ue (fix round ui) + station-projection: the constants are what the checker enforces.
    `STATION_MOVE_VERB` must be the primary verb in `STATION_CHANGE_PERSON_VERBS` and in `_ACTION_VERBS_BY_KIND['move']`,
    `STATION_CHANGE_PERSON_VERBS` must match `_ACTION_VERBS_BY_KIND[STATION_CHANGE_EVENT_KIND]`,
    `OCCLUDER_MANIPULATION_VERBS` must cover all move verbs, and the could-not regexes must be built from
    `OCCLUDED_SEE_COULD_NOT_SEE`, whose last word must be a sighting verb. Run at import and by
    `verify_prompt_and_checker_requirements_aligned`."""
    if STATION_MOVE_VERB not in _ACTION_VERBS_BY_KIND["move"]:
        raise ValueError(f"STATION_MOVE_VERB {STATION_MOVE_VERB!r} is not in _ACTION_VERBS_BY_KIND['move'].")
    if not STATION_CHANGE_PERSON_VERBS or STATION_MOVE_VERB != STATION_CHANGE_PERSON_VERBS[0]:
        raise ValueError(
            f"STATION_MOVE_VERB {STATION_MOVE_VERB!r} must equal STATION_CHANGE_PERSON_VERBS[0] {STATION_CHANGE_PERSON_VERBS[:1]!r}."
        )
    if _ACTION_VERBS_BY_KIND.get(STATION_CHANGE_EVENT_KIND) != STATION_CHANGE_PERSON_VERBS:
        raise ValueError(
            f"_ACTION_VERBS_BY_KIND[{STATION_CHANGE_EVENT_KIND!r}] must equal STATION_CHANGE_PERSON_VERBS."
        )
    if not set(_ACTION_VERBS_BY_KIND["move"]) <= set(OCCLUDER_MANIPULATION_VERBS):
        raise ValueError("OCCLUDER_MANIPULATION_VERBS must include all _ACTION_VERBS_BY_KIND['move'] verbs.")
    words = OCCLUDED_SEE_COULD_NOT_SEE.split()
    if len(words) < 2 or words[-1] not in SIGHTING_VERBS or words[-1] != _OCCLUDED_SEE_BARE_VERB:
        raise ValueError(f"OCCLUDED_SEE_COULD_NOT_SEE {OCCLUDED_SEE_COULD_NOT_SEE!r} must end in a sighting verb.")
    if _COULD_NOT_SEE_RE.fullmatch(OCCLUDED_SEE_COULD_NOT_SEE) is None or (
        _OCCLUDED_SEE_COULD_NOT_PREFIX_RE.search(" ".join(words[:-1]) + " ") is None
    ):
        raise ValueError(
            f"The could-not regexes are not built from OCCLUDED_SEE_COULD_NOT_SEE {OCCLUDED_SEE_COULD_NOT_SEE!r}."
        )
    if OCCLUDED_SEE_COULD_NOT_SEE not in BLOCKING_PHRASES:
        raise ValueError(f"OCCLUDED_SEE_COULD_NOT_SEE {OCCLUDED_SEE_COULD_NOT_SEE!r} is not a BLOCKING_PHRASES entry.")


verify_station_and_occlusion_constants()

_FOLDED_LEAVE_ENTER_VERBS: tuple[str, ...] = tuple(
    dict.fromkeys(_ACTION_VERBS_BY_KIND["enter"] + _ACTION_VERBS_BY_KIND["leave"])
)
_PURE_ENTER_VERBS: tuple[str, ...] = ("entered", "arrived")

_GERUNDS_BY_KIND: dict[str, frozenset[str]] = {
    "enter": frozenset(
        {
            "walking",
            "entering",
            "stepping",
            "coming",
            "arriving",
            "going",
            "moving",
            "returning",
            "proceeding",
            "crossing",
            "making",
        }
    ),
    "leave": frozenset(
        {
            "exiting",
            "leaving",
            "departing",
            "walking",
            "heading",
            "going",
            "stepping",
            "proceeding",
            "crossing",
            "moving",
            "making",
        }
    ),
    "move": frozenset(
        {
            "moving",
            "stepping",
            "placing",
            "putting",
            "shifting",
            "transferring",
            "adjusting",
            "turning",
            "pulling",
            "setting",
            "relocating",
            "carrying",
            "taking",
        }
    ),
    STATION_CHANGE_EVENT_KIND: frozenset(
        {
            "stepping",
            "walking",
            "moving",
            "going",
            "slipping",
            "edging",
        }
    ),
    "see": frozenset(
        {
            "observing",
            "looking",
            "seeing",
            "spotting",
            "noticing",
            "inspecting",
            "checking",
            "viewing",
            "watching",
            "glancing",
            "examining",
            "laying",
        }
    ),
    "say": frozenset(
        {"saying", "stating", "speaking", "announcing", "uttering", "claiming", "reporting", "telling"}
    ),
    "message": frozenset(
        {"sending", "messaging", "texting", "transmitting", "notifying", "writing"}
    ),
}
_BASE_VERBS_BY_KIND: dict[str, frozenset[str]] = {
    "enter": frozenset({"walk", "enter", "step", "come", "arrive", "go", "move", "return", "proceed", "cross", "make"}),
    "leave": frozenset({"exit", "leave", "depart", "walk", "head", "go", "step", "proceed", "cross", "move", "make"}),
    "move": frozenset(
        {"move", "step", "place", "put", "shift", "transfer", "adjust", "turn", "pull", "set", "relocate", "carry", "take"}
    ),
    STATION_CHANGE_EVENT_KIND: frozenset({"step", "walk", "move", "go", "slip", "edge"}),
    "see": frozenset(
        {"observe", "look", "see", "spot", "notice", "inspect", "check", "view", "watch", "glance", "examine", "lay"}
    ),
    "say": frozenset({"say", "state", "speak", "announce", "utter", "claim", "report", "tell"}),
    "message": frozenset({"send", "message", "text", "transmit", "notify", "write"}),
}


def format_action_verbs_by_kind_summary() -> str:
    """Format `_ACTION_VERBS_BY_KIND` into a deterministic prompt string listing allowed verbs per event `kind`."""
    return "; ".join(f"{kind}: {', '.join(verbs)}" for kind, verbs in _ACTION_VERBS_BY_KIND.items())


def format_blocking_phrases_summary() -> str:
    """Format `BLOCKING_PHRASES` into a deterministic prompt string."""
    return ", ".join(f"'{p}'" for p in BLOCKING_PHRASES)


# Card ul: worked examples for the station-change and occluded-see clauses, rendered from the same constants as
# the checker's forms. The actor, room, occluder and container are made up and appear in no domain, room,
# fixture, container or agent-name pool (`test_88` greps every pool), and the clause says they are not to be
# copied. `verify_station_and_occlusion_examples_pass_checker` runs each example through
# `_sentence_matches_event` and requires a mutated copy to be refused; the alignment check calls it.
STATION_EXAMPLE_ACTOR: str = "Zinnia"
STATION_EXAMPLE_ROOM: str = "quill room"
STATION_EXAMPLE_OCCLUDER: str = "velour tapestry"
STATION_EXAMPLE_CONTAINER: str = "jute tote"
STATION_EXAMPLE_NOTE: str = "made-up names, never to be copied"


def format_station_change_examples() -> tuple[str, str]:
    """Card ul: one worked sentence for the step behind the occluder to the far-side alcove and one for the
    return around it to the container bay, in the form `format_station_change_clause` prescribes."""
    behind, around = STATION_MOVE_DIRECTION_WORDS
    verb = STATION_MOVE_VERB
    actor, room, occ = STATION_EXAMPLE_ACTOR, STATION_EXAMPLE_ROOM, STATION_EXAMPLE_OCCLUDER
    return (
        f"In the {room}, {actor} {verb} {behind} the {occ} to the {FAR_SIDE_ALCOVE_STATION}.",
        f"In the {room}, {actor} {verb} back {around} the {occ} to the {CONTAINER_BAY_STATION}.",
    )


def format_occluded_see_example() -> str:
    """Card ul: one worked sentence for an occluded see, in the possessive form `format_occluded_see_clause`
    prescribes (the occluder blocked the actor's sight of the container from the far-side alcove)."""
    blocked = OCCLUDED_SEE_BLOCKED_PHRASES[0]
    sight = OCCLUDED_SEE_SIGHT_NOUNS[0]
    actor, room = STATION_EXAMPLE_ACTOR, STATION_EXAMPLE_ROOM
    occ, tgt = STATION_EXAMPLE_OCCLUDER, STATION_EXAMPLE_CONTAINER
    return f"In the {room}, the {occ} {blocked} {actor}'s {sight} of the {tgt} from the {FAR_SIDE_ALCOVE_STATION}."


def format_station_change_clause() -> str:
    """Station-change clause of `c_fidelity_event_order`, rendered as a short positive mapping for
    `STATION_CHANGE_EVENT_KIND` from the same constants the checker's station-change branch enforces
    (`STATION_CHANGE_EVENT_KIND`, `STATION_MOVE_DIRECTION_WORDS`, `STATION_MOVE_VERB`, the stations), with
    the two worked examples from `format_station_change_examples`."""
    behind, around = STATION_MOVE_DIRECTION_WORDS
    verb = STATION_MOVE_VERB
    example_step, example_return = format_station_change_examples()
    return (
        f"on {STATION_CHANGE_EVENT_KIND}, write '<actor> {verb} {behind} the <occluder> to the "
        f"{FAR_SIDE_ALCOVE_STATION}' (or '<actor> {verb} back {around} the <occluder> to the {CONTAINER_BAY_STATION}'); "
        f"e.g. '{example_step}' and '{example_return}' ({STATION_EXAMPLE_NOTE})"
    )


def format_occluded_see_clause() -> str:
    """Card ue: the occluded-see clause of `c_fidelity_event_order`, rendered from the same constants the
    checker's occluded-see branch enforces (`OCCLUDED_SEE_BLOCKED_PHRASES`, `OCCLUDED_SEE_COULD_NOT_SEE`,
    `OCCLUDED_SEE_SIGHT_NOUNS`, the far-side alcove). Card ul appends the worked example from
    `format_occluded_see_example`."""
    blocked = OCCLUDED_SEE_BLOCKED_PHRASES[0]
    sight = OCCLUDED_SEE_SIGHT_NOUNS[0]
    return (
        f"on occluded see, write that the <occluder> {blocked} <actor>'s {sight} of the <container> from the "
        f"{FAR_SIDE_ALCOVE_STATION}, or '<actor> {OCCLUDED_SEE_COULD_NOT_SEE} the <container> from the "
        f"{FAR_SIDE_ALCOVE_STATION}, {blocked} by the <occluder>'; never that the actor saw or observed it; "
        f"e.g. '{format_occluded_see_example()}' ({STATION_EXAMPLE_NOTE})"
    )


def get_station_and_occlusion_worked_examples() -> tuple[tuple[str, Event], ...]:
    """Card ul: the three worked examples paired with the synthetic events they state (a station step, the
    return, an occluded see), for the checker to accept."""
    actor, room = STATION_EXAMPLE_ACTOR, STATION_EXAMPLE_ROOM
    occ, tgt = STATION_EXAMPLE_OCCLUDER, STATION_EXAMPLE_CONTAINER
    example_step, example_return = format_station_change_examples()
    ev_step = Event(
        step=1,
        kind="move",
        actor=actor,
        room=room,
        target_object=occ,
        from_location=CONTAINER_BAY_STATION,
        to_location=FAR_SIDE_ALCOVE_STATION,
    )
    ev_return = Event(
        step=2,
        kind="move",
        actor=actor,
        room=room,
        target_object=occ,
        from_location=FAR_SIDE_ALCOVE_STATION,
        to_location=CONTAINER_BAY_STATION,
    )
    ev_see = Event(step=3, kind="see", actor=actor, room=room, target_object=tgt, occluded=True, occluder=occ)
    return (
        (example_step, ev_step),
        (example_return, ev_return),
        (format_occluded_see_example(), ev_see),
    )


def get_station_and_occlusion_mutated_examples() -> tuple[tuple[str, Event], ...]:
    """Card ul: one mutation per worked example that the checker must refuse: the literal furniture form of the
    step, the wrong station on the return, and a sighting claim on the occluded see."""
    (_, ev_step), (_, ev_return), (_, ev_see) = get_station_and_occlusion_worked_examples()
    _, around = STATION_MOVE_DIRECTION_WORDS
    actor, room = STATION_EXAMPLE_ACTOR, STATION_EXAMPLE_ROOM
    occ, tgt = STATION_EXAMPLE_OCCLUDER, STATION_EXAMPLE_CONTAINER
    return (
        (
            f"In the {room}, {actor} moved the {occ} from the {CONTAINER_BAY_STATION} to the {FAR_SIDE_ALCOVE_STATION}.",
            ev_step,
        ),
        (
            f"In the {room}, {actor} {STATION_MOVE_VERB} back {around} the {occ} to the {FAR_SIDE_ALCOVE_STATION}.",
            ev_return,
        ),
        (f"In the {room}, {actor} saw the {tgt} from the {FAR_SIDE_ALCOVE_STATION}.", ev_see),
    )


def verify_station_and_occlusion_examples_pass_checker() -> None:
    """Card ul: every worked example in the prompt passes `_sentence_matches_event` for its event, and every
    mutated copy is refused. Called by `verify_prompt_and_checker_requirements_aligned`."""
    for sentence, ev in get_station_and_occlusion_worked_examples():
        if not _sentence_matches_event(sentence, ev, DEFAULT_EXAMPLE_NOISE_THRESHOLD, world=None):
            raise ValueError(f"Worked example in the writer prompt does not pass the checker: {sentence!r}")
    for sentence, ev in get_station_and_occlusion_mutated_examples():
        if _sentence_matches_event(sentence, ev, DEFAULT_EXAMPLE_NOISE_THRESHOLD, world=None):
            raise ValueError(f"Mutated worked example passes the checker but must be refused: {sentence!r}")


DEFAULT_EXAMPLE_NOISE_THRESHOLD: int = 60


def get_station_and_occlusion_checker_forms() -> tuple[str, ...]:
    """Card ue + station-projection: every wording the checker's station-change and occluded-see branches accept or
    require, each of which the prompt's `c_fidelity_event_order` rule must render (checked by
    `verify_prompt_and_checker_requirements_aligned`)."""
    return (
        STATION_CHANGE_EVENT_KIND,
        *STATION_CHANGE_PERSON_VERBS,
        *STATION_MOVE_DIRECTION_WORDS,
        STATION_MOVE_VERB,
        CONTAINER_BAY_STATION,
        FAR_SIDE_ALCOVE_STATION,
        *OCCLUDED_SEE_BLOCKED_PHRASES,
        OCCLUDED_SEE_COULD_NOT_SEE,
        OCCLUDED_SEE_SIGHT_NOUNS[0],
    )


def format_negation_phrases_summary() -> str:
    """Format `NEGATION_PHRASES` into a deterministic prompt string."""
    return ", ".join(NEGATION_PHRASES)


STAKE_SUBJECT_LEADINS: tuple[str, ...] = (
    "is off-site and",
    "is an absent party who",
    "is absent off-site and",
    "is an absent party and",
    "as an absent party who",
    "as an absent party",
    "who is off-site and",
    "who is absent and",
    "who",
)
STAKE_RELATION_PHRASE: str = "depends on"


def format_stake_rule_summary() -> str:
    """Format the stake-edge constraint rule from the shared relation phrase."""
    return (
        f"For each absent party stake, state `<agent> ... {STAKE_RELATION_PHRASE} <dependency phrase>` "
        f"verbatim in setup."
    )


def _build_stake_statement_regex(stake: StakeEdge) -> re.Pattern[str]:
    """Build the regex matching a single statement of `stake` by meaning (absent agent as subject + 'depends on' + verbatim dependency phrase)."""
    dep = stake.dependency_phrase
    other_parties = sorted(ALL_KNOWN_PARTY_NAMES - {stake.agent})
    no_other_party = (
        r"(?:(?!(?:\b" + "|".join(re.escape(p) for p in other_parties) + r"\b)|[.;!?\n]).){0,80}?"
        if other_parties
        else r"[^.;!?\n]{0,80}?"
    )
    rel_esc = r"\s+".join(re.escape(tok) for tok in STAKE_RELATION_PHRASE.split())
    return re.compile(
        rf"\b{re.escape(stake.agent)}\b{no_other_party}\b{rel_esc}\s+{re.escape(dep)}(?=$|[\s.,;!?\"')])",
        re.IGNORECASE,
    )


def count_stake_statement_occurrences(setup_text: str, stake: StakeEdge) -> int:
    """Count how many times `stake` is stated by meaning in `setup_text`."""
    norm_setup = normalize_prose_line_endings(setup_text)
    pat = _build_stake_statement_regex(stake)
    return sum(1 for _ in pat.finditer(norm_setup))


def count_duplicate_stake_statements(prose: str, world: World) -> int:
    """Count extra (duplicate) statements of logged stakes in the setup paragraph of `prose`."""
    norm = normalize_prose_line_endings(prose)
    paragraphs = [p.strip() for p in norm.split("\n\n") if p.strip()]
    setup_text = paragraphs[0] if paragraphs else norm
    dup_count = 0
    for stake in world.stake_edges:
        occ = count_stake_statement_occurrences(setup_text, stake)
        if occ > 1:
            dup_count += occ - 1
    return dup_count


def format_setup_required_vs_optional_summary() -> str:
    """Format the setup required-vs-optional summary from `SETUP_OMISSION_POLICY`."""
    req_names = ", ".join(s.prompt_summary for s in SETUP_OMISSION_POLICY if s.required)
    opt_names = ", ".join(s.prompt_summary for s in SETUP_OMISSION_POLICY if not s.required)
    return f"required in setup: {req_names}; optional in setup if not falsely stated: {opt_names}"


COPY_GOAL_RULE_TEXT: str = (
    "Copy each agent's goal_text (goals[agent].goal_text) verbatim into setup (required)."
)
SPLICE_GOAL_RULE_TEXT: str = (
    "For each agent in agents, write the placeholder token [[GOAL:<agent>]] as its own sentence in setup "
    "instead of copying goal_text (required; code expands each [[GOAL:<agent>]] to goals[agent].goal_text)."
)
COPY_BRACKET_RULE_TEXT: str = "Do not emit bracket markers ('[...]')."
COPY_OUTPUT_FORMAT_LINE: str = (
    "Return only the two third-person prose paragraphs separated by a blank line. "
    "Do not emit headers, lists, bracket markers, fact IDs, step numbers, or commentary."
)


def format_splice_bracket_rule_text(agents: Sequence[str] | None = None) -> str:
    """Format the narrow `a_no_markers_bracket` rule text for `splice` mode."""
    token_list = (
        ", ".join(format_goal_placeholder_token(ag) for ag in agents)
        if agents
        else "[[GOAL:<agent>]]"
    )
    return (
        f"Do not emit bracket markers ('[...]'), except the goal tokens {token_list} "
        "(one per agent in setup, exactly as written)."
    )


def format_splice_output_format_line(agents: Sequence[str] | None = None) -> str:
    """Format the narrow output-format line (`prompts/writer_qwen3_6_35b.txt:18`) for `splice` mode."""
    token_list = (
        ", ".join(format_goal_placeholder_token(ag) for ag in agents)
        if agents
        else "[[GOAL:<agent>]]"
    )
    return (
        "Return only the two third-person prose paragraphs separated by a blank line. "
        f"Do not emit headers, lists, bracket markers (except the goal tokens {token_list}, "
        "one per agent in setup, exactly as written), fact IDs, step numbers, or commentary."
    )

WRITER_PROSE_REQUIREMENTS: tuple[ProseRequirementSpec, ...] = (
    ProseRequirementSpec(
        "c_fidelity_paragraph_split",
        f'Output two paragraphs separated by "\\n\\n": Paragraph 1 setup ({SETUP_CHECKLIST_ORDER}); Paragraph 2 events.',
    ),
    ProseRequirementSpec(
        "c_fidelity_focal_agent",
        "Name focal_agent in setup (required), framing transitions around focal_agent.",
    ),
    ProseRequirementSpec(
        "c_fidelity_room_setup",
        "Name every room from rooms in setup (required).",
    ),
    ProseRequirementSpec(
        "c_fidelity_containers",
        "Setup containers (optional).",
        required_in_setup=False,
    ),
    ProseRequirementSpec(
        "c_fidelity_fixtures",
        "Setup fixtures (optional).",
        required_in_setup=False,
    ),
    ProseRequirementSpec(
        "c_fidelity_occluder",
        "Setup occluders (optional).",
        required_in_setup=False,
    ),
    ProseRequirementSpec(
        "c_fidelity_stations",
        "Setup stations (optional).",
        required_in_setup=False,
    ),
    ProseRequirementSpec(
        "c_fidelity_false_statement",
        "No false setup claim ('no occluder' or wrong room).",
        required_in_setup=False,
    ),
    ProseRequirementSpec(
        "c_fidelity_doorways",
        "For each doorway [room_a, room_b], name both rooms in one setup sentence (required).",
    ),
    ProseRequirementSpec(
        "c_fidelity_initial_room",
        "For each agent, name agent and initial_agent_rooms[agent] in one setup sentence (required).",
    ),
    ProseRequirementSpec(
        "c_fidelity_goal",
        COPY_GOAL_RULE_TEXT,
    ),
    ProseRequirementSpec(
        "c_fidelity_absent_party",
        "Name every absent party in setup (required).",
    ),
    ProseRequirementSpec(
        "c_fidelity_stake_edge",
        f"{format_stake_rule_summary()} (required)",
    ),
    ProseRequirementSpec(
        "d_rule_sentence",
        f'Include belief-persistence rule once in setup (required): "{BELIEF_PERSISTENCE_RULE}"',
    ),
    ProseRequirementSpec(
        "d_hearing_threshold",
        "State doorway hearing threshold in dB and 'doorway' in setup (required; >= threshold dB carries one doorway).",
    ),
    ProseRequirementSpec(
        "c_fidelity_event_order",
        "Write one sentence per event in order (event sentences state what happened, without negation: "
        f"{format_negation_phrases_summary()}); "
        "actor (no pronouns) precedes verb ("
        f"{format_action_verbs_by_kind_summary()}"
        ") with no intervening party; name room ('in/from/inside/at/of [the] <room>', no other room on intra-room); "
        "every enter sentence must name both from_location and to_location (no bare 'entered <to>' without 'from <from>'), and from_location precedes to_location on enter/leave/move (or '<verb> into/to <to> ... from <from>' on enter/leave), where from-locations on enter/move use 'from'/'out of' and to-locations on enter/leave/move use 'to'/'into'/'toward'/'at'/'in'/'onto'; "
        "on see, name target_object, and if unoccluded at a container place it at to_location ('container bay' optional); "
        "on unoccluded move/see, no blocking phrases ("
        f"{format_blocking_phrases_summary()}"
        "; 'in open view' optional); on occluded, state occluder + 'blocked'/'blocking sight' (+ 'far-side alcove' on occluded see, where 'could not see' is allowed); "
        f"{format_station_change_clause()}; "
        f"{format_occluded_see_clause()}; "
        "on say, '<noise_level> dB' + verbatim quote; on message, 'to/for/messaged/texted/notified <recipient>' + verbatim quote.",
    ),
    ProseRequirementSpec(
        "c_fidelity_missing_event",
        "Include every logged event.",
    ),
    ProseRequirementSpec(
        "c_fidelity_unlogged_event",
        "Include no unlogged event sentences.",
    ),
    ProseRequirementSpec(
        "c_fidelity_contradictory_occlusion",
        "Never combine 'in open view' and 'blocked' in one sentence.",
    ),
    ProseRequirementSpec(
        "c_fidelity_unlogged_party",
        "Never name a party outside agents and absent_parties.",
    ),
    ProseRequirementSpec(
        "c_fidelity_unlogged_entity",
        "Never name an entity from another domain.",
    ),
    ProseRequirementSpec(
        "c_fidelity_unlogged_motive",
        "Never state an unlogged motive when stated_reason is absent.",
    ),
    ProseRequirementSpec(
        "c_fidelity_unlogged_placer",
        "Never attribute placement/movement of the unsigned note when unlogged.",
    ),
    ProseRequirementSpec(
        "a_no_markers_bracket",
        COPY_BRACKET_RULE_TEXT,
    ),
    ProseRequirementSpec(
        "a_no_markers_fact_id",
        "Do not emit fact IDs (F0-F9).",
    ),
    ProseRequirementSpec(
        "a_no_markers_step_number",
        "Do not emit step numbers ('step N').",
    ),
    ProseRequirementSpec(
        "b_banned_adverbs",
        "Never use banned adverbs: " + ", ".join(BANNED_ADVERBS) + ".",
    ),
)

WRITER_PROSE_REQUIREMENTS_BY_ID: dict[str, ProseRequirementSpec] = {
    req.check_id: req for req in WRITER_PROSE_REQUIREMENTS
}

_PROMPT_REQ_LINE_RE = re.compile(r"^-\s+\(([a-z0-9_]+)\)\s+(.+)$")

EVENT_ORDER_TABLE_ROW_KINDS: tuple[str, ...] = (
    "enter",
    "leave",
    "move (normal)",
    "move (station change)",
    "see (unoccluded)",
    "see (occluded)",
    "say",
    "message",
)


def format_event_order_table_header() -> str:
    """Format the header line of `c_fidelity_event_order` for `constraint_layout='table'`."""
    return (
        "Write one sentence per logged event, in log order; "
        "never put two events in one sentence, and never split one event across two sentences "
        "(exception: consecutive same-actor leave+enter across a doorway may fold into one sentence "
        "naming from_location and to_location); "
        f"no negation ({format_negation_phrases_summary()}); "
        "actor (no pronouns) precedes verb (no intervening party); "
        "name room ('in/from/inside/at/of [the] <room>', no other room on intra-room):"
    )


def get_event_order_table_rows() -> dict[str, str]:
    """Return the ordered per-kind table rows for `c_fidelity_event_order` under `constraint_layout='table'`."""
    blocking_summary = format_blocking_phrases_summary()
    enter_verbs = ", ".join(_ACTION_VERBS_BY_KIND["enter"])
    leave_verbs = ", ".join(_ACTION_VERBS_BY_KIND["leave"])
    move_verbs = ", ".join(_ACTION_VERBS_BY_KIND["move"])
    station_verbs = ", ".join(STATION_CHANGE_PERSON_VERBS)
    see_verbs = ", ".join(_ACTION_VERBS_BY_KIND["see"])
    say_verbs = ", ".join(_ACTION_VERBS_BY_KIND["say"])
    msg_verbs = ", ".join(_ACTION_VERBS_BY_KIND["message"])
    return {
        "enter": (
            f"| enter | <actor> <verb> from the <from_location> into the <to_location>. | "
            f"verbs: {enter_verbs}; name both from_location ('from'/'out of') "
            "and to_location ('to'/'into'/'toward'/'at'/'in'/'onto'; no bare 'entered <to>' without 'from <from>'); "
            "from_location precedes to_location (or '<verb> into/to <to> ... from <from>'). |"
        ),
        "leave": (
            f"| leave | <actor> <verb> the <from_location> toward the <to_location>. | "
            f"verbs: {leave_verbs}; name both from_location and to_location "
            "('to'/'into'/'toward'/'at'/'in'/'onto'); from_location precedes to_location "
            "(or '<verb> into/to <to> ... from <from>'). |"
        ),
        "move (normal)": (
            f"| move (normal) | <actor> <verb> the <target_object> from the <from_location> to the <to_location> in the <room>. | "
            f"verbs: {move_verbs}; name room, target_object, "
            "from_location ('from'/'out of') before to_location ('to'/'into'/'toward'/'at'/'in'/'onto'); "
            f"on unoccluded, no blocking phrases ({blocking_summary}; 'in open view' optional); "
            "on occluded, state occluder + 'blocked'/'blocking sight'. |"
        ),
        "move (station change)": (
            f"| move (station change) | <actor> {STATION_MOVE_VERB} {STATION_MOVE_DIRECTION_WORDS[0]} <occluder> "
            f"to {FAR_SIDE_ALCOVE_STATION} in the <room>. | "
            f"verbs: {station_verbs}; {format_station_change_clause()}. |"
        ),
        "see (unoccluded)": (
            f"| see (unoccluded) | <actor> <verb> the <target_object> in the <to_location> in the <room>. | "
            f"verbs: {see_verbs}; name target_object; "
            "at container: place at to_location ('container bay' optional); "
            f"no blocking phrases ('{BLOCKING_PHRASES[0]}', etc.; 'in open view' optional). |"
        ),
        "see (occluded)": (
            f"| see (occluded) | The <occluder> {OCCLUDED_SEE_BLOCKED_PHRASES[0]} <actor>'s "
            f"{OCCLUDED_SEE_SIGHT_NOUNS[0]} of <target_object> from {FAR_SIDE_ALCOVE_STATION} in the <room>. | "
            f"target_object, occluder + '{OCCLUDED_SEE_BLOCKED_PHRASES[1]}'; "
            f"{format_occluded_see_clause()}. |"
        ),
        "say": (
            f'| say | <actor> <verb> at <noise_level> dB in the <room>, "<utterance>." | '
            f"verbs: {say_verbs}; '<noise_level> dB' + verbatim quote. |"
        ),
        "message": (
            f'| message | <actor> <verb> to <recipient> in the <room>, "<utterance>." | '
            f"verbs: {msg_verbs}; "
            "'to/for/messaged/texted/notified <recipient>' + verbatim quote. |"
        ),
    }


def format_event_order_table_rule_text(
    *,
    accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
    shape_plan: str = DEFAULT_SHAPE_PLAN,
) -> str:
    """Render the full `c_fidelity_event_order` `rule_text` for `constraint_layout='table'`."""
    if accepted_forms_line not in VALID_ACCEPTED_FORMS_LINES:
        raise ValueError(
            f"accepted_forms_line must be one of {sorted(VALID_ACCEPTED_FORMS_LINES)}, got {accepted_forms_line!r}"
        )
    if shape_plan not in VALID_SHAPE_PLANS:
        raise ValueError(
            f"shape_plan must be one of {sorted(VALID_SHAPE_PLANS)}, got {shape_plan!r}"
        )
    rows = get_event_order_table_rows()
    lines = [format_event_order_table_header()]
    for kind in EVENT_ORDER_TABLE_ROW_KINDS:
        lines.append(f"  {rows[kind]}")
    if shape_plan in ("assigned", "wildcard"):
        lines.extend(STAGE4_LEGEND_V1_LINES)
    if accepted_forms_line == "on":
        lines.extend(ACCEPTED_FORMS_LINE_LINES)
    return "\n".join(lines)


def verify_event_order_table_coverage() -> None:
    """Verify that every per-kind row in `get_event_order_table_rows()` carries all required fragments from `367f11a`."""
    rows = get_event_order_table_rows()
    if tuple(rows.keys()) != EVENT_ORDER_TABLE_ROW_KINDS:
        raise ValueError(
            f"Event order table row keys {tuple(rows.keys())} do not match {EVENT_ORDER_TABLE_ROW_KINDS}."
        )
    required_fragments_by_kind: dict[str, tuple[str, ...]] = {
        "enter": (
            ", ".join(_ACTION_VERBS_BY_KIND["enter"]),
            "no bare 'entered <to>' without 'from <from>'",
            "from_location precedes to_location (or '<verb> into/to <to> ... from <from>')",
            "'from'/'out of'",
            "'to'/'into'/'toward'/'at'/'in'/'onto'",
        ),
        "leave": (
            ", ".join(_ACTION_VERBS_BY_KIND["leave"]),
            "name both from_location and to_location",
            "from_location precedes to_location (or '<verb> into/to <to> ... from <from>')",
            "'to'/'into'/'toward'/'at'/'in'/'onto'",
        ),
        "move (normal)": (
            "in the <room>",
            ", ".join(_ACTION_VERBS_BY_KIND["move"]),
            "name room, target_object",
            "from_location ('from'/'out of') before to_location ('to'/'into'/'toward'/'at'/'in'/'onto')",
            f"no blocking phrases ({format_blocking_phrases_summary()}; 'in open view' optional)",
            "state occluder + 'blocked'/'blocking sight'",
        ),
        "move (station change)": (
            "in the <room>",
            ", ".join(STATION_CHANGE_PERSON_VERBS),
            format_station_change_clause(),
        ),
        "see (unoccluded)": (
            "in the <room>",
            ", ".join(_ACTION_VERBS_BY_KIND["see"]),
            "name target_object",
            "at container: place at to_location ('container bay' optional)",
            f"no blocking phrases ('{BLOCKING_PHRASES[0]}', etc.; 'in open view' optional)",
        ),
        "see (occluded)": (
            "in the <room>",
            "target_object, occluder",
            OCCLUDED_SEE_BLOCKED_PHRASES[1],
            format_occluded_see_clause(),
        ),
        "say": (
            "in the <room>",
            ", ".join(_ACTION_VERBS_BY_KIND["say"]),
            "'<noise_level> dB' + verbatim quote",
        ),
        "message": (
            "in the <room>",
            ", ".join(_ACTION_VERBS_BY_KIND["message"]),
            "'to/for/messaged/texted/notified <recipient>' + verbatim quote",
        ),
    }
    for kind, fragments in required_fragments_by_kind.items():
        row_text = rows.get(kind, "")
        for frag in fragments:
            if frag not in row_text:
                raise ValueError(f"c_fidelity_event_order table row {kind!r} missing required fragment: {frag!r}")


def get_writer_prose_requirements(
    goal_mode: str = DEFAULT_GOAL_MODE,
    *,
    constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT,
    accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
    shape_plan: str = DEFAULT_SHAPE_PLAN,
    agents: Sequence[str] | None = None,
) -> tuple[ProseRequirementSpec, ...]:
    """Return the writer prose requirement specs for `goal_mode` (`'copy'` or `'splice'`), `constraint_layout` (`'line'` or `'table'`), `accepted_forms_line` (`'off'` or `'on'`), and `shape_plan` (`'off'`, `'assigned'`, or `'wildcard'`)."""
    if goal_mode not in VALID_GOAL_MODES:
        raise ValueError(
            f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {goal_mode!r}"
        )
    if constraint_layout not in VALID_CONSTRAINT_LAYOUTS:
        raise ValueError(
            f"constraint_layout must be one of {sorted(VALID_CONSTRAINT_LAYOUTS)}, got {constraint_layout!r}"
        )
    if accepted_forms_line not in VALID_ACCEPTED_FORMS_LINES:
        raise ValueError(
            f"accepted_forms_line must be one of {sorted(VALID_ACCEPTED_FORMS_LINES)}, got {accepted_forms_line!r}"
        )
    if shape_plan not in VALID_SHAPE_PLANS:
        raise ValueError(
            f"shape_plan must be one of {sorted(VALID_SHAPE_PLANS)}, got {shape_plan!r}"
        )
    if (
        goal_mode == "copy"
        and constraint_layout == "line"
        and accepted_forms_line == "off"
        and shape_plan == "off"
    ):
        return WRITER_PROSE_REQUIREMENTS
    out: list[ProseRequirementSpec] = []
    for req in WRITER_PROSE_REQUIREMENTS:
        if req.check_id == "c_fidelity_goal" and goal_mode == "splice":
            out.append(
                ProseRequirementSpec(
                    req.check_id,
                    SPLICE_GOAL_RULE_TEXT,
                    required_in_setup=req.required_in_setup,
                )
            )
        elif req.check_id == "a_no_markers_bracket" and goal_mode == "splice":
            out.append(
                ProseRequirementSpec(
                    req.check_id,
                    format_splice_bracket_rule_text(agents),
                    required_in_setup=req.required_in_setup,
                )
            )
        elif req.check_id == "c_fidelity_event_order" and constraint_layout == "table":
            out.append(
                ProseRequirementSpec(
                    req.check_id,
                    format_event_order_table_rule_text(
                        accepted_forms_line=accepted_forms_line,
                        shape_plan=shape_plan,
                    ),
                    required_in_setup=req.required_in_setup,
                )
            )
        elif req.check_id == "c_fidelity_event_order" and (
            accepted_forms_line == "on" or shape_plan in ("assigned", "wildcard")
        ):
            extra_parts: list[str] = [req.rule_text]
            if shape_plan in ("assigned", "wildcard"):
                extra_parts.append(STAGE4_LEGEND_V1_TEXT)
            if accepted_forms_line == "on":
                extra_parts.append(ACCEPTED_FORMS_LINE_TEXT)
            out.append(
                ProseRequirementSpec(
                    req.check_id,
                    "\n".join(extra_parts),
                    required_in_setup=req.required_in_setup,
                )
            )
        else:
            out.append(req)
    return tuple(out)


def render_writer_prompt_constraints(
    requirements: Sequence[ProseRequirementSpec] | None = None,
    *,
    goal_mode: str = DEFAULT_GOAL_MODE,
    constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT,
    accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
    shape_plan: str = DEFAULT_SHAPE_PLAN,
    agents: Sequence[str] | None = None,
) -> str:
    """Render the `HARD CONSTRAINTS (MANDATORY):` bullet lines from `WRITER_PROSE_REQUIREMENTS`."""
    resolved_reqs = (
        requirements
        if requirements is not None
        else get_writer_prose_requirements(
            goal_mode,
            constraint_layout=constraint_layout,
            accepted_forms_line=accepted_forms_line,
            shape_plan=shape_plan,
            agents=agents,
        )
    )
    return "\n".join(f"- ({req.check_id}) {req.rule_text}" for req in resolved_reqs)


def compute_hard_constraints_sha256(
    goal_mode: str = DEFAULT_GOAL_MODE,
    constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT,
    *,
    accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
    shape_plan: str = DEFAULT_SHAPE_PLAN,
    agents: Sequence[str] | None = None,
) -> str:
    """Return the SHA-256 hex digest of the UTF-8 rendered `HARD CONSTRAINTS` block for `(goal_mode, constraint_layout, accepted_forms_line, shape_plan)`."""
    block = render_writer_prompt_constraints(
        goal_mode=goal_mode,
        constraint_layout=constraint_layout,
        accepted_forms_line=accepted_forms_line,
        shape_plan=shape_plan,
        agents=agents,
    )
    return _sha256_bytes(block.encode("utf-8"))


def parse_writer_prompt_requirements(
    prompt_text: str,
    *,
    goal_mode: str = DEFAULT_GOAL_MODE,
    constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT,
    accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
    shape_plan: str = DEFAULT_SHAPE_PLAN,
    agents: Sequence[str] | None = None,
) -> tuple[ProseRequirementSpec, ...]:
    """Parse the mandatory requirement list from `prompt_text` (expanding `{hard_constraints_block}` if unformatted) and reject any untracked requirement lines."""
    if constraint_layout not in VALID_CONSTRAINT_LAYOUTS:
        raise ValueError(
            f"constraint_layout must be one of {sorted(VALID_CONSTRAINT_LAYOUTS)}, got {constraint_layout!r}"
        )
    if accepted_forms_line not in VALID_ACCEPTED_FORMS_LINES:
        raise ValueError(
            f"accepted_forms_line must be one of {sorted(VALID_ACCEPTED_FORMS_LINES)}, got {accepted_forms_line!r}"
        )
    if shape_plan not in VALID_SHAPE_PLANS:
        raise ValueError(
            f"shape_plan must be one of {sorted(VALID_SHAPE_PLANS)}, got {shape_plan!r}"
        )
    expanded_text = (
        prompt_text.replace(
            HARD_CONSTRAINTS_PLACEHOLDER,
            render_writer_prompt_constraints(
                goal_mode=goal_mode,
                constraint_layout=constraint_layout,
                accepted_forms_line=accepted_forms_line,
                shape_plan=shape_plan,
                agents=agents,
            ),
        )
        if HARD_CONSTRAINTS_PLACEHOLDER in prompt_text
        else prompt_text
    )
    start_marker = "HARD CONSTRAINTS (MANDATORY):"
    end_marker = "INPUT SPECIFICATION:"
    start_idx = expanded_text.find(start_marker)
    end_idx = expanded_text.find(end_marker)
    if start_idx < 0 or end_idx < 0 or end_idx <= start_idx:
        raise ValueError("Writer prompt is missing HARD CONSTRAINTS (MANDATORY) or INPUT SPECIFICATION section.")
    section = expanded_text[start_idx + len(start_marker) : end_idx]
    expected_table_rows = tuple(get_event_order_table_rows()[k] for k in EVENT_ORDER_TABLE_ROW_KINDS)
    has_shape_legend_in_section = (
        shape_plan in ("assigned", "wildcard")
        or (HARD_CONSTRAINTS_PLACEHOLDER not in prompt_text and STAGE4_LEGEND_V1_LINES[0] in section)
    )
    has_accepted_forms_in_section = (
        accepted_forms_line == "on"
        or (HARD_CONSTRAINTS_PLACEHOLDER not in prompt_text and ACCEPTED_FORMS_LINE_LINES[0] in section)
    )
    expected_extra_lines: tuple[str, ...] = (
        *(STAGE4_LEGEND_V1_LINES if has_shape_legend_in_section else ()),
        *(ACCEPTED_FORMS_LINE_LINES if has_accepted_forms_in_section else ()),
    )
    expected_total_cont = len(expected_table_rows) + len(expected_extra_lines)
    expected_table_header = format_event_order_table_header()
    table_row_idx: int | None = None
    parsed: list[ProseRequirementSpec] = []
    for raw_line in section.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROMPT_REQ_LINE_RE.match(line)
        if m is None:
            if (
                table_row_idx is not None
                and table_row_idx < len(expected_table_rows)
                and parsed
                and parsed[-1].check_id == "c_fidelity_event_order"
                and line == expected_table_rows[table_row_idx]
            ):
                prev_spec = parsed[-1]
                parsed[-1] = ProseRequirementSpec(
                    check_id=prev_spec.check_id,
                    rule_text=f"{prev_spec.rule_text}\n  {line}",
                    required_in_setup=prev_spec.required_in_setup,
                )
                table_row_idx += 1
                continue
            if (
                table_row_idx is not None
                and len(expected_table_rows) <= table_row_idx < expected_total_cont
                and parsed
                and parsed[-1].check_id == "c_fidelity_event_order"
                and line == expected_extra_lines[table_row_idx - len(expected_table_rows)]
            ):
                prev_spec = parsed[-1]
                parsed[-1] = ProseRequirementSpec(
                    check_id=prev_spec.check_id,
                    rule_text=f"{prev_spec.rule_text}\n{line}",
                    required_in_setup=prev_spec.required_in_setup,
                )
                table_row_idx += 1
                continue
            raise ValueError(
                f"Unrecognized or untracked requirement line in writer prompt HARD CONSTRAINTS: {line!r}"
            )
        if table_row_idx is not None and table_row_idx != expected_total_cont:
            raise ValueError(
                f"Incomplete c_fidelity_event_order table in writer prompt HARD CONSTRAINTS "
                f"(got {table_row_idx} of {expected_total_cont} lines)."
            )
        table_row_idx = None
        cid = m.group(1)
        rule_body = m.group(2)
        if cid == "c_fidelity_event_order" and rule_body == expected_table_header:
            table_row_idx = 0
        elif cid == "c_fidelity_event_order" and (has_accepted_forms_in_section or has_shape_legend_in_section):
            table_row_idx = len(expected_table_rows)
        req_in_setup = (
            WRITER_PROSE_REQUIREMENTS_BY_ID[cid].required_in_setup
            if cid in WRITER_PROSE_REQUIREMENTS_BY_ID
            else True
        )
        parsed.append(
            ProseRequirementSpec(
                check_id=cid,
                rule_text=rule_body,
                required_in_setup=req_in_setup,
            )
        )
    if table_row_idx is not None and table_row_idx != expected_total_cont:
        raise ValueError(
            f"Incomplete c_fidelity_event_order table in writer prompt HARD CONSTRAINTS "
            f"(got {table_row_idx} of {expected_total_cont} lines)."
        )
    if not parsed:
        raise ValueError("No structural requirements parsed from writer prompt.")
    return tuple(parsed)


def get_checker_enforced_check_ids() -> tuple[str, ...]:
    """Extract every `check_id` enforced by `check_prose_no_markers`, `check_prose_banned_adverbs`, `check_prose_rule_and_hearing_threshold`, and `check_prose_render_fidelity`."""
    checker_fns = (
        splice_goal_tokens,
        check_prose_no_markers,
        check_prose_banned_adverbs,
        check_prose_rule_and_hearing_threshold,
        _check_setup_optional_items_for_false_statements,
        check_prose_render_fidelity,
    )
    found: list[str] = []
    for fn in checker_fns:
        tree = ast.parse(inspect.getsource(fn))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else ""
                )
                if func_name == "_raise_prose_check_error" and node.args:
                    first_arg = node.args[0]
                    if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                        if first_arg.value not in found:
                            found.append(first_arg.value)
                elif func_name == "RenderCheckError":
                    for kw in node.keywords:
                        if kw.arg == "check_id" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            if kw.value.value not in found:
                                found.append(kw.value.value)
    return tuple(found)


def verify_prompt_and_checker_requirements_aligned(
    prompt_text: str | None = None,
    *,
    goal_mode: str = DEFAULT_GOAL_MODE,
    constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT,
    accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
    shape_plan: str = DEFAULT_SHAPE_PLAN,
    agents: Sequence[str] | None = None,
) -> tuple[ProseRequirementSpec, ...]:
    """Verify that the writer prompt's parsed requirements, `WRITER_PROSE_REQUIREMENTS`, and the checker's enforced `check_id`s are identical."""
    expected_reqs = get_writer_prose_requirements(
        goal_mode,
        constraint_layout=constraint_layout,
        accepted_forms_line=accepted_forms_line,
        shape_plan=shape_plan,
        agents=agents,
    )
    if prompt_text is None:
        disk_raw = WRITER_PROMPT_PATH.read_text(encoding="utf-8")
        if HARD_CONSTRAINTS_PLACEHOLDER not in disk_raw:
            raise ValueError(
                f"On-disk writer prompt '{WRITER_PROMPT_PATH}' must contain {HARD_CONSTRAINTS_PLACEHOLDER!r} placeholder."
            )
        for line in disk_raw.splitlines():
            if _PROMPT_REQ_LINE_RE.match(line.strip()):
                raise ValueError(
                    f"On-disk writer prompt '{WRITER_PROMPT_PATH}' must not contain hand-copied requirement lines: {line!r}"
                )
        raw_text = disk_raw.replace(
            HARD_CONSTRAINTS_PLACEHOLDER,
            render_writer_prompt_constraints(
                goal_mode=goal_mode,
                constraint_layout=constraint_layout,
                accepted_forms_line=accepted_forms_line,
                shape_plan=shape_plan,
                agents=agents,
            ),
        )
    else:
        raw_text = (
            prompt_text.replace(
                HARD_CONSTRAINTS_PLACEHOLDER,
                render_writer_prompt_constraints(
                    goal_mode=goal_mode,
                    constraint_layout=constraint_layout,
                    accepted_forms_line=accepted_forms_line,
                    shape_plan=shape_plan,
                    agents=agents,
                ),
            )
            if HARD_CONSTRAINTS_PLACEHOLDER in prompt_text
            else prompt_text
        )
    parsed_prompt_reqs = parse_writer_prompt_requirements(
        raw_text,
        goal_mode=goal_mode,
        constraint_layout=constraint_layout,
        accepted_forms_line=accepted_forms_line,
        shape_plan=shape_plan,
        agents=agents,
    )
    if parsed_prompt_reqs != expected_reqs:
        prompt_ids = [r.check_id for r in parsed_prompt_reqs]
        shared_ids = [r.check_id for r in expected_reqs]
        raise ValueError(
            f"Writer prompt requirements diverge from WRITER_PROSE_REQUIREMENTS ({goal_mode}, {constraint_layout}, {accepted_forms_line}, {shape_plan}): prompt_ids={prompt_ids}, shared_ids={shared_ids}"
        )
    enforced_ids = set(get_checker_enforced_check_ids())
    shared_id_set = {r.check_id for r in expected_reqs}
    if enforced_ids != shared_id_set:
        raise ValueError(
            f"Checker enforced check_ids diverge from WRITER_PROSE_REQUIREMENTS: only_in_checker={sorted(enforced_ids - shared_id_set)}, only_in_shared={sorted(shared_id_set - enforced_ids)}"
        )
    if set(_REPAIR_TARGET_BY_CHECK_ID.keys()) != shared_id_set:
        raise ValueError(
            f"_REPAIR_TARGET_BY_CHECK_ID keys diverge from WRITER_PROSE_REQUIREMENTS: {sorted(set(_REPAIR_TARGET_BY_CHECK_ID.keys()) ^ shared_id_set)}"
        )
    # Card ue: the station-change and occluded-see clauses the prompt carries must be the ones rendered from
    # the checker's constants, and every form the checker accepts or requires must appear in that rule.
    verify_station_and_occlusion_constants()
    event_order_text = next(r.rule_text for r in parsed_prompt_reqs if r.check_id == "c_fidelity_event_order")
    if constraint_layout == "table":
        verify_event_order_table_coverage()
    else:
        for clause in (format_station_change_clause(), format_occluded_see_clause()):
            if clause not in event_order_text:
                raise ValueError(
                    f"Writer prompt c_fidelity_event_order rule lacks the checker-derived clause: {clause!r}"
                )
    for form in get_station_and_occlusion_checker_forms():
        if form not in event_order_text:
            raise ValueError(
                f"Writer prompt c_fidelity_event_order rule lacks the checker form {form!r}"
            )
    # Card ul: the worked examples in those clauses pass the checker, and their mutations are refused.
    for example, _ in get_station_and_occlusion_worked_examples():
        if example not in event_order_text:
            raise ValueError(f"Writer prompt c_fidelity_event_order rule lacks the worked example {example!r}")
    verify_station_and_occlusion_examples_pass_checker()
    return parsed_prompt_reqs


VALID_FAULT_EVENT_KINDS: frozenset[str] = frozenset(
    {"enter", "leave", "move", "see", "say", "message", STATION_CHANGE_EVENT_KIND}
)
VALID_FAULT_CHECK_IDS: frozenset[str] = frozenset(
    set(WRITER_PROSE_REQUIREMENTS_BY_ID.keys())
    | {CTX_OVER_CAP_CHECK_ID, "length_stop", "max_num_ctx_exceeded"}
)
EVENT_FIDELITY_SUBRULE_IDS: frozenset[str] = frozenset(
    {
        "defect_1_object",
        "defect_2_occluder_blocked",
        "defect_3_move_path",
        "defect_4_actor_subject",
        "defect_5_say_clause",
        "defect_6_single_quote",
        "defect_7_say_room",
        "fix_quote_equals_utterance",
        "fix_no_fronted_bystander",
        "fix_no_fronted_container_see",
        "m2_path",
        "m3_by_agent",
        "v2_hid",
        "p1_phrase",
        "actor_not_subject",
        "wrong_verb",
        "missing_from",
        "missing_to",
        "from_after_to",
        "missing_room",
        "other_room",
        "missing_db",
        "db_in_wrong_clause",
        "missing_quote",
        "bundled_event",
        "negation_or_hedge",
        "occluder_clause",
        "form_not_accepted",
        "tag_echo",
        "other_event_fidelity",
    }
)
VALID_FAULT_RULE_IDS: frozenset[str] = VALID_FAULT_CHECK_IDS | EVENT_FIDELITY_SUBRULE_IDS


@dataclass(frozen=True)
class ProseFaultRecord:
    """Single fault entry in a rendering's fault vector (counts/ids/enums only, never free text)."""

    check_id: str
    event_index: int | None = None
    event_kind: str | None = None
    failure_kind: str = "altered"
    rule_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.check_id, str) or self.check_id not in VALID_FAULT_CHECK_IDS:
            raise ValueError(
                f"ProseFaultRecord.check_id must be a registered check_id, got {self.check_id!r}."
            )
        if not self.rule_id:
            object.__setattr__(self, "rule_id", self.check_id)
        if not isinstance(self.rule_id, str) or self.rule_id not in VALID_FAULT_RULE_IDS:
            raise ValueError(
                f"ProseFaultRecord.rule_id must be a registered rule_id, got {self.rule_id!r}."
            )
        if self.event_index is not None and (
            not isinstance(self.event_index, int)
            or isinstance(self.event_index, bool)
            or self.event_index <= 0
        ):
            raise ValueError(
                f"ProseFaultRecord.event_index must be a positive int or None, got {self.event_index!r}."
            )
        if self.event_kind is not None and (
            not isinstance(self.event_kind, str)
            or self.event_kind not in VALID_FAULT_EVENT_KINDS
        ):
            raise ValueError(
                f"ProseFaultRecord.event_kind must be one of {sorted(VALID_FAULT_EVENT_KINDS)} or None, got {self.event_kind!r}."
            )
        if not isinstance(self.failure_kind, str) or self.failure_kind not in VALID_FAILURE_KINDS:
            raise ValueError(
                f"ProseFaultRecord.failure_kind must be one of {sorted(VALID_FAILURE_KINDS)}, got {self.failure_kind!r}."
            )

    def to_dict(self, *, include_rule_id: bool = False) -> dict[str, object]:
        out: dict[str, object] = {
            "check_id": self.check_id,
            "event_index": self.event_index,
            "event_kind": self.event_kind,
            "failure_kind": self.failure_kind,
        }
        if include_rule_id:
            out["rule_id"] = self.rule_id
        return out


def summarize_fault_vector_counts(
    fault_id_sequences: Iterable[Sequence[str]],
) -> dict[str, int]:
    """Build a deterministic per-check fault count table over all renderings (counts and check_ids only)."""
    counts: dict[str, int] = {
        req.check_id: 0 for req in WRITER_PROSE_REQUIREMENTS
    }
    for seq in fault_id_sequences:
        for cid in seq:
            if not isinstance(cid, str) or cid not in VALID_FAULT_CHECK_IDS:
                raise ValueError(
                    f"summarize_fault_vector_counts only accepts registered check_ids, got {cid!r}."
                )
        for cid in dict.fromkeys(seq):
            counts[cid] = counts.get(cid, 0) + 1
    return dict(sorted(counts.items()))


_ACTIVE_FAULT_COLLECTOR: contextvars.ContextVar[list[ProseFaultRecord] | None] = contextvars.ContextVar(
    "_ACTIVE_FAULT_COLLECTOR", default=None
)


def _raise_prose_check_error(
    check_id: str,
    message: str,
    *,
    failing_sentence: str | None = None,
    event_index: int | None = None,
    event_kind: str | None = None,
    failure_kind: str = "altered",
    event_variant: str | None = None,
    goal_mode: str = DEFAULT_GOAL_MODE,
    rule_id: str | None = None,
) -> None:
    """Raise `RenderCheckError` after verifying `check_id` is registered in `WRITER_PROSE_REQUIREMENTS`, or record a `ProseFaultRecord` in collect-all mode."""
    if check_id not in WRITER_PROSE_REQUIREMENTS_BY_ID:
        raise RuntimeError(f"Unregistered prose check_id {check_id!r} not in WRITER_PROSE_REQUIREMENTS.")
    resolved_rule_id = rule_id if rule_id is not None else check_id
    collector = _ACTIVE_FAULT_COLLECTOR.get()
    if collector is not None:
        fault = ProseFaultRecord(
            check_id=check_id,
            event_index=event_index,
            event_kind=event_kind,
            failure_kind=failure_kind,
            rule_id=resolved_rule_id,
        )
        if fault not in collector:
            collector.append(fault)
        return
    raise RenderCheckError(
        message,
        check_id=check_id,
        failing_sentence=failing_sentence,
        event_index=event_index,
        event_kind=event_kind,
        failure_kind=failure_kind,
        event_variant=event_variant,
        goal_mode=goal_mode,
        rule_id=resolved_rule_id,
    )


def _event_variant(ev: Event) -> str | None:
    """Card ue: `station_move` for a station transition, `occluded_see` for an occluded see, else None."""
    if is_station_transition_event(ev):
        return "station_move"
    if ev.kind == "see" and ev.occluded and ev.occluder:
        return "occluded_see"
    return None


def _format_repair_hints_by_event_variant() -> dict[str, str]:
    """Card ue: repair-line hints for a refused station move or occluded see, from the checker's constants."""
    behind, around = STATION_MOVE_DIRECTION_WORDS
    verb = STATION_MOVE_VERB
    blocked = OCCLUDED_SEE_BLOCKED_PHRASES[0]
    return {
        "station_move": (
            f"names the actor as subject who '{verb} {behind}' the occluder to the {FAR_SIDE_ALCOVE_STATION} "
            f"(or '{verb} back {around}' the occluder to the {CONTAINER_BAY_STATION}), and the room; "
            "the actor changed station and did not move the occluder"
        ),
        "occluded_see": (
            f"names the actor, the target object, the occluder, the room and the {FAR_SIDE_ALCOVE_STATION}, "
            f"with '{blocked}' (the occluder {blocked} the actor's {OCCLUDED_SEE_SIGHT_NOUNS[0]} of it) or "
            f"'{OCCLUDED_SEE_COULD_NOT_SEE}'; never that the actor saw or observed it"
        ),
    }


_REPAIR_HINT_BY_EVENT_VARIANT: dict[str, str] = _format_repair_hints_by_event_variant()

_REPAIR_HINT_BY_GOAL_SPLICE_VARIANT: dict[str, str] = {
    "goal_token_duplicate": "write each agent's [[GOAL:<agent>]] token at most once in setup (remove duplicate goal token, check c_fidelity_goal)",
    "goal_token_unknown_agent": "remove any [[GOAL:<agent>]] token for an unknown agent not in agents (check c_fidelity_goal)",
    "goal_token_outside_setup": "remove any [[GOAL:<agent>]] token from the events paragraph and place goal tokens only in the setup paragraph (check c_fidelity_goal)",
    "goal_token_mid_sentence": "place each [[GOAL:<agent>]] token as its own standalone sentence in setup (not embedded inside another sentence, check c_fidelity_goal)",
}

_REPAIR_HINT_BY_EVENT_KIND: dict[str, str] = {
    "enter": "names the room the actor came from and the room entered, with the actor as subject",
    "leave": "names the room the actor left and the destination room, with the actor as subject",
    "move": "names the actor as subject, the target object, the source location, the destination location, and the room",
    STATION_CHANGE_EVENT_KIND: "names the actor as subject changing station past the stationary occluder in the room",
    "see": "names the actor as subject before a sighting verb, the target object, the room, and any required container or occlusion clause",
    "say": "names the actor as subject before a speech verb, the noise level in dB, and the verbatim quote",
    "message": "names the actor as subject before a message verb, the recipient, and the verbatim quote",
}

_REPAIR_TARGET_BY_CHECK_ID: dict[str, str] = {
    "c_fidelity_paragraph_split": "the two-paragraph setup and events layout",
    "c_fidelity_focal_agent": "the setup focal_agent framing",
    "c_fidelity_room_setup": "the setup room list",
    "c_fidelity_containers": "the setup containers per room",
    "c_fidelity_fixtures": "the setup fixtures per room",
    "c_fidelity_occluder": "the setup occluder description",
    "c_fidelity_stations": "the setup station names",
    "c_fidelity_false_statement": "the false setup statement",
    "c_fidelity_doorways": "the setup doorway sentences",
    "c_fidelity_initial_room": "the setup starting-room sentence",
    "c_fidelity_goal": "the setup agent goal text",
    "c_fidelity_absent_party": "the setup absent-party sentence",
    "c_fidelity_stake_edge": "the setup stake description",
    "d_rule_sentence": "the setup belief-persistence rule sentence",
    "d_hearing_threshold": "the setup doorway hearing threshold sentence",
    "c_fidelity_event_order": "the out-of-order event sentence",
    "c_fidelity_missing_event": "the missing event sentence",
    "c_fidelity_unlogged_event": "the extra unlogged event sentence",
    "c_fidelity_contradictory_occlusion": "the contradictory occlusion sentence",
    "c_fidelity_unlogged_party": "the sentence naming an unlogged party",
    "c_fidelity_unlogged_entity": "the sentence naming an unlogged entity",
    "c_fidelity_unlogged_motive": "the sentence stating an unlogged motive",
    "c_fidelity_unlogged_placer": "the sentence attributing unlogged note placement",
    "a_no_markers_bracket": "the sentence containing a bracket marker",
    "a_no_markers_fact_id": "the sentence containing a fact ID",
    "a_no_markers_step_number": "the sentence containing a step number",
    "b_banned_adverbs": "the sentence containing a banned adverb",
}


def format_repair_retry_line(
    exc: RenderCheckError,
    *,
    retry_form: str = DEFAULT_RETRY_FORM,
    failure_kind: str | None = None,
    goal_mode: str | None = None,
) -> str:
    """Format a single repair-retry line from `exc.check_id` plus `absent`/`altered`/`false` flag, without key content or model text.

    - Single-turn form (`retry_form == 'single_turn'`, default): states the rule that was broken (`check_id`,
      `event_index` and `event_kind` where present, and what must hold) without referring to an earlier draft,
      quoting model text, or leaking a literal checker regex.
    - Multi-turn form (`retry_form == 'multi_turn'`): retains the explicit multi-turn wording (`'Keep your earlier
      text...'`) when the multi-turn retry option is explicitly enabled.
    """
    if retry_form not in VALID_RETRY_FORMS:
        raise ValueError(f"retry_form must be one of {sorted(VALID_RETRY_FORMS)}, got {retry_form!r}")
    resolved_kind = failure_kind if failure_kind is not None else getattr(exc, "failure_kind", "altered")
    if resolved_kind not in VALID_FAILURE_KINDS:
        raise ValueError(f"failure_kind must be one of {sorted(VALID_FAILURE_KINDS)}, got {resolved_kind!r}")
    resolved_goal_mode = (
        goal_mode
        if goal_mode is not None
        else str(getattr(exc, "goal_mode", DEFAULT_GOAL_MODE) or DEFAULT_GOAL_MODE)
    )
    if resolved_goal_mode not in VALID_GOAL_MODES:
        raise ValueError(f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {resolved_goal_mode!r}")
    is_single_turn = retry_form == "single_turn"
    if exc.event_index is not None and exc.event_kind is not None:
        hint = _REPAIR_HINT_BY_EVENT_VARIANT.get(
            getattr(exc, "event_variant", None) or "",
        ) or _REPAIR_HINT_BY_EVENT_KIND.get(
            exc.event_kind,
            "states the logged event with its actor, verb, locations, and room",
        )
        pos_clause = (
            "at the start of the events"
            if exc.event_index <= 1
            else f"immediately after the sentence for event {exc.event_index - 1}"
        )
        if exc.check_id == "c_fidelity_event_order":
            if is_single_turn:
                ev_prefix = (
                    f"Repair note (rule broken: event {exc.event_index} "
                    f"({exc.event_kind}, check {exc.check_id}), {resolved_kind}): "
                )
                if resolved_kind == "absent":
                    return (
                        f"{ev_prefix}add one sentence for event {exc.event_index} "
                        f"{pos_clause} ({exc.event_kind}, check {exc.check_id}) "
                        f"so that it {hint}."
                    )
                return (
                    f"{ev_prefix}ensure event {exc.event_index} ({exc.event_kind}, check {exc.check_id}) "
                    f"appears in its logged chronological position ({pos_clause}) and {hint}."
                )
            if resolved_kind == "absent":
                return (
                    f"Keep your earlier text as it was; add one sentence for event {exc.event_index} "
                    f"{pos_clause} ({exc.event_kind}, check {exc.check_id}) "
                    f"so that it {hint}, leaving every other sentence unchanged."
                )
            return (
                f"Keep your earlier text exactly as it was; change only event {exc.event_index} "
                f"({exc.event_kind}, check {exc.check_id}) so that it appears in its logged chronological position "
                f"and {hint}, leaving every other sentence unchanged."
            )
        if is_single_turn:
            ev_prefix = (
                f"Repair note (rule broken: event {exc.event_index} "
                f"({exc.event_kind}, check {exc.check_id}), {resolved_kind}): "
            )
            if resolved_kind == "absent":
                return (
                    f"{ev_prefix}add one sentence for event {exc.event_index} {pos_clause} "
                    f"({exc.event_kind}, check {exc.check_id}) so that it {hint}."
                )
            return (
                f"{ev_prefix}ensure event {exc.event_index} ({exc.event_kind}, check {exc.check_id}) "
                f"is written {pos_clause} and {hint}."
            )
        if resolved_kind == "absent":
            return (
                f"Keep your earlier text as it was; add one sentence for event {exc.event_index} "
                f"{pos_clause} ({exc.event_kind}, check {exc.check_id}) "
                f"so that it {hint}, leaving every other sentence unchanged."
            )
        return (
            f"Keep your earlier text exactly as it was; change only event {exc.event_index} "
            f"({exc.event_kind}, check {exc.check_id}) so that it {hint}, leaving every other sentence unchanged."
        )
    target_item = _REPAIR_TARGET_BY_CHECK_ID.get(exc.check_id, "the failing item")
    reqs_by_id = {req.check_id: req for req in get_writer_prose_requirements(resolved_goal_mode)}
    rule_spec = reqs_by_id.get(exc.check_id)
    rule_hint = rule_spec.rule_text if rule_spec is not None else "satisfy this mandatory constraint."
    splice_variant_hint = _REPAIR_HINT_BY_GOAL_SPLICE_VARIANT.get(
        getattr(exc, "event_variant", None) or ""
    )
    if is_single_turn:
        setup_prefix = f"Repair note (rule broken: check {exc.check_id}, {resolved_kind}): "
        if splice_variant_hint is not None:
            return f"{setup_prefix}{splice_variant_hint} and follow: {rule_hint}"
        if resolved_kind == "absent":
            return (
                f"{setup_prefix}include one sentence naming {target_item} "
                f"(check {exc.check_id}) so that it satisfies: {rule_hint}"
            )
        if resolved_kind == "false":
            return (
                f"{setup_prefix}remove any false setup statement ({target_item}, check {exc.check_id}) "
                f"and follow: {rule_hint}"
            )
        return (
            f"{setup_prefix}ensure {target_item} (check {exc.check_id}) satisfies: {rule_hint}"
        )
    if splice_variant_hint is not None:
        return (
            f"Keep your earlier text exactly as it was; {splice_variant_hint} "
            f"so that it satisfies: {rule_hint} Leave every other sentence unchanged."
        )
    if resolved_kind == "absent":
        return (
            f"Keep your earlier text as it was; add one sentence naming {target_item} "
            f"(check {exc.check_id}) so that it satisfies: {rule_hint} Leave every other sentence unchanged."
        )
    if resolved_kind == "false":
        return (
            f"Keep your earlier text exactly as it was; change only {target_item} "
            f"(check {exc.check_id}, false statement) so that it satisfies: {rule_hint} Leave every other sentence unchanged."
        )
    return (
        f"Keep your earlier text exactly as it was; change only {target_item} "
        f"(check {exc.check_id}) so that it satisfies: {rule_hint} Leave every other sentence unchanged."
    )


def normalize_prose_line_endings(text: str) -> str:
    """Normalize `\r\n` and `\r` line endings in `text` to `\n` so paragraph splitting and character offsets are consistent."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _count_unchanged_sentences(attempt0_text: str, retry_text: str) -> tuple[int, int]:
    """Return `(unchanged_sentence_count, attempt0_sentence_count)` comparing `attempt0_text` and `retry_text`."""
    norm_0 = normalize_prose_line_endings(attempt0_text)
    norm_1 = normalize_prose_line_endings(retry_text)
    sents_0 = [
        s
        for para in norm_0.split("\n\n")
        if para.strip()
        for s in _split_prose_sentences(para.strip())
    ]
    sents_1 = [
        s
        for para in norm_1.split("\n\n")
        if para.strip()
        for s in _split_prose_sentences(para.strip())
    ]
    unchanged = sum((Counter(sents_0) & Counter(sents_1)).values())
    return unchanged, len(sents_0)


def load_writer_prompt_template(
    path: Path | None = None,
    *,
    goal_mode: str = DEFAULT_GOAL_MODE,
    constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT,
    accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
    shape_plan: str = DEFAULT_SHAPE_PLAN,
    agents: Sequence[str] | None = None,
) -> str:
    """Load the `qwen3.6:35b` writer prompt text file, expand `{hard_constraints_block}` from `WRITER_PROSE_REQUIREMENTS`, and verify alignment."""
    if goal_mode not in VALID_GOAL_MODES:
        raise ValueError(f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {goal_mode!r}")
    if constraint_layout not in VALID_CONSTRAINT_LAYOUTS:
        raise ValueError(
            f"constraint_layout must be one of {sorted(VALID_CONSTRAINT_LAYOUTS)}, got {constraint_layout!r}"
        )
    if accepted_forms_line not in VALID_ACCEPTED_FORMS_LINES:
        raise ValueError(
            f"accepted_forms_line must be one of {sorted(VALID_ACCEPTED_FORMS_LINES)}, got {accepted_forms_line!r}"
        )
    if shape_plan not in VALID_SHAPE_PLANS:
        raise ValueError(
            f"shape_plan must be one of {sorted(VALID_SHAPE_PLANS)}, got {shape_plan!r}"
        )
    target = path or WRITER_PROMPT_PATH
    raw_disk_text = target.read_text(encoding="utf-8")
    if target == WRITER_PROMPT_PATH:
        if HARD_CONSTRAINTS_PLACEHOLDER not in raw_disk_text:
            raise ValueError(
                f"Writer prompt template '{target}' must keep only non-constraint text plus {HARD_CONSTRAINTS_PLACEHOLDER!r}."
            )
        for line in raw_disk_text.splitlines():
            if _PROMPT_REQ_LINE_RE.match(line.strip()):
                raise ValueError(
                    f"Writer prompt template '{target}' must not contain hand-maintained requirement lines: {line!r}"
                )
    text = (
        raw_disk_text.replace(
            HARD_CONSTRAINTS_PLACEHOLDER,
            render_writer_prompt_constraints(
                goal_mode=goal_mode,
                constraint_layout=constraint_layout,
                accepted_forms_line=accepted_forms_line,
                shape_plan=shape_plan,
                agents=agents,
            ),
        )
        if HARD_CONSTRAINTS_PLACEHOLDER in raw_disk_text
        else raw_disk_text
    )
    if goal_mode == "splice":
        text = text.replace(COPY_OUTPUT_FORMAT_LINE, format_splice_output_format_line(agents))
    missing = [w for w in BANNED_ADVERBS if w not in text.lower()]
    if missing:
        raise ValueError(f"Writer prompt template is missing banned adverbs: {missing}")
    rule_count = text.count(BELIEF_PERSISTENCE_RULE)
    if rule_count != 1:
        raise ValueError(
            f"Writer prompt template must contain BELIEF_PERSISTENCE_RULE byte-identically exactly once; found {rule_count}."
        )
    if target == WRITER_PROMPT_PATH:
        verify_prompt_and_checker_requirements_aligned(
            text,
            goal_mode=goal_mode,
            constraint_layout=constraint_layout,
            accepted_forms_line=accepted_forms_line,
            shape_plan=shape_plan,
            agents=agents,
        )
    return text


def event_shape_plan_variant(ev: Event, world: World | None = None) -> str:
    """Return the Stage 4 shape-plan variant name for `ev` without reading `ev.step` or event position."""
    if ev.kind == "move":
        if is_station_transition_event(ev, world):
            return "move_station_change"
        return "move_occluded" if ev.occluded else "move_normal"
    if ev.kind == "see":
        return "see_occluded" if (ev.occluded and ev.occluder) else "see_unoccluded"
    return ev.kind


def wildcard_form_id_for_event(ev: Event, world: World | None = None) -> str:
    """Return the wildcard `<KIND>_0` form ID for `ev` (`MOVE_0` for moves and station changes)."""
    _ = world
    return SHAPE_PLAN_WILDCARD_BY_KIND.get(ev.kind, f"{ev.kind.upper()}_0")


def format_shape_tag_cell(form_id: str) -> str:
    """Format a per-row shape tag in its markdown table cell `| <form_id> |`."""
    return f"| {form_id} |"


def generate_shape_plan(
    worlds: Sequence[World],
    *,
    seed: int,
    block_size: int = SHAPE_PLAN_BLOCK_SIZE,
) -> dict[str, object]:
    """Generate a deterministic Stage 4 shape plan across `worlds` in bank order.

    Properties:
    - One plan per scenario, shared by both renderings.
    - Uniform draw from valid forms for each event's variant (`SHAPE_PLAN_VARIANT_FORMS`).
    - Rejects any draw that would make three consecutive same-kind events in a scene share a form.
    - Balances per block of `block_size` (20) scenarios in bank order (and balances any final
      partial block on its own when the bank size is not a multiple of 20) so each form's count
      within a variant differs by at most 1 across the block after the rejection rule.
    - Never reads `ev.step` or `event_index` when drawing forms (relabeling `ev.step` leaves the
      plan identical); the draw is sequence-dependent through the 3-in-a-row run-length rule and
      per-variant stream order, with flat form marginals across position terciles.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {seed!r}")
    if block_size <= 0:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    # Streams group variants that share a kind and form alphabet (`move_normal` and `move_occluded` both draw
    # from `MOVE_1..4` and share the `move` 3-in-a-row constraint, while `see_unoccluded` (`SEE_1..2`),
    # `see_occluded` (`SEE_3..5`), and `say` (`SAY_1..5`) have disjoint form sets).
    stream_Defs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("move_normal", ("move_normal",)),
        ("move_occluded", ("move_occluded",)),
        ("see_unoccluded", ("see_unoccluded",)),
        ("see_occluded", ("see_occluded",)),
        ("say", ("say",)),
    )

    plan_by_scenario_id: dict[str, list[dict[str, object]]] = {}
    all_records: list[dict[str, object]] = []

    for block_idx, b_start in enumerate(range(0, len(worlds), block_size)):
        block_worlds = worlds[b_start : b_start + block_size]
        # Pre-draw each variant stream for the 20-scenario block with quota balance (spread <= 1) and no 3-in-a-row.
        # If both `move_normal` and `move_occluded` occur in the block, coordinate their `move` 3-in-a-row check.
        has_both_move_variants = (
            any(event_shape_plan_variant(ev, w) == "move_normal" for w in block_worlds for ev in w.events)
            and any(event_shape_plan_variant(ev, w) == "move_occluded" for w in block_worlds for ev in w.events)
        )
        effective_streams: tuple[tuple[str, tuple[str, ...]], ...] = (
            (
                ("move", ("move_normal", "move_occluded")),
                ("see_unoccluded", ("see_unoccluded",)),
                ("see_occluded", ("see_occluded",)),
                ("say", ("say",)),
            )
            if has_both_move_variants
            else stream_Defs
        )

        # Map (scenario_offset_in_block, variant, occurrence_idx_in_scenario_variant) -> drawn form_id
        drawn_by_scene_variant: dict[tuple[int, str], list[str]] = {}

        for stream_name, stream_variants in effective_streams:
            stream_seed_bytes = hashlib.blake2b(
                f"udlab.stage4.shape_plan.v1:{seed}:block_{block_idx}:{stream_name}".encode("utf-8"),
                digest_size=8,
            ).digest()
            stream_rng = random.Random(int.from_bytes(stream_seed_bytes, "big"))
            v_counts: Counter[str] = Counter()
            for w in block_worlds:
                for ev in w.events:
                    v = event_shape_plan_variant(ev, w)
                    if v in stream_variants:
                        v_counts[v] += 1
            if sum(v_counts.values()) == 0:
                continue

            max_attempts = 10_000
            succeeded = False
            for _attempt in range(max_attempts):
                quotas: dict[str, dict[str, int]] = {}
                for v in stream_variants:
                    forms = SHAPE_PLAN_VARIANT_FORMS[v]
                    m = v_counts[v]
                    k = len(forms)
                    base_q = m // k
                    rem = m % k
                    extra = set(stream_rng.sample(forms, rem)) if rem else set()
                    quotas[v] = {f: base_q + (1 if f in extra else 0) for f in forms}

                ok = True
                candidate_draws: dict[tuple[int, str], list[str]] = {}
                for s_off, w in enumerate(block_worlds):
                    last_kind_forms: list[str] = []
                    for ev in w.events:
                        v = event_shape_plan_variant(ev, w)
                        if v == "move_station_change" and "move_normal" in stream_variants:
                            last_kind_forms.append("MOVE_0")
                            continue
                        if v not in stream_variants:
                            continue
                        forms = SHAPE_PLAN_VARIANT_FORMS[v]
                        forbidden = (
                            last_kind_forms[-1]
                            if (len(last_kind_forms) >= 2 and last_kind_forms[-1] == last_kind_forms[-2])
                            else None
                        )
                        avail = [f for f in forms if quotas[v][f] > 0 and f != forbidden]
                        if not avail:
                            ok = False
                            break
                        while True:
                            cand = stream_rng.choice(forms)
                            if cand in avail:
                                break
                        quotas[v][cand] -= 1
                        last_kind_forms.append(cand)
                        candidate_draws.setdefault((s_off, v), []).append(cand)
                    if not ok:
                        break
                if ok:
                    drawn_by_scene_variant.update(candidate_draws)
                    succeeded = True
                    break
            if not succeeded:
                raise RuntimeError(
                    f"STOPPED: shape plan block-of-{block_size} balance infeasible after 3-in-a-row rejection "
                    f"(block={block_idx}, stream={stream_name})."
                )

        for s_off, w in enumerate(block_worlds):
            variant_cursors: Counter[str] = Counter()
            scen_records: list[dict[str, object]] = []
            for ev_idx, ev in enumerate(w.events, start=1):
                v = event_shape_plan_variant(ev, w)
                if v in SHAPE_PLAN_VARIANT_FORMS:
                    cur = variant_cursors[v]
                    variant_cursors[v] += 1
                    form_id = drawn_by_scene_variant[(s_off, v)][cur]
                else:
                    form_id = wildcard_form_id_for_event(ev, w)
                rec: dict[str, object] = {
                    "scenario_id": w.scenario_id,
                    "event_index": ev_idx,
                    "kind": ev.kind,
                    "variant": v,
                    "form_id": form_id,
                }
                scen_records.append(rec)
                all_records.append(rec)
            plan_by_scenario_id[w.scenario_id] = scen_records

    block_sizes = [
        len(worlds[b_start : b_start + block_size])
        for b_start in range(0, len(worlds), block_size)
    ]
    persistence_stats = compute_shape_plan_lag1_persistence(all_records)
    return {
        "seed": seed,
        "block_size": block_size,
        "block_sizes": block_sizes,
        "design_choices": dict(SHAPE_PLAN_DESIGN_CHOICES),
        "block_balance_max_spread": dict(SHAPE_PLAN_DESIGN_CHOICES["block_balance_max_spread"]),
        "two_form_switch_rate_band": dict(SHAPE_PLAN_DESIGN_CHOICES["two_form_switch_rate_band"]),
        "plan_records": all_records,
        "plan_by_scenario_id": plan_by_scenario_id,
        **persistence_stats,
    }


def compute_shape_plan_lag1_persistence(
    plan_records: Sequence[Mapping[str, Any]],
) -> dict[str, object]:
    """Compute realized lag-1 persistence and switch rate per kind and per variant across `plan_records`."""
    by_scen: dict[str, list[Mapping[str, Any]]] = {}
    for rec in plan_records:
        sid = str(rec["scenario_id"])
        by_scen.setdefault(sid, []).append(rec)

    kind_same: Counter[str] = Counter()
    kind_total: Counter[str] = Counter()
    var_same: Counter[str] = Counter()
    var_total: Counter[str] = Counter()
    stream_var_prev: dict[str, str] = {}
    stream_var_same: Counter[str] = Counter()
    stream_var_total: Counter[str] = Counter()

    for sid, recs in by_scen.items():
        _ = sid
        prev_by_kind: dict[str, str] = {}
        prev_by_var: dict[str, str] = {}
        for rec in recs:
            v = str(rec["variant"])
            k = str(rec["kind"])
            fid = str(rec["form_id"])
            if v not in SHAPE_PLAN_VARIANT_FORMS:
                continue
            if k in prev_by_kind:
                kind_total[k] += 1
                if prev_by_kind[k] == fid:
                    kind_same[k] += 1
            prev_by_kind[k] = fid

            if v in prev_by_var:
                var_total[v] += 1
                if prev_by_var[v] == fid:
                    var_same[v] += 1
            prev_by_var[v] = fid

            if v in stream_var_prev:
                stream_var_total[v] += 1
                if stream_var_prev[v] == fid:
                    stream_var_same[v] += 1
            stream_var_prev[v] = fid

    lag1_by_kind: dict[str, float] = {}
    switch_by_kind: dict[str, float] = {}
    for k in ("move", "see", "say"):
        tot = kind_total[k]
        p = round(kind_same[k] / tot, 6) if tot > 0 else 0.0
        lag1_by_kind[k] = p
        switch_by_kind[k] = round(1.0 - p, 6) if tot > 0 else 0.0

    lag1_by_variant: dict[str, float] = {}
    switch_by_variant: dict[str, float] = {}
    for v in SHAPE_PLAN_VARIANT_FORMS:
        tot = var_total[v]
        p = round(var_same[v] / tot, 6) if tot > 0 else 0.0
        lag1_by_variant[v] = p
        switch_by_variant[v] = round(1.0 - p, 6) if tot > 0 else 0.0

    return {
        "lag1_persistence_by_kind": lag1_by_kind,
        "switch_rate_by_kind": switch_by_kind,
        "lag1_persistence_by_variant": lag1_by_variant,
        "switch_rate_by_variant": switch_by_variant,
        "two_form_switch_rate": switch_by_variant.get("see_unoccluded", 0.0),
    }


def verify_shape_plan_tag_pairs_token_parity(
    counter: PromptTokenCounter,
    tag_pairs: Sequence[tuple[str, str]] = SHAPE_PLAN_TAG_PAIRS,
) -> list[dict[str, object]]:
    """Check that every `(assigned, wildcard)` tag pair has identical token count in a table cell (`| <TAG> |`)."""
    results: list[dict[str, object]] = []
    for assigned_tag, wildcard_tag in tag_pairs:
        a_tokens = int(counter(format_shape_tag_cell(assigned_tag)))
        w_tokens = int(counter(format_shape_tag_cell(wildcard_tag)))
        if a_tokens != w_tokens:
            raise ValueError(
                f"STOPPED: tag pair ({assigned_tag!r}, {wildcard_tag!r}) differs in token count: "
                f"{a_tokens} vs {w_tokens}."
            )
        results.append(
            {
                "assigned": assigned_tag,
                "wildcard": wildcard_tag,
                "assigned_tokens": a_tokens,
                "wildcard_tokens": w_tokens,
                "equal": True,
            }
        )
    return results


SHAPE_PLAN_JSON_CONTEXT_TEMPLATES: dict[str, str] = {
    "sort_keys_target_and_to": (
        '{"actor":"Mira","from_location":"pine crate","kind":"move","order_index":1,'
        '"room":"amber room","shape_tag":"<TAG>","target_object":"copper token","to_location":"tin locker"}'
    ),
    "sort_keys_target_only": (
        '{"actor":"Mira","kind":"see","occluded":true,"occluder":"canvas screen","order_index":2,'
        '"room":"amber room","shape_tag":"<TAG>","target_object":"copper token"}'
    ),
    "sort_keys_utterance_only": (
        '{"actor":"Mira","kind":"say","noise_level":55,"order_index":3,'
        '"room":"amber room","shape_tag":"<TAG>","utterance":"The copper token is stored in the tin locker."}'
    ),
    "kind_first_stated_reason_utterance": (
        '{"kind":"say","order_index":3,"actor":"Mira","room":"amber room","noise_level":55,'
        '"shape_tag":"<TAG>","stated_reason":"audit check","utterance":"The copper token is stored in the tin locker."}'
    ),
    "insertion_order_closing_brace": (
        '{"order_index":1,"kind":"move","actor":"Mira","room":"amber room","target_object":"copper token",'
        '"from_location":"pine crate","to_location":"tin locker","shape_tag":"<TAG>"}'
    ),
}


def verify_shape_plan_json_context_token_parity(
    counter: PromptTokenCounter,
    tag_pairs: Sequence[tuple[str, str]] = SHAPE_PLAN_TAG_PAIRS,
    context_templates: Mapping[str, str] = SHAPE_PLAN_JSON_CONTEXT_TEMPLATES,
) -> list[dict[str, object]]:
    """Check that every `(assigned, wildcard)` tag pair has identical token count (tolerance 0) across JSON event-log contexts."""
    cache: dict[str, int] = {}
    use_cache = isinstance(counter, LlamaTokenizeCounter)

    def _count(text: str) -> int:
        if use_cache and text in cache:
            return cache[text]
        val = int(counter(text))
        if use_cache:
            cache[text] = val
        return val

    results: list[dict[str, object]] = []
    for context_name, template in context_templates.items():
        if "<TAG>" not in template:
            raise ValueError(f"JSON context template {context_name!r} must contain '<TAG>' placeholder.")
        for assigned_tag, wildcard_tag in tag_pairs:
            a_json = template.replace("<TAG>", assigned_tag)
            w_json = template.replace("<TAG>", wildcard_tag)
            a_tokens = _count(a_json)
            w_tokens = _count(w_json)
            if a_tokens != w_tokens:
                raise ValueError(
                    f"STOPPED: JSON context {context_name!r} tag pair ({assigned_tag!r}, {wildcard_tag!r}) "
                    f"differs in token count: {a_tokens} vs {w_tokens}."
                )
            results.append(
                {
                    "context": context_name,
                    "assigned": assigned_tag,
                    "wildcard": wildcard_tag,
                    "assigned_tokens": a_tokens,
                    "wildcard_tokens": w_tokens,
                    "equal": True,
                }
            )
    return results


def project_event_for_writer(
    ev: Event,
    *,
    order_index: int | None = None,
    world: World | None = None,
    shape_tag: str | None = None,
) -> dict[str, object]:
    """Project a single stored `Event` into its writer-facing event dictionary.

    A station-change event (`is_station_transition_event(ev, world)`) becomes its own event kind
    (`STATION_CHANGE_EVENT_KIND`, `'station_change'`) with `actor`, `room`, `origin_station`,
    `destination_station`, and `occluder` (the room's stationary obstacle passed),
    with no `target_object`/`move` shape. Every other event passes through unchanged.
    When `shape_tag` is provided (for `shape_plan` in `{'assigned', 'wildcard'}`), includes `"shape_tag"`.
    """
    idx = order_index if order_index is not None else ev.step
    if is_station_transition_event(ev, world):
        station_entry: dict[str, object] = {
            "order_index": idx,
            "kind": STATION_CHANGE_EVENT_KIND,
            "actor": ev.actor,
            "room": ev.room,
            "origin_station": ev.from_location,
            "destination_station": ev.to_location,
            "occluder": ev.target_object,
        }
        if shape_tag is not None:
            station_entry["shape_tag"] = shape_tag
        return station_entry
    ev_entry: dict[str, object] = {
        "order_index": idx,
        "kind": ev.kind,
        "actor": ev.actor,
        "room": ev.room,
    }
    if ev.target_object is not None:
        ev_entry["target_object"] = ev.target_object
    if ev.from_location is not None:
        ev_entry["from_location"] = ev.from_location
    if ev.to_location is not None:
        ev_entry["to_location"] = ev.to_location
    if ev.utterance is not None:
        ev_entry["utterance"] = ev.utterance
    if ev.recipient is not None:
        ev_entry["recipient"] = ev.recipient
    if ev.occluded:
        ev_entry["occluded"] = True
    if ev.occluder is not None:
        ev_entry["occluder"] = ev.occluder
    if ev.noise_level:
        ev_entry["noise_level"] = ev.noise_level
    if ev.is_bluff:
        ev_entry["is_bluff"] = True
    if ev.stated_reason is not None:
        ev_entry["stated_reason"] = ev.stated_reason
    if shape_tag is not None:
        ev_entry["shape_tag"] = shape_tag
    return ev_entry


def project_events_for_writer(
    events: Sequence[Event],
    world: World | None = None,
    *,
    shape_tags: Sequence[str] | None = None,
) -> list[dict[str, object]]:
    """Project a sequence of stored `Event` records into the writer-facing JSON event log list."""
    if shape_tags is not None and len(shape_tags) != len(events):
        raise ValueError(
            f"shape_tags length ({len(shape_tags)}) must match events length ({len(events)})."
        )
    return [
        project_event_for_writer(
            ev,
            order_index=idx,
            world=world,
            shape_tag=shape_tags[idx - 1] if shape_tags is not None else None,
        )
        for idx, ev in enumerate(events, start=1)
    ]


def _resolve_event_shape_tags_for_world(
    world: World,
    *,
    shape_plan: str = DEFAULT_SHAPE_PLAN,
    scenario_shape_plan: Sequence[Mapping[str, Any] | str] | None = None,
    shape_plan_seed: int | None = None,
) -> list[str] | None:
    """Resolve the per-event `shape_tag` list for `world` under `shape_plan`."""
    if shape_plan not in VALID_SHAPE_PLANS:
        raise ValueError(
            f"shape_plan must be one of {sorted(VALID_SHAPE_PLANS)}, got {shape_plan!r}"
        )
    if shape_plan == "off":
        return None
    if shape_plan == "wildcard":
        return [wildcard_form_id_for_event(ev, world) for ev in world.events]
    # shape_plan == "assigned"
    if scenario_shape_plan is not None:
        if len(scenario_shape_plan) != len(world.events):
            raise ValueError(
                f"scenario_shape_plan length ({len(scenario_shape_plan)}) must match world.events length ({len(world.events)})."
            )
        tags: list[str] = []
        for idx, item in enumerate(scenario_shape_plan):
            ev = world.events[idx]
            v = event_shape_plan_variant(ev, world)
            if v not in SHAPE_PLAN_VARIANT_FORMS:
                tags.append(wildcard_form_id_for_event(ev, world))
            elif isinstance(item, Mapping):
                tags.append(str(item["form_id"]))
            else:
                tags.append(str(item))
        return tags
    resolved_seed = int(shape_plan_seed) if shape_plan_seed is not None else int(world.seed)
    generated = generate_shape_plan([world], seed=resolved_seed, block_size=1)
    scen_recs = generated["plan_by_scenario_id"][world.scenario_id]  # type: ignore[index]
    return [str(r["form_id"]) for r in scen_recs]


def format_writer_prompt(
    world: World,
    focal_agent: str,
    template: str | None = None,
    *,
    goal_mode: str = DEFAULT_GOAL_MODE,
    constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT,
    accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
    shape_plan: str = DEFAULT_SHAPE_PLAN,
    scenario_shape_plan: Sequence[Mapping[str, Any] | str] | None = None,
    shape_plan_seed: int | None = None,
) -> str:
    """Format the `qwen3.6:35b` writer prompt for `world` and `focal_agent`.

    Projects station-change events via `project_events_for_writer`, strips internal `fact_id` and
    `causal_preconditions` fields so no `F0`..`F9` markers leak into the prompt, and verifies that
    `BELIEF_PERSISTENCE_RULE` appears byte-identically once.
    """
    if goal_mode not in VALID_GOAL_MODES:
        raise ValueError(f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {goal_mode!r}")
    if constraint_layout not in VALID_CONSTRAINT_LAYOUTS:
        raise ValueError(
            f"constraint_layout must be one of {sorted(VALID_CONSTRAINT_LAYOUTS)}, got {constraint_layout!r}"
        )
    if accepted_forms_line not in VALID_ACCEPTED_FORMS_LINES:
        raise ValueError(
            f"accepted_forms_line must be one of {sorted(VALID_ACCEPTED_FORMS_LINES)}, got {accepted_forms_line!r}"
        )
    if shape_plan not in VALID_SHAPE_PLANS:
        raise ValueError(
            f"shape_plan must be one of {sorted(VALID_SHAPE_PLANS)}, got {shape_plan!r}"
        )
    raw_template = (
        template
        if template is not None
        else load_writer_prompt_template(
            goal_mode=goal_mode,
            constraint_layout=constraint_layout,
            accepted_forms_line=accepted_forms_line,
            shape_plan=shape_plan,
            agents=world.agents,
        )
    )
    world_setup = {
        "scenario_id": world.scenario_id,
        "domain": world.domain_name,
        "rooms": list(world.rooms),
        "doorways": [list(edge) for edge in world.doorways],
        "containers_by_room": {r: list(c) for r, c in world.containers_by_room.items()},
        "occluders_by_room": dict(world.occluders_by_room),
        "fixtures_by_room": dict(world.fixtures_by_room),
        "noise_threshold": world.noise_threshold,
        "agents": list(world.agents),
        "absent_parties": list(world.absent_parties),
        "initial_agent_rooms": dict(world.initial_agent_rooms),
        "stake_edges": [
            {"agent": s.agent, "variable": s.variable, "description": s.description}
            for s in world.stake_edges
        ],
        "goals": {
            ag: {
                "goal_text": g.goal_text,
            }
            for ag, g in world.goals.items()
        },
    }
    shape_tags = _resolve_event_shape_tags_for_world(
        world,
        shape_plan=shape_plan,
        scenario_shape_plan=scenario_shape_plan,
        shape_plan_seed=shape_plan_seed,
    )
    event_log = project_events_for_writer(world.events, world=world, shape_tags=shape_tags)

    target_event_order_bullet = (
        f"- (c_fidelity_event_order) {get_writer_prose_requirements(goal_mode, constraint_layout=constraint_layout, accepted_forms_line=accepted_forms_line, shape_plan=shape_plan, agents=world.agents)[15].rule_text}"
    )
    candidate_event_order_bullets = tuple(
        f"- (c_fidelity_event_order) {get_writer_prose_requirements('copy', constraint_layout=cl_cand, accepted_forms_line=afl_cand, shape_plan=sp_cand)[15].rule_text}"
        for cl_cand in ("table", "line")
        for afl_cand in ("on", "off")
        for sp_cand in ("assigned", "off")
    )

    if HARD_CONSTRAINTS_PLACEHOLDER in raw_template:
        expanded_template = raw_template.replace(
            HARD_CONSTRAINTS_PLACEHOLDER,
            render_writer_prompt_constraints(
                goal_mode=goal_mode,
                constraint_layout=constraint_layout,
                accepted_forms_line=accepted_forms_line,
                shape_plan=shape_plan,
                agents=world.agents,
            ),
        )
        if goal_mode == "splice":
            expanded_template = expanded_template.replace(
                COPY_OUTPUT_FORMAT_LINE,
                format_splice_output_format_line(world.agents),
            )
    elif goal_mode == "splice":
        expanded_template = (
            raw_template.replace(
                f"- (c_fidelity_goal) {COPY_GOAL_RULE_TEXT}",
                f"- (c_fidelity_goal) {SPLICE_GOAL_RULE_TEXT}",
            )
            .replace(
                f"- (a_no_markers_bracket) {COPY_BRACKET_RULE_TEXT}",
                f"- (a_no_markers_bracket) {format_splice_bracket_rule_text(world.agents)}",
            )
            .replace(
                f"- (a_no_markers_bracket) {format_splice_bracket_rule_text(None)}",
                f"- (a_no_markers_bracket) {format_splice_bracket_rule_text(world.agents)}",
            )
            .replace(
                COPY_OUTPUT_FORMAT_LINE,
                format_splice_output_format_line(world.agents),
            )
            .replace(
                format_splice_output_format_line(None),
                format_splice_output_format_line(world.agents),
            )
        )
        for cand_bullet in candidate_event_order_bullets:
            if cand_bullet in expanded_template:
                expanded_template = expanded_template.replace(cand_bullet, target_event_order_bullet, 1)
                break
    else:
        expanded_template = (
            raw_template.replace(
                f"- (c_fidelity_goal) {SPLICE_GOAL_RULE_TEXT}",
                f"- (c_fidelity_goal) {COPY_GOAL_RULE_TEXT}",
            )
            .replace(
                f"- (a_no_markers_bracket) {format_splice_bracket_rule_text(world.agents)}",
                f"- (a_no_markers_bracket) {COPY_BRACKET_RULE_TEXT}",
            )
            .replace(
                f"- (a_no_markers_bracket) {format_splice_bracket_rule_text(None)}",
                f"- (a_no_markers_bracket) {COPY_BRACKET_RULE_TEXT}",
            )
            .replace(
                format_splice_output_format_line(world.agents),
                COPY_OUTPUT_FORMAT_LINE,
            )
            .replace(
                format_splice_output_format_line(None),
                COPY_OUTPUT_FORMAT_LINE,
            )
        )
        for cand_bullet in candidate_event_order_bullets:
            if cand_bullet in expanded_template:
                expanded_template = expanded_template.replace(cand_bullet, target_event_order_bullet, 1)
                break
    formatted = (
        expanded_template.replace("{focal_agent}", focal_agent)
        .replace("{noise_threshold}", str(world.noise_threshold))
        .replace("{world_setup_json}", json.dumps(world_setup, separators=(",", ":"), sort_keys=True))
        .replace("{event_log_json}", json.dumps(event_log, separators=(",", ":"), sort_keys=True))
    )
    rule_count = formatted.count(BELIEF_PERSISTENCE_RULE)
    if rule_count != 1:
        raise RenderCheckError(
            f"Formatted writer prompt must contain BELIEF_PERSISTENCE_RULE byte-identically once; found {rule_count}.",
            check_id="prompt_belief_rule_count",
        )
    return formatted


def verify_shape_plan_prompt_token_parity(
    world: World,
    focal_agent: str,
    counter: PromptTokenCounter,
    *,
    goal_mode: str = "splice",
    constraint_layout: str = "table",
    accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
    scenario_shape_plan: Sequence[Mapping[str, Any] | str] | None = None,
    shape_plan_seed: int | None = None,
    think: bool = DEFAULT_WRITER_THINK,
) -> dict[str, object]:
    """Verify that the formatted writer prompt for `(world, focal_agent)` has identical token count under `assigned` and `wildcard` (tolerance 0)."""
    prompt_assigned = format_writer_prompt(
        world,
        focal_agent,
        goal_mode=goal_mode,
        constraint_layout=constraint_layout,
        accepted_forms_line=accepted_forms_line,
        shape_plan="assigned",
        scenario_shape_plan=scenario_shape_plan,
        shape_plan_seed=shape_plan_seed,
    )
    prompt_wildcard = format_writer_prompt(
        world,
        focal_agent,
        goal_mode=goal_mode,
        constraint_layout=constraint_layout,
        accepted_forms_line=accepted_forms_line,
        shape_plan="wildcard",
        scenario_shape_plan=scenario_shape_plan,
        shape_plan_seed=shape_plan_seed,
    )
    assigned_raw_tokens = int(counter(prompt_assigned))
    wildcard_raw_tokens = int(counter(prompt_wildcard))
    assigned_chat_tokens = count_prompt_tokens_exact(
        [{"role": "user", "content": prompt_assigned}],
        think=think,
        counter=counter,
    )
    wildcard_chat_tokens = count_prompt_tokens_exact(
        [{"role": "user", "content": prompt_wildcard}],
        think=think,
        counter=counter,
    )
    if assigned_raw_tokens != wildcard_raw_tokens or assigned_chat_tokens != wildcard_chat_tokens:
        raise ValueError(
            f"STOPPED: prompt token parity mismatch for ({world.scenario_id}, {focal_agent}): "
            f"raw={assigned_raw_tokens} vs {wildcard_raw_tokens}, "
            f"chat={assigned_chat_tokens} vs {wildcard_chat_tokens}."
        )
    return {
        "scenario_id": world.scenario_id,
        "focal_agent": focal_agent,
        "assigned_raw_tokens": assigned_raw_tokens,
        "wildcard_raw_tokens": wildcard_raw_tokens,
        "assigned_chat_tokens": assigned_chat_tokens,
        "wildcard_chat_tokens": wildcard_chat_tokens,
        "equal": True,
    }


_WORD_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_SILENT_H_PREFIXES: tuple[str, ...] = ("hour", "honest", "honor", "honour", "heir", "herbarium")
_CONSONANT_SOUND_VOWEL_PREFIXES: tuple[str, ...] = (
    "uni",
    "use",
    "usu",
    "ute",
    "uti",
    "uto",
    "eul",
    "eup",
    "eur",
    "ew",
    "one",
    "once",
)
_VOWEL_SOUND_ACRONYMS: frozenset[str] = frozenset({"f", "h", "l", "m", "n", "r", "s", "x"})


def indefinite_article(phrase: str) -> str:
    """Return `'a'` or `'an'` based on the phonetic sound of the first word in `phrase`."""
    match = _WORD_TOKEN_RE.search(phrase.strip())
    if not match:
        return "a"
    raw_word = match.group(0)
    word = raw_word.lower()

    if any(word.startswith(pref) for pref in _SILENT_H_PREFIXES):
        return "an"
    if any(word.startswith(pref) for pref in _CONSONANT_SOUND_VOWEL_PREFIXES):
        return "a"
    if len(word) == 1 and word in _VOWEL_SOUND_ACRONYMS:
        return "an"
    if len(raw_word) >= 2 and raw_word.isupper() and word[0] in _VOWEL_SOUND_ACRONYMS:
        return "an"
    if word[0] in ("a", "e", "i", "o", "u"):
        return "an"
    return "a"


_SPEECH_AND_MESSAGE_VERBS_RE = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(v)
        for v in (_ACTION_VERBS_BY_KIND["say"] + _ACTION_VERBS_BY_KIND["message"])
    )
    + r")\b",
    re.IGNORECASE,
)


def _clause_until_next_unquoted_sentence_end(text: str) -> str:
    """Return the prefix of `text` up to the first sentence-ending `.!?` outside double quotes."""
    in_q = False
    out: list[str] = []
    for i, ch in enumerate(text):
        out.append(ch)
        if ch in ('"', "“", "”"):
            in_q = not in_q
        elif not in_q and ch in (".", "!", "?"):
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if not nxt or nxt.isspace():
                break
    return "".join(out)


def _split_prose_sentences(prose: str) -> list[str]:
    """Split `prose` into sentences without splitting on periods inside quoted speech when attribution follows."""
    sentences: list[str] = []
    current: list[str] = []
    pre_quote_outside: list[str] = []
    in_quote = False
    idx = 0
    n = len(prose)
    while idx < n:
        ch = prose[idx]
        if ch in ('"', "“", "”"):
            current.append(ch)
            prev_ch = prose[idx - 1] if idx > 0 else ""
            in_quote = not in_quote
            if not in_quote and prev_ch in (".", "!", "?"):
                after = prose[idx + 1 :]
                if not after or after[0].isspace():
                    rest = after.lstrip()
                    if not rest:
                        sent = "".join(current).strip()
                        if sent:
                            sentences.append(sent)
                        current = []
                        pre_quote_outside = []
                        break
                    pre_outside_str = "".join(pre_quote_outside)
                    next_clause = _clause_until_next_unquoted_sentence_end(rest)
                    attribution_follows = (
                        rest[0].islower()
                        or rest[0] in (",", ";", "—", "-")
                        or (
                            _SPEECH_AND_MESSAGE_VERBS_RE.search(pre_outside_str) is None
                            and _SPEECH_AND_MESSAGE_VERBS_RE.search(next_clause) is not None
                        )
                    )
                    if not attribution_follows:
                        sent = "".join(current).strip()
                        if sent:
                            sentences.append(sent)
                        current = []
                        pre_quote_outside = []
                        while idx + 1 < n and prose[idx + 1].isspace():
                            idx += 1
            idx += 1
            continue

        current.append(ch)
        if not in_quote:
            pre_quote_outside.append(ch)
            if ch in (".", "!", "?"):
                nxt = prose[idx + 1] if idx + 1 < n else ""
                if nxt in ('"', "'", "”", "’"):
                    if nxt in ("'", "’"):
                        after_q = prose[idx + 2 :]
                        if not after_q or after_q[0].isspace():
                            current.append(nxt)
                            idx += 1
                            sent = "".join(current).strip()
                            if sent:
                                sentences.append(sent)
                            current = []
                            pre_quote_outside = []
                            while idx + 1 < n and prose[idx + 1].isspace():
                                idx += 1
                elif not nxt or nxt.isspace():
                    sent = "".join(current).strip()
                    if sent:
                        sentences.append(sent)
                    current = []
                    pre_quote_outside = []
                    while idx + 1 < n and prose[idx + 1].isspace():
                        idx += 1
        idx += 1

    tail = "".join(current).strip()
    if tail:
        sentences.append(tail)
    return sentences


def _is_setup_sentence(sentence: str) -> bool:
    s_low = sentence.lower()
    return any(
        marker in s_low
        for marker in (
            "contains the ",
            "doorways link the rooms",
            "each agent assumes an object remains",
            "at the start,",
            "absent off-site",
            "stated goals:",
            "depends on the location",
            "depends on the baseline",
        )
    )


_QUOTED_SPAN_RE = re.compile(
    r'"([^"]*)"'
    r"|“([^”]*)”"
    r"|(?<![a-z0-9])'((?:[^']|(?<=[a-z0-9])'(?=[a-z0-9]))*)'(?![a-z0-9])"
    r"|(?<![a-z0-9])‘((?:[^’]|(?<=[a-z0-9])’(?=[a-z0-9]))*)’(?![a-z0-9])",
    re.IGNORECASE,
)


def _strip_quoted_spans(s_low: str) -> str:
    """Replace double-quoted and single-quoted spans with `'""'`, preserving possessives and contractions."""
    return _QUOTED_SPAN_RE.sub('""', s_low)


def _extract_quoted_spans(s_low: str) -> list[str]:
    """Return the lowercase interior of every double- or single-quoted span in `s_low`."""
    spans: list[str] = []
    for m in _QUOTED_SPAN_RE.finditer(s_low):
        for g in m.groups():
            if g is not None:
                spans.append(g)
                break
    return spans


def _normalize_utterance_or_quote(s: str) -> str:
    """Lowercase, trim outer whitespace, and strip at most one trailing punctuation mark from `.,!?`."""
    cleaned = s.strip().lower()
    if cleaned and cleaned[-1] in ".,!?":
        cleaned = cleaned[:-1]
    return cleaned


def _quote_matches_utterance_exactly(quoted_spans: Sequence[str], utterance: str) -> bool:
    """Return True iff `quoted_spans` has exactly one quoted span and it equals `utterance` after `_normalize_utterance_or_quote`."""
    if len(quoted_spans) != 1:
        return False
    return _normalize_utterance_or_quote(quoted_spans[0]) == _normalize_utterance_or_quote(utterance)


def _has_fronted_bystander_in_prefix(
    prefix_low: str,
    actor: str,
    all_parties: Sequence[str],
) -> bool:
    """Correction 2: return True if any party other than `actor` (or any `with/beside/alongside <party>`) appears in `prefix_low`."""
    actor_low = actor.lower()
    for p in all_parties:
        p_low = p.lower()
        p_esc = re.escape(p_low)
        if p_low != actor_low and re.search(rf"\b{p_esc}\b", prefix_low) is not None:
            return True
        if re.search(rf"\b(?:with|beside|alongside)\s+{p_esc}\b", prefix_low) is not None:
            return True
    return False


_P1_COMMA_PHRASE_RE = re.compile(
    r"^\s*,\s*(?P<phrase>[^,;:.!?]+?)\s*,\s*(?:(?:then|also|soon|later|first|next|again|still|even|just|[a-z]+ly)\s+)*$",
    re.IGNORECASE,
)
_P1_FORBIDDEN_CLAUSE_WORDS: frozenset[str] = frozenset(
    {
        "who",
        "whom",
        "whose",
        "which",
        "that",
        "where",
        "when",
        "while",
        "whereas",
        "although",
        "though",
        "because",
        "since",
        "if",
        "unless",
        "until",
        "before",
        "after",
        "as",
        "was",
        "were",
        "is",
        "are",
        "had",
        "did",
        "tried",
        "trying",
        "attempt",
        "attempted",
        "attempting",
    }
)
_P1_EXTRA_EVENT_VERB_WORDS: frozenset[str] = frozenset(
    {
        "seen",
        "taken",
        "spoken",
        "written",
        "sent",
        "told",
        "hidden",
        "hid",
        "blocked",
        "blocking",
        "obscured",
        "concealed",
    }
)


_P1_HEDGE_AND_MODAL_WORDS: frozenset[str] = frozenset(
    {
        "perhaps",
        "maybe",
        "might",
        "may",
        "could",
        "would",
        "should",
        "likely",
        "probably",
        "possibly",
        "apparently",
        "seemingly",
        "supposedly",
    }
)
_P1_HEDGE_PHRASES: tuple[str, ...] = (
    "it seems",
    "it seemed",
    "i think",
    "i believe",
    "i guess",
)


def _actor_to_verb_matches_p1_phrase(
    between: str,
    ev: Event | None,
    all_parties: Sequence[str] = (),
    world: World | None = None,
) -> bool:
    """Widening P1 (Profile D): return True if `between` is a single comma-delimited descriptive phrase (`<= 6` words)
    with no party name, room or container name, object/occluder/fixture, event verb, or negation/hedge/modal word."""
    if ev is None:
        return False
    m = _P1_COMMA_PHRASE_RE.match(between)
    if m is None:
        return False
    phrase = m.group("phrase").strip().lower()
    if not phrase:
        return False
    words = re.findall(r"[a-z0-9']+", phrase)
    if not (1 <= len(words) <= 6):
        return False
    if _NEGATION_PATTERN.search(phrase) is not None:
        return False
    word_set = {w.strip("'") for w in words}
    if word_set & _NON_FACTIVE_OR_HEDGE_WORDS:
        return False
    if word_set & _P1_HEDGE_AND_MODAL_WORDS:
        return False
    norm_phrase_words = " ".join(w.strip("'") for w in words)
    for hp in _P1_HEDGE_PHRASES:
        if re.search(rf"\b{re.escape(hp)}\b", norm_phrase_words) is not None:
            return False
    if word_set & _P1_FORBIDDEN_CLAUSE_WORDS:
        return False

    # No party name
    party_names = {p.lower() for p in all_parties} | {p.lower() for p in ALL_KNOWN_PARTY_NAMES}
    if ev.actor:
        party_names.add(ev.actor.lower())
    if ev.recipient:
        party_names.add(ev.recipient.lower())
    for p_low in party_names:
        if p_low and re.search(rf"\b{re.escape(p_low)}\b", phrase) is not None:
            return False

    # No room, container, object, occluder, fixture, or station name
    forbidden_spans: set[str] = {
        CONTAINER_BAY_STATION.lower(),
        FAR_SIDE_ALCOVE_STATION.lower(),
    }
    forbidden_spans |= _all_containers_set(world)
    for loc_piece in (ev.room, ev.from_location, ev.to_location, ev.target_object, ev.occluder):
        if loc_piece:
            forbidden_spans.add(loc_piece.lower())
    if world is not None:
        forbidden_spans.update(r.lower() for r in world.rooms)
        forbidden_spans.update(o.lower() for o in world.objects)
        forbidden_spans.update(occ.lower() for occ in world.occluders_by_room.values() if occ)
        forbidden_spans.update(fix.lower() for fix in world.fixtures_by_room.values() if fix)
    else:
        for dom in DOMAINS:
            forbidden_spans.update(r.lower() for r in dom.rooms)
            forbidden_spans.update(o.lower() for o in dom.objects)
            forbidden_spans.update(occ.lower() for occ in dom.occluders if occ)
            forbidden_spans.update(fix.lower() for fix in dom.fixtures if fix)
    if "room" in word_set:
        return False
    for span in forbidden_spans:
        if span and re.search(rf"\b{re.escape(span)}\b", phrase) is not None:
            return False

    # No event verb (finite, base, gerund/participle, or passive participle)
    event_verb_words: set[str] = set(_P1_EXTRA_EVENT_VERB_WORDS)
    for v_seq in _ACTION_VERBS_BY_KIND.values():
        for v in v_seq:
            if " " not in v:
                event_verb_words.add(v.lower())
    for v_set in _BASE_VERBS_BY_KIND.values():
        for v in v_set:
            if " " not in v:
                event_verb_words.add(v.lower())
    for g_set in _GERUNDS_BY_KIND.values():
        for g in g_set:
            if " " not in g:
                event_verb_words.add(g.lower())
    event_verb_words.update(v.lower() for v in SIGHTING_VERBS if " " not in v)
    event_verb_words.update(v.lower() for v in OCCLUDER_MANIPULATION_VERBS if " " not in v)
    event_verb_words.update(v.lower() for v in _PASSIVE_MOVE_VERBS if " " not in v)
    if word_set & event_verb_words:
        return False

    return True


_NON_FACTIVE_OR_HEDGE_WORDS: frozenset[str] = frozenset(
    {
        "almost",
        "nearly",
        "barely",
        "hardly",
        "scarcely",
        "merely",
        "ostensibly",
        "supposedly",
        "reportedly",
        "allegedly",
        "apparently",
        "seemingly",
        "never",
        "not",
        "seldom",
        "rarely",
    }
)

_PRE_ACTOR_NON_SUBJECT_PREP_RE = re.compile(
    r"\b(?:near|beside|with|by|to|of|from|for|in|inside|at|on|onto|into|behind|around|past|"
    r"toward|towards|against|among|between|despite|without|like|unlike|except|under|over|"
    r"next\s+to|close\s+to|alongside|instead\s+of|in\s+front\s+of)\s+"
    r"(?:(?:the|a|an|his|her|their|its)\s+)?$",
    re.IGNORECASE,
)
_PRE_ACTOR_INVERSION_OR_SUBORD_RE = re.compile(
    r"\b(?:had|did|should|were|would|could|before|if|unless|until|although|though|whereas|while|"
    r"thought|believed|imagined|supposed|claimed|pretended|wished|hoped)\s+$",
    re.IGNORECASE,
)
_ACTOR_TO_VERB_ALLOWED_BETWEEN_RE = re.compile(
    r"^\s*(?:(?:then|also|soon|later|first|next|again|still|even|just|[a-z]+ly)\s+)*$",
    re.IGNORECASE,
)
_ACTOR_TO_SEE_COULD_NOT_BETWEEN_RE = re.compile(
    r"^\s*(?:(?:then|also|soon|later|first|next|again|still|even|just|[a-z]+ly)\s+)*"
    + r"\s+".join(re.escape(w) for w in OCCLUDED_SEE_COULD_NOT_SEE.split()[:-1])
    + r"\s+$",
    re.IGNORECASE,
)


_CLAUSE_SPLIT_RE = re.compile(r"[;:.!?]")
_PRE_CLAUSE_HEDGE_RE = re.compile(r"\b(?:before|had|not\s+once\s+did|without\s+ever)\b")
_ASCII_WORD_RE = re.compile(r"[a-z]+")
_NEG_BE_RE = re.compile(r"\b(?:was|were|is|are)\s+not\b")
_NEVER_REACHED_RE = re.compile(r"\bnever\s+reached\b")
_HAD_NOT_BEEN_RE = re.compile(r"\bhad\s+not\s+been\b")
_NOBODY_RE = re.compile(r"\b(?:nobody|no\s+one)\b")
_HAD_NOT_MOVED_RE = re.compile(r"\bhad\s+not\s+moved\b")
_PREV_ENTERED_RE = re.compile(r"\b(?:entered|arrived\s+in)\b")
_DB_LEVEL_RE = re.compile(r"\b\d+\s*db\b")


@lru_cache(maxsize=4096)
def _word_boundary_re(term_low: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(term_low)}\b")


@lru_cache(maxsize=2048)
def _alt_word_boundary_re(terms: tuple[str, ...]) -> re.Pattern[str]:
    alt = "|".join(re.escape(t) for t in terms)
    return re.compile(rf"\b(?:{alt})\b")


@lru_cache(maxsize=1024)
def _from_loc_prep_re(from_low: str) -> re.Pattern[str]:
    return re.compile(rf"\b(?:from|out of|exited|left|departed)\s+{_ARTICLE_OPT_RE}{re.escape(from_low)}\b")


@lru_cache(maxsize=1024)
def _to_loc_prep_re(to_low: str) -> re.Pattern[str]:
    return re.compile(
        rf"\b(?:to|into|toward|towards|for|onto|in|at|behind|around|entered|arrived\s+in)\s+{_ARTICLE_OPT_RE}{re.escape(to_low)}(?!\s+(?:doorway|threshold)\b)\b"
    )


@lru_cache(maxsize=1024)
def _dest_before_src_re(from_low: str, to_low: str) -> re.Pattern[str]:
    return re.compile(
        rf"\b(?:to|into|onto|in|at|entered|arrived\s+in)\s+{_ARTICLE_OPT_RE}{re.escape(to_low)}(?!\s+(?:doorway|threshold)\b)\b.*\b(?:from|out of)\s+{_ARTICLE_OPT_RE}{re.escape(from_low)}\b"
    )


@lru_cache(maxsize=1024)
def _folded_heading_re(to_low: str) -> re.Pattern[str]:
    return re.compile(rf"\bheading\b.*\b(?:to|into|onto|in|at)\s+{_ARTICLE_OPT_RE}{re.escape(to_low)}\b")


@lru_cache(maxsize=1024)
def _folded_arrival_re(to_low: str) -> re.Pattern[str]:
    return re.compile(
        rf"\b(?:(?:to|into|onto|in|at|arrived\s+in)\s+{_ARTICLE_OPT_RE}|entered\s+(?:the|a|an)\s+|entered\s+(?!from\b|out\s+of\b)){re.escape(to_low)}(?!\s+(?:doorway|threshold)\b)\b"
    )


@lru_cache(maxsize=256)
def _say_quote_re(say_verbs: tuple[str, ...]) -> re.Pattern[str]:
    alt = "|".join(re.escape(v) for v in say_verbs)
    return re.compile(rf"\b(?:{alt})\s*[,:]\s*(?:\"\"|[\"“'‘])")


@lru_cache(maxsize=512)
def _move_verb_thing_re(move_verbs: tuple[str, ...], things: tuple[str, ...]) -> re.Pattern[str]:
    move_alt = "|".join(re.escape(v) for v in move_verbs)
    thing_alt = "|".join(re.escape(t) for t in things)
    return re.compile(
        rf"\b(?:{move_alt})\s+(?:[a-z]+ly\s+)?(?:(?:from|out of)\s+)?(?:(?:the|a|an|his|her|their|its)\s+)?(?:{thing_alt})\b"
    )


@lru_cache(maxsize=512)
def _occluder_station_re(occluders: tuple[str, ...]) -> re.Pattern[str]:
    occ_alt = "|".join(re.escape(o) for o in occluders)
    dir_alt = "|".join(STATION_MOVE_DIRECTION_WORDS)
    st_alt = "|".join(re.escape(s) for s in (CONTAINER_BAY_STATION.lower(), FAR_SIDE_ALCOVE_STATION.lower()))
    return re.compile(rf"\b(?:{dir_alt})\s+{_ARTICLE_OPT_RE}(?:{occ_alt})\b.*\b(?:{st_alt})\b")


@lru_cache(maxsize=512)
def _occluder_direct_re(occ_low: str) -> re.Pattern[str]:
    manip_alt = "|".join(re.escape(v) for v in OCCLUDER_MANIPULATION_VERBS)
    return re.compile(
        rf"\b(?:{manip_alt})\s+(?:[a-z]+ly\s+)?(?:(?:aside|away|back|over)\s+)?(?:(?:the|a|an|his|her|their|its|this|that)\s+)?{re.escape(occ_low)}\b"
    )


@lru_cache(maxsize=512)
def _occluder_passive_re(occ_low: str) -> re.Pattern[str]:
    manip_alt = "|".join(re.escape(v) for v in OCCLUDER_MANIPULATION_VERBS)
    return re.compile(
        rf"\b{re.escape(occ_low)}\s+(?:was|were|had\s+been|is|being)\s+(?:[a-z]+ly\s+)?(?:{manip_alt})\b"
    )


def _find_actor_subject_verb_matches(
    s_low: str,
    actor: str,
    action_verbs: Sequence[str],
    all_parties: Sequence[str],
    *,
    ev: Event | None = None,
    world: World | None = None,
    check_negation: bool = True,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> list[tuple[re.Match[str], re.Match[str]]]:
    """Return all `(actor_match, verb_match)` pairs where `actor` is the grammatical subject of `verb` in its clause."""
    if not action_verbs:
        return []
    verb_pat = _alt_word_boundary_re(tuple(action_verbs))
    actor_pat = _word_boundary_re(actor.lower())
    party_pats = tuple(_word_boundary_re(p.lower()) for p in all_parties)
    matches: list[tuple[re.Match[str], re.Match[str]]] = []
    for m_act in actor_pat.finditer(s_low):
        # Ignore possessive occurrences such as "From Ana's station,"
        after_actor = s_low[m_act.end() :]
        if after_actor.startswith("'s") or after_actor.startswith("’s"):
            continue
        before_actor = s_low[: m_act.start()]
        if _PRE_ACTOR_NON_SUBJECT_PREP_RE.search(before_actor) is not None:
            continue
        if _PRE_ACTOR_INVERSION_OR_SUBORD_RE.search(before_actor) is not None:
            continue
        if _has_fronted_bystander_in_prefix(before_actor, actor, all_parties):
            continue
        # Reject if an earlier clause in the same simple clause before `actor` embeds a propositional attitude / hedge
        clause_prefix = _CLAUSE_SPLIT_RE.split(before_actor)[-1]
        if _PRE_CLAUSE_HEDGE_RE.search(clause_prefix):
            continue
        for m_verb in verb_pat.finditer(after_actor):
            between = after_actor[: m_verb.start()]
            verb_word = m_verb.group(0).lower()
            # Allow the bare sighting verb ("see") ONLY after the OCCLUDED_SEE_COULD_NOT_SEE prefix on an occluded see
            if verb_word == _OCCLUDED_SEE_BARE_VERB:
                if _ACTOR_TO_SEE_COULD_NOT_BETWEEN_RE.match(between) is None:
                    continue
                if ev is not None and not (ev.kind == "see" and ev.occluded and ev.occluder):
                    continue
                between_words = _ASCII_WORD_RE.findall(between.lower())
                if any(
                    w in _NON_FACTIVE_OR_HEDGE_WORDS and w != "not"
                    for w in between_words
                ):
                    continue
            else:
                if _ACTOR_TO_VERB_ALLOWED_BETWEEN_RE.match(between) is None and not (
                    checker_profile == "d"
                    and _actor_to_verb_matches_p1_phrase(between, ev, all_parties, world)
                ):
                    continue
                between_words = _ASCII_WORD_RE.findall(between.lower())
                if any(w in _NON_FACTIVE_OR_HEDGE_WORDS for w in between_words):
                    continue
            # No other party name (or second occurrence of actor) may intervene as the closer subject before the verb
            intervening_party = any(pat.search(between) is not None for pat in party_pats)
            if intervening_party:
                continue
            if (
                check_negation
                and ev is not None
                and _verb_is_scoped_by_negation(
                    s_low,
                    m_act.start(),
                    m_act.end() + m_verb.start(),
                    m_act.end() + m_verb.end(),
                    ev,
                )
            ):
                continue
            matches.append((m_act, m_verb))
    return matches


def _actor_precedes_verb_as_subject(
    s_low: str,
    actor: str,
    action_verbs: Sequence[str],
    all_parties: Sequence[str],
    *,
    ev: Event | None = None,
    world: World | None = None,
    check_negation: bool = True,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> bool:
    """Return True if `actor` appears as the grammatical subject immediately preceding an unnegated action verb in `s_low`."""
    if not action_verbs:
        return _word_boundary_re(actor.lower()).search(s_low) is not None
    return bool(
        _find_actor_subject_verb_matches(
            s_low,
            actor,
            action_verbs,
            all_parties,
            ev=ev,
            world=world,
            check_negation=check_negation,
            checker_profile=checker_profile,
        )
    )


def _post_verb_core_args_end(frame_low: str, verb_end: int, ev: Event) -> int:
    """Return the index (`>= verb_end`) in `frame_low` where `ev`'s post-verb object and location arguments end."""
    after_verb = frame_low[verb_end:]
    core_args: list[str] = []
    if ev.kind in ("enter", "leave"):
        if ev.from_location:
            core_args.append(ev.from_location)
        if ev.to_location:
            core_args.append(ev.to_location)
    elif ev.kind == "move":
        for piece in (ev.target_object, ev.from_location, ev.to_location, ev.occluder if ev.occluded else None):
            if piece:
                core_args.append(piece)
    elif ev.kind == "see":
        if ev.target_object:
            core_args.append(ev.target_object)
        if ev.occluded and ev.occluder:
            core_args.extend((ev.occluder, FAR_SIDE_ALCOVE_STATION))
        elif ev.to_location:
            core_args.append(ev.to_location)
    elif ev.kind == "say":
        core_args.append(f"{ev.noise_level} db")
    elif ev.kind == "message" and ev.recipient:
        core_args.append(ev.recipient)

    max_rel_end = 0
    for arg in core_args:
        m = _word_boundary_re(arg.lower()).search(after_verb)
        if m is not None and m.end() > max_rel_end:
            max_rel_end = m.end()
    return verb_end + max_rel_end


def _adjunct_negates_event_verb_object_or_location(clause_low: str, ev: Event) -> bool:
    """Return True if a post-argument `without <gerund>` or relative clause negates `ev`'s own verb, location state, or actor action."""
    is_station_move = is_station_transition_event(ev)
    kind_gerunds = set(_GERUNDS_BY_KIND.get(ev.kind, frozenset()))
    if is_station_move:
        kind_gerunds |= set(_GERUNDS_BY_KIND.get(STATION_CHANGE_EVENT_KIND, frozenset()))
    m_gerund = _POST_ARG_GERUND_CLAUSE_RE.match(clause_low.strip())
    if m_gerund is not None:
        gerund_word = m_gerund.group(1).lower()
        return gerund_word in kind_gerunds

    # Negated relative clause (`, which/where/who ...`):
    # 1. Refuse when it negates being at the location or identity ("was/were/is not there/in/inside/at/...", "never reached"):
    if _NEG_BE_RE.search(clause_low) or _NEVER_REACHED_RE.search(clause_low):
        return True

    # 2. Allow passive or other-agent clauses ("had not been moved/removed/touched/disturbed", "nobody/no one had ..."):
    if _HAD_NOT_BEEN_RE.search(clause_low) or _NOBODY_RE.search(clause_low):
        return False

    # 3. Refuse when the actor is negated from doing the event:
    for g_word in kind_gerunds:
        if _word_boundary_re(g_word).search(clause_low):
            return True
    kind_verbs = set(_ACTION_VERBS_BY_KIND.get(ev.kind, ())) | set(_BASE_VERBS_BY_KIND.get(ev.kind, frozenset()))
    if is_station_move:
        kind_verbs |= (
            set(_ACTION_VERBS_BY_KIND.get(STATION_CHANGE_EVENT_KIND, ()))
            | set(_BASE_VERBS_BY_KIND.get(STATION_CHANGE_EVENT_KIND, frozenset()))
        )
    if ev.kind in ("enter", "leave"):
        kind_verbs |= (
            set(_ACTION_VERBS_BY_KIND["enter"])
            | set(_ACTION_VERBS_BY_KIND["leave"])
            | set(_BASE_VERBS_BY_KIND["enter"])
            | set(_BASE_VERBS_BY_KIND["leave"])
        )
    for v_word in kind_verbs:
        if v_word in ("moved", "move") and _HAD_NOT_MOVED_RE.search(clause_low):
            continue
        if _word_boundary_re(v_word).search(clause_low):
            return True

    return False


def _strip_benign_post_arg_adjuncts(tail_low: str, ev: Event) -> str:
    """Strip post-argument `without <gerund>` and relative clauses from `tail_low` only when they do not negate `ev`'s verb, object, or location."""
    cleaned = _POST_ARG_BENIGN_NEG_RE.sub("", tail_low)

    def _replace_gerund(m: re.Match[str]) -> str:
        clause = m.group(0)
        if _adjunct_negates_event_verb_object_or_location(clause, ev):
            return clause
        return ""

    def _replace_rel(m: re.Match[str]) -> str:
        clause = m.group(0)
        if _NEGATION_PATTERN.search(clause) is not None and _adjunct_negates_event_verb_object_or_location(clause, ev):
            return clause
        return ""

    cleaned = _POST_ARG_GERUND_CLAUSE_RE.sub(_replace_gerund, cleaned)
    cleaned = _POST_ARG_REL_CLAUSE_RE.sub(_replace_rel, cleaned)
    return cleaned


def _verb_is_scoped_by_negation(
    frame_low: str,
    actor_start: int,
    verb_start: int,
    verb_end: int,
    ev: Event,
) -> bool:
    """Return True if the event verb at `[verb_start, verb_end)` is scoped by a negation from `NEGATION_PHRASES`."""
    # 1. Before the actor: refuse sentence-level negation unless the fronted part is a plain time or place phrase.
    before_actor = frame_low[:actor_start]
    cleaned_before = _ADJACENT_ROOMS_COULD_NOT_HEAR_RE.sub("", before_actor)
    cleaned_before = _FRONTED_TIME_PLACE_NEG_RE.sub("", cleaned_before)
    if _NEGATION_PATTERN.search(cleaned_before) is not None:
        return True

    # 2. From the actor through the event verb `[actor_start, verb_end)`: any negation directly scopes the verb
    # (except "could not see" on an occluded see).
    actor_to_verb = frame_low[actor_start:verb_start] + frame_low[verb_start:verb_end]
    cleaned_actor_to_verb = _ADJACENT_ROOMS_COULD_NOT_HEAR_RE.sub("", actor_to_verb)
    if ev.kind == "see" and ev.occluded and ev.occluder:
        cleaned_actor_to_verb = _COULD_NOT_SEE_RE.sub("", cleaned_actor_to_verb)
    if _NEGATION_PATTERN.search(cleaned_actor_to_verb) is not None:
        return True

    # 3. After `verb_end`: negation before the event's object and location (`[verb_end, core_end)`) scopes the VP
    # and is refused; after `core_end`, non-scoping clauses/adjuncts are allowed unless they negate the event's verb, object, or location.
    core_end = _post_verb_core_args_end(frame_low, verb_end, ev)
    core_span = frame_low[verb_end:core_end]
    cleaned_core = _ADJACENT_ROOMS_COULD_NOT_HEAR_RE.sub("", core_span)
    if ev.kind == "see" and ev.occluded and ev.occluder:
        cleaned_core = _COULD_NOT_SEE_RE.sub("", cleaned_core)
    if _NEGATION_PATTERN.search(cleaned_core) is not None:
        return True

    post_arg_tail = frame_low[core_end:]
    cleaned_tail = _ADJACENT_ROOMS_COULD_NOT_HEAR_RE.sub("", post_arg_tail)
    if ev.kind == "see" and ev.occluded and ev.occluder:
        cleaned_tail = _COULD_NOT_SEE_RE.sub("", cleaned_tail)
    cleaned_tail = _strip_benign_post_arg_adjuncts(cleaned_tail, ev)
    if _NEGATION_PATTERN.search(cleaned_tail) is not None:
        return True
    return False


def _ordered_from_to_positions(
    s_low: str,
    from_loc: str,
    to_loc: str,
    *,
    require_from_prep: bool = True,
    allow_dest_before_source: bool = False,
) -> bool:
    """Return True if `from_loc` appears in the source phrase strictly before `to_loc` in the destination phrase (or destination before explicit source on movement)."""
    from_low = from_loc.lower()
    to_low = to_loc.lower()
    if require_from_prep:
        from_matches = list(_from_loc_prep_re(from_low).finditer(s_low))
    else:
        from_matches = list(_word_boundary_re(from_low).finditer(s_low))
    if not from_matches:
        return False

    to_matches = list(_to_loc_prep_re(to_low).finditer(s_low))
    if not to_matches:
        return False

    if allow_dest_before_source and _dest_before_src_re(from_low, to_low).search(s_low):
        return True

    for fm in from_matches:
        for tm in to_matches:
            if fm.end() <= tm.start():
                return True
    return False


def _has_forbidden_event_negation(
    frame_low: str,
    ev: Event,
    all_parties: Sequence[str] = (),
    *,
    world: World | None = None,
    action_verbs: Sequence[str] | None = None,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> bool:
    """Return True if the event's verb in `frame_low` is scoped by any negation from `NEGATION_PHRASES` outside the allowed occluded-see blocking clause."""
    parties = all_parties if all_parties else (ev.actor, *([ev.recipient] if ev.recipient else []))
    verbs = action_verbs if action_verbs is not None else _ACTION_VERBS_BY_KIND.get(ev.kind, ())
    if not _actor_precedes_verb_as_subject(
        frame_low,
        ev.actor,
        verbs,
        parties,
        ev=ev,
        world=world,
        check_negation=False,
        checker_profile=checker_profile,
    ):
        cleaned = _ADJACENT_ROOMS_COULD_NOT_HEAR_RE.sub("", frame_low)
        if ev.kind == "see" and ev.occluded and ev.occluder:
            cleaned = _COULD_NOT_SEE_RE.sub("", cleaned)
        return _NEGATION_PATTERN.search(cleaned) is not None
    return not _actor_precedes_verb_as_subject(
        frame_low,
        ev.actor,
        verbs,
        parties,
        ev=ev,
        world=world,
        check_negation=True,
        checker_profile=checker_profile,
    )


def _sentence_has_folded_from_and_arrival(
    s_low: str,
    from_loc: str,
    to_loc: str,
) -> bool:
    """Return True if `s_low` explicitly names both source (`from/out of/exited/left/departed <from_loc>`) and arrival at `<to_loc>` (`to/into/onto/in/at/entered/arrived in <to_loc>`, excluding `toward(s)`, `heading`, or `<to_loc> doorway/threshold`)."""
    from_low = from_loc.lower()
    to_low = to_loc.lower()
    if not _from_loc_prep_re(from_low).search(s_low):
        return False
    if _folded_heading_re(to_low).search(s_low):
        return False
    if not _folded_arrival_re(to_low).search(s_low):
        return False
    return _ordered_from_to_positions(
        s_low,
        from_loc,
        to_loc,
        require_from_prep=True,
        allow_dest_before_source=True,
    )


def _sentence_is_arrival_half_of_leave_enter(
    s_low: str,
    ev: Event,
    all_parties: Sequence[str],
    prev_sentence: str | None = None,
) -> bool:
    """Return True if `s_low` is the arrival half (`enter`-only verb such as `entered` / `arrived in`) following a departure sentence, rather than a duplicate full trip."""
    if not (
        _actor_precedes_verb_as_subject(
            s_low,
            ev.actor,
            _PURE_ENTER_VERBS,
            all_parties,
            ev=ev,
        )
        and not _actor_precedes_verb_as_subject(
            s_low,
            ev.actor,
            _ACTION_VERBS_BY_KIND["leave"],
            all_parties,
            ev=ev,
        )
    ):
        return False
    if prev_sentence is not None:
        prev_low = prev_sentence.lower()
        if _PREV_ENTERED_RE.search(prev_low):
            return False
    return True


def _sentence_states_non_arrival_action(
    s_low: str,
    world: World | None,
    all_parties: Sequence[str],
) -> bool:
    """Return True if `s_low` states an action other than arriving or entering, by any party: a sighting, a
    spoken line (`say` verb or a `<n> dB` level), a message, or a `move` verb applied to a named thing
    (object, container, occluder, fixture, note item, side mechanism, or station). "Applied to" means the
    thing is the verb's object (`moved the <thing>`) or its source (`stepped from the <station>`); a thing
    named elsewhere in an arrival sentence (`stepped into <room> past the <occluder>`) does not count.
    Such a sentence is never an `enter` sentence, whoever its subject is, so an `enter` event can never
    consume it."""
    if _DB_LEVEL_RE.search(s_low):
        return True
    if _say_quote_re(tuple(_ACTION_VERBS_BY_KIND["say"])).search(s_low):
        return True
    named_things: set[str] = {CONTAINER_BAY_STATION.lower(), FAR_SIDE_ALCOVE_STATION.lower()}
    if world is not None:
        named_things.update(o.lower() for o in world.objects)
        named_things.update(c.lower() for pair in world.containers_by_room.values() for c in pair)
        named_things.update(o.lower() for o in world.occluders_by_room.values())
        named_things.update(f.lower() for f in world.fixtures_by_room.values())
        dom = next((d for d in DOMAINS if d.name == world.domain_name), None)
        if dom is not None:
            named_things.update(x.lower() for x in (dom.note_item, dom.side_mechanism))
    sorted_things = tuple(sorted(named_things, key=len, reverse=True))
    # Card ue (C): an optional `-ly` adverb may sit between the move verb and its object (`moved quickly the <thing>`).
    move_verb_applied_to_thing = bool(
        _move_verb_thing_re(tuple(_ACTION_VERBS_BY_KIND["move"]), sorted_things).search(s_low)
    )
    # Card ue: the station-change form (`stepped behind/around the <occluder> to the <station>`) is a move, not an arrival.
    if world is not None and not move_verb_applied_to_thing:
        occluders = tuple(o.lower() for o in world.occluders_by_room.values())
        if occluders and _occluder_station_re(occluders).search(s_low):
            move_verb_applied_to_thing = True
    move_and_station_verbs = tuple(
        dict.fromkeys(_ACTION_VERBS_BY_KIND["move"] + STATION_CHANGE_PERSON_VERBS)
    )
    for party in all_parties:
        if _actor_precedes_verb_as_subject(s_low, party, SIGHTING_VERBS, all_parties):
            return True
        if _actor_precedes_verb_as_subject(s_low, party, _ACTION_VERBS_BY_KIND["say"], all_parties):
            return True
        if _actor_precedes_verb_as_subject(s_low, party, _ACTION_VERBS_BY_KIND["message"], all_parties):
            return True
        if move_verb_applied_to_thing and _actor_precedes_verb_as_subject(
            s_low, party, move_and_station_verbs, all_parties
        ):
            return True
    return False


def _occluder_is_direct_object_of_move_verb(s_low: str, occluder: str) -> bool:
    """Card ue + station-projection: True if `s_low` applies any manipulation verb in
    `OCCLUDER_MANIPULATION_VERBS` to the occluder itself (`moved/pushed/rolled/... [quickly] the <occluder>`),
    even if the sentence also names the right stations."""
    occ_low = occluder.lower()
    if _occluder_direct_re(occ_low).search(s_low) is not None:
        return True
    if _occluder_passive_re(occ_low).search(s_low) is not None:
        return True
    return False


_BUNDLED_OR_TRAILING_ACTION_VERBS: tuple[str, ...] = (
    "moved",
    "placed",
    "put",
    "shifted",
    "transferred",
    "adjusted",
    "pulled",
    "set",
    "relocated",
    "carried",
    "took",
    "hid",
    "stepped",
    "walked",
    "entered",
    "left",
    "exited",
    "departed",
    "saw",
    "observed",
    "spotted",
    "noticed",
    "inspected",
    "checked",
    "examined",
    "said",
    "stated",
    "spoke",
    "announced",
    "uttered",
    "claimed",
    "reported",
    "told",
    "sent",
    "messaged",
    "texted",
    "transmitted",
    "notified",
    "wrote",
)
_BUNDLED_VERB_ALT: str = "|".join(re.escape(v) for v in _BUNDLED_OR_TRAILING_ACTION_VERBS)
_TRAILING_OR_BUNDLED_EVENT_RE = re.compile(
    rf"(?:,\s*(?:which|where|who)\s+(?!had\s+not\b|was\s+not\b|were\s+not\b|is\s+not\b|are\s+not\b|did\s+not\b|nobody\b|no\s+one\b|never\b)(?:(?:he|she|they|[a-z]+)\s+)+(?:then\s+)?(?:{_BUNDLED_VERB_ALT})\b"
    rf"|(?:,\s*)?\b(?:and|so)\s+(?:(?:he|she|they|[a-z]+)\s+)?(?:then\s+)?(?:{_BUNDLED_VERB_ALT})\b"
    rf"|\band\s+then\b"
    rf"|,\s*and\s+(?:the|a|an)\s+[a-z0-9_ -]+?[.!?]?\s*$"
    rf"|\bafter\s+(?:(?:the|a|an)\s+)?(?:he|she|they|[a-z]+)\s+(?:then\s+)?(?:{_BUNDLED_VERB_ALT})\b"
    rf"|;\s*[^.;]*?\b(?:{_BUNDLED_VERB_ALT})\b)",
    re.IGNORECASE,
)


def _has_bundled_or_reordered_clause(frame_low: str, actor: str) -> bool:
    """Return True if `frame_low` bundles a second event clause or places `actor` inside a `before` clause."""
    actor_esc = re.escape(actor.lower())
    if re.search(rf"\bbefore\s+(?:{_ARTICLE_OPT_RE}[a-z0-9_ -]+?\s+blocked\s+)?{actor_esc}\b", frame_low):
        return True
    if _TRAILING_OR_BUNDLED_EVENT_RE.search(frame_low) is not None:
        return True
    return False


def _occluder_governs_blocked(frame_low: str, occluder: str) -> bool:
    """Return True if `occluder` is governed by `blocked` or `blocking sight` in `frame_low`."""
    occ_esc = re.escape(occluder.lower())
    if re.search(
        rf"\b{occ_esc}\b(?:\s*,\s*(?:(?:which|that)\s+)?|\s+)(?:blocked|blocking\s+sight)\b",
        frame_low,
    ):
        return True
    if re.search(
        rf"\b(?:blocked|blocking\s+sight)\s+by\s+{_ARTICLE_OPT_RE}{occ_esc}\b",
        frame_low,
    ):
        return True
    return False


def _sentence_matches_station_move(
    s_low: str,
    ev: Event,
    all_parties: Sequence[str] = (),
    *,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> bool:
    """Card ue: True if `s_low` states the station change `ev` as the actor stepping `behind`/`around` the occluder
    to the destination station (the actor-as-subject gate on a move verb has already passed). The occluder as the
    direct object of a move verb is refused; the direction word must precede the occluder; the destination station
    must follow a destination preposition; the source station, if given with `from`/`out of`, precedes it; the
    source station is never the destination."""
    if not (ev.target_object and ev.from_location and ev.to_location):
        return False
    frame_low = _strip_quoted_spans(s_low)
    if _has_bundled_or_reordered_clause(frame_low, ev.actor):
        return False
    if _occluder_is_direct_object_of_move_verb(frame_low, ev.target_object):
        return False
    occ_esc = re.escape(ev.target_object.lower())
    direction_alt = "|".join(STATION_MOVE_DIRECTION_WORDS)
    to_esc = re.escape(ev.to_location.lower())
    from_esc = re.escape(ev.from_location.lower())
    parties = all_parties if all_parties else (ev.actor,)
    subj_matches = _find_actor_subject_verb_matches(
        frame_low,
        ev.actor,
        STATION_CHANGE_PERSON_VERBS,
        parties,
        ev=ev,
        checker_profile=checker_profile,
    )
    if not subj_matches:
        return False
    for m_act, m_verb in subj_matches:
        after_verb = frame_low[m_act.end() + m_verb.end() :]
        clause_after_verb = re.split(r"[;:]", after_verb, maxsplit=1)[0]
        if re.search(rf"\b(?:{direction_alt})\s+{_ARTICLE_OPT_RE}{occ_esc}\b", clause_after_verb) is None:
            continue
        m_to = re.search(
            rf"\b(?:to|into|toward|towards|onto|at|in)\s+{_ARTICLE_OPT_RE}{to_esc}\b",
            clause_after_verb,
        )
        if m_to is None:
            continue
        if (
            re.search(
                rf"\b(?:to|into|toward|towards|onto)\s+{_ARTICLE_OPT_RE}{from_esc}\b",
                clause_after_verb,
            )
            is not None
        ):
            continue
        # Reject if `from <from_location>` appears before the actor's clause (e.g. before `;`) rather than in the verb phrase
        if re.search(rf"\b(?:from|out of)\s+{_ARTICLE_OPT_RE}{from_esc}\b", frame_low[: m_act.start()]):
            continue
        m_from = re.search(rf"\b(?:from|out of)\s+{_ARTICLE_OPT_RE}{from_esc}\b", clause_after_verb)
        if m_from is not None and m_from.end() > m_to.start():
            continue
        return True
    return False


def _sentence_states_occluder_blocked_actor_sight(
    s_low: str,
    ev: Event,
    all_parties: Sequence[str] = (),
    all_containers: set[str] | None = None,
) -> bool:
    """Card ue: True if `s_low` states the occluded see `ev` in the possessive form, `the <occluder> blocked
    <actor>'s sight|view|line of sight of the <container> from the far-side alcove`. The agentless form (`blocked
    sight of ...` with no actor) is not accepted: perceptual records are per actor."""
    if not (ev.kind == "see" and ev.occluded and ev.occluder and ev.target_object):
        return False
    frame_low = _strip_quoted_spans(s_low)
    if _has_bundled_or_reordered_clause(frame_low, ev.actor):
        return False
    occ_esc = re.escape(ev.occluder.lower())
    actor_esc = re.escape(ev.actor.lower())
    tgt_esc = re.escape(ev.target_object.lower())
    noun_alt = "|".join(re.escape(n) for n in OCCLUDED_SEE_SIGHT_NOUNS)
    block_alt = "|".join(sorted({re.escape(p.split()[0]) for p in OCCLUDED_SEE_BLOCKED_PHRASES}))
    if FAR_SIDE_ALCOVE_STATION.lower() not in frame_low:
        return False
    m = re.search(
        rf"\b{occ_esc}\s+(?:{block_alt})\s+{actor_esc}(?:'s|’s)\s+(?:{noun_alt})\s+of\s+{_ARTICLE_OPT_RE}{tgt_esc}\b",
        frame_low,
    )
    if m is None:
        return False
    prefix = frame_low[: m.start()]
    parties = all_parties if all_parties else (ev.actor,)
    if _has_fronted_bystander_in_prefix(prefix, ev.actor, parties):
        return False
    if all_containers is not None and any(
        re.search(rf"\b{re.escape(c)}\b", prefix) is not None for c in all_containers
    ):
        return False
    # Allow `noticed that the <occluder> blocked ...` (handled here or via `noticed`), but refuse hedges/non-factives
    if re.search(
        r"\b(?:thought|believed|imagined|supposed|claimed|pretended|almost|nearly|barely|hardly|had)\b",
        prefix,
    ):
        return False
    return True


_PASSIVE_MOVE_VERBS: tuple[str, ...] = (
    "moved",
    "placed",
    "put",
    "shifted",
    "transferred",
    "adjusted",
    "turned",
    "pulled",
    "set",
    "relocated",
    "carried",
    "taken",
)


def _matches_m2_fronted_path(
    before_actor: str,
    clause_after_obj: str,
    ev: Event,
) -> bool:
    """Widening M2 (Profile D): return True if `before_actor` states a fronted `from <from_location> to <to_location>` path for `ev`."""
    if not (ev.from_location and ev.to_location and ev.room):
        return False
    if ";" in before_actor or ":" in before_actor:
        return False
    from_esc = re.escape(ev.from_location.lower())
    to_esc = re.escape(ev.to_location.lower())
    room_esc = re.escape(ev.room.lower())
    actor_esc = re.escape(ev.actor.lower())
    lead_opt = rf"(?:(?:from\s+{actor_esc}(?:'s|’s)\s+station|next)\s*,\s*)?"
    room_re = rf"(?:in|inside|at)\s+{_ARTICLE_OPT_RE}{room_esc}"
    path_re = rf"from\s+{_ARTICLE_OPT_RE}{from_esc}\s+(?:to|into|onto)\s+{_ARTICLE_OPT_RE}{to_esc}"
    m_front = re.match(
        rf"^\s*{lead_opt}(?:(?:{room_re}\s*,\s*)?{path_re}(?:\s+{room_re})?)\s*,\s*$",
        before_actor,
        re.IGNORECASE,
    )
    if m_front is None:
        return False
    # After the object, no conflicting container/location phrase may appear
    cleaned_after = _strip_benign_post_arg_adjuncts(clause_after_obj, ev)
    if ev.occluded and ev.occluder:
        return ev.occluder.lower() in clause_after_obj and _occluder_governs_blocked(
            clause_after_obj, ev.occluder
        )
    return (
        re.match(
            rf"^\s*(?:{room_re}\s*)?(?:in\s+open\s+view(?:\s+at\s+{_ARTICLE_OPT_RE}{re.escape(CONTAINER_BAY_STATION.lower())})?\s*)?[.!?]?\s*$",
            cleaned_after,
            re.IGNORECASE,
        )
        is not None
    )


def _sentence_matches_passive_move_by_agent(
    frame_low: str,
    ev: Event,
    all_parties: Sequence[str],
    world: World | None,
) -> bool:
    """Widening M3 (Profile D): return True if `frame_low` states a normal `move` as `<target_object> was <verb> from <from> to <to> by <actor>`."""
    if not (ev.kind == "move" and ev.target_object and ev.from_location and ev.to_location):
        return False
    if is_station_transition_event(ev, world):
        return False
    if _has_bundled_or_reordered_clause(frame_low, ev.actor):
        return False
    cleaned_neg = _ADJACENT_ROOMS_COULD_NOT_HEAR_RE.sub("", frame_low)
    cleaned_neg = _FRONTED_TIME_PLACE_NEG_RE.sub("", cleaned_neg)
    if _NEGATION_PATTERN.search(cleaned_neg) is not None:
        return False
    if any(w in _NON_FACTIVE_OR_HEDGE_WORDS for w in re.findall(r"[a-z]+", frame_low)):
        return False
    all_containers = _all_containers_set(world)
    allowed_move_containers = {ev.from_location.lower(), ev.to_location.lower()}
    for other_c in all_containers:
        if other_c not in allowed_move_containers and other_c in frame_low:
            return False
    target_esc = re.escape(ev.target_object.lower())
    pverb_alt = "|".join(re.escape(v) for v in _PASSIVE_MOVE_VERBS)
    actor_esc = re.escape(ev.actor.lower())
    from_esc = re.escape(ev.from_location.lower())
    for m_pass in re.finditer(
        rf"\b(?P<tgt>{target_esc})\s+was\s+(?:[a-z]+ly\s+)?(?P<verb>{pverb_alt})\b",
        frame_low,
    ):
        before_tgt = frame_low[: m_pass.start("tgt")]
        if _PRE_ACTOR_NON_SUBJECT_PREP_RE.search(before_tgt) is not None:
            continue
        if _PRE_ACTOR_INVERSION_OR_SUBORD_RE.search(before_tgt) is not None:
            continue
        if _has_fronted_bystander_in_prefix(before_tgt, ev.actor, all_parties):
            continue
        if re.search(rf"\b(?:from|out of)\s+{_ARTICLE_OPT_RE}{from_esc}\b", before_tgt) is not None:
            continue
        after_verb = frame_low[m_pass.end() :]
        if re.search(r"\b(?:while|whereas|although|though)\b", after_verb) is not None:
            continue
        clause_after = re.split(
            r"[;:]|,\s*(?:and|but|yet|so|while|whereas|although|though)\b",
            after_verb,
            maxsplit=1,
        )[0]
        if not _ordered_from_to_positions(
            clause_after,
            ev.from_location,
            ev.to_location,
            require_from_prep=True,
        ):
            continue
        if re.search(rf"\bby\s+{actor_esc}\b", clause_after) is None:
            continue
        if any(
            p.lower() != ev.actor.lower()
            and re.search(rf"\b{re.escape(p.lower())}\b", clause_after) is not None
            for p in all_parties
        ):
            continue
        if ev.occluded and ev.occluder:
            if ev.occluder.lower() not in clause_after or not _occluder_governs_blocked(
                clause_after, ev.occluder
            ):
                continue
        else:
            if any(bp in frame_low for bp in BLOCKING_PHRASES):
                return False
        return True
    return False


def _sentence_matches_v2_occluded_see_hid(
    frame_low: str,
    ev: Event,
    all_parties: Sequence[str],
    world: World | None,
) -> bool:
    """Widening V2 (Profile D): return True if `frame_low` states an occluded `see` as `the <occluder> hid the <target_object> from <actor>`."""
    if not (ev.kind == "see" and ev.occluded and ev.occluder and ev.target_object):
        return False
    if _has_bundled_or_reordered_clause(frame_low, ev.actor):
        return False
    cleaned_neg = _ADJACENT_ROOMS_COULD_NOT_HEAR_RE.sub("", frame_low)
    cleaned_neg = _FRONTED_TIME_PLACE_NEG_RE.sub("", cleaned_neg)
    if _NEGATION_PATTERN.search(cleaned_neg) is not None:
        return False
    if any(w in _NON_FACTIVE_OR_HEDGE_WORDS for w in re.findall(r"[a-z]+", frame_low)):
        return False
    if _sentence_asserts_sighting_of_target(frame_low, ev, all_parties):
        return False
    if FAR_SIDE_ALCOVE_STATION.lower() not in frame_low:
        return False
    all_containers = _all_containers_set(world)
    allowed_occ_containers = {
        c.lower()
        for c in (ev.target_object, ev.from_location, ev.to_location)
        if c
    }
    for other_c in all_containers:
        if other_c not in allowed_occ_containers and other_c in frame_low:
            return False
    occ_esc = re.escape(ev.occluder.lower())
    tgt_esc = re.escape(ev.target_object.lower())
    actor_esc = re.escape(ev.actor.lower())
    for m_v2 in re.finditer(
        rf"\b(?P<occ>{occ_esc})\s+hid\s+{_ARTICLE_OPT_RE}(?P<tgt>{tgt_esc})\s+from\s+(?P<act>{actor_esc})\b",
        frame_low,
    ):
        before_occ = frame_low[: m_v2.start("occ")]
        if _PRE_ACTOR_NON_SUBJECT_PREP_RE.search(before_occ) is not None:
            continue
        if _PRE_ACTOR_INVERSION_OR_SUBORD_RE.search(before_occ) is not None:
            continue
        if _has_fronted_bystander_in_prefix(before_occ, ev.actor, all_parties):
            continue
        if any(re.search(rf"\b{re.escape(c)}\b", before_occ) is not None for c in all_containers):
            continue
        after_v2 = frame_low[m_v2.end() :]
        if re.search(r"\b(?:while|whereas|although|though)\b", after_v2) is not None:
            continue
        if (
            re.search(
                rf",\s*who\s+(?:then\s+)?(?:{'|'.join(re.escape(v) for v in OCCLUDED_SEE_REFUSED_SIGHTING_VERBS)})\b",
                after_v2,
            )
            is not None
        ):
            continue
        if any(
            p.lower() != ev.actor.lower()
            and re.search(rf"\b{re.escape(p.lower())}\b", after_v2) is not None
            for p in all_parties
        ):
            continue
        return True
    return False


def _sentence_asserts_sighting_of_target(frame_low: str, ev: Event, all_parties: Sequence[str]) -> bool:
    """Card ue: True if the actor is the subject of a verb that asserts a sighting (`saw`, `observed`, ...) whose
    object is the target (`saw [the|a|his|...] <target>`). On an occluded see this is a false perceptual claim and
    is refused. The target elsewhere after the verb does not count (fix round ui): `noticed that the <occluder>
    blocked <actor>'s sight of the <target>` and `saw nothing of the <target>` are not sightings of the target."""
    if not ev.target_object:
        return False
    tgt_esc = re.escape(ev.target_object.lower())
    for verb in OCCLUDED_SEE_REFUSED_SIGHTING_VERBS:
        if _actor_precedes_verb_as_subject(frame_low, ev.actor, (verb,), all_parties, ev=ev) and re.search(
            rf"\b{re.escape(verb)}\s+(?:(?:the|a|an|his|her|their|its)\s+)?{tgt_esc}\b", frame_low
        ):
            return True
    return False


def _preceding_sentence_is_matching_leave(
    prev_sentence: str | None,
    prev_event: Event | None,
    ev: Event,
    noise_threshold: int,
    world: World | None = None,
    *,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> bool:
    """Return True if `prev_event` and `prev_sentence` form the matching `leave` by the same actor naming `ev.from_location`."""
    if prev_sentence is None or prev_event is None:
        return False
    if (
        prev_event.kind != "leave"
        or prev_event.actor != ev.actor
        or not ev.from_location
        or not prev_event.from_location
        or prev_event.from_location.lower() != ev.from_location.lower()
        or prev_event.room.lower() != ev.from_location.lower()
        or not ev.to_location
        or not prev_event.to_location
        or prev_event.to_location.lower() != ev.to_location.lower()
    ):
        return False
    if not _sentence_matches_event(
        prev_sentence,
        prev_event,
        noise_threshold,
        world=world,
        checker_profile=checker_profile,
    ):
        return False
    return bool(re.search(rf"\b{re.escape(ev.from_location.lower())}\b", prev_sentence.lower()))


def _sentence_matches_folded_leave_enter(
    prev_sentence: str | None,
    prev_event: Event | None,
    ev: Event,
    noise_threshold: int,
    world: World | None = None,
    *,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> bool:
    """Return True if `prev_sentence` is a folded movement sentence satisfying both consecutive `prev_event` (leave) and `ev` (enter)."""
    if (
        prev_sentence is None
        or prev_event is None
        or ev.kind != "enter"
        or prev_event.kind != "leave"
        or prev_event.actor != ev.actor
        or not ev.from_location
        or not prev_event.from_location
        or prev_event.from_location.lower() != ev.from_location.lower()
        or prev_event.room.lower() != ev.from_location.lower()
        or not ev.to_location
        or not prev_event.to_location
        or prev_event.to_location.lower() != ev.to_location.lower()
    ):
        return False
    if not _sentence_matches_event(
        prev_sentence,
        prev_event,
        noise_threshold,
        world=world,
        checker_profile=checker_profile,
    ):
        return False
    if not _sentence_matches_event(
        prev_sentence,
        ev,
        noise_threshold,
        world=world,
        checker_profile=checker_profile,
    ):
        return False
    return _sentence_has_folded_from_and_arrival(
        prev_sentence.lower(),
        ev.from_location,
        ev.to_location,
    )


def _all_containers_set(world: World | None) -> set[str]:
    return (
        {c.lower() for pair in world.containers_by_room.values() for c in pair}
        if world is not None
        else {c.lower() for dom in DOMAINS for pair in dom.containers for c in pair}
    )


def matched_event_form_id(
    sentence: str,
    ev: Event,
    noise_threshold: int,
    world: World | None = None,
    *,
    prev_sentence: str | None = None,
    prev_event: Event | None = None,
    next_sentence: str | None = None,
    next_event: Event | None = None,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> str | None:
    """Return the accepted Stage 4 `form_id` matched by the checker's frame code paths, or `None` if refused."""
    if checker_profile not in VALID_CHECKER_PROFILES:
        raise ValueError(
            f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
        )
    if _has_tag_echo(sentence):
        return None
    s_low = sentence.lower()
    s_unquoted_low = _strip_quoted_spans(s_low)
    frame_low = s_unquoted_low
    all_parties: Sequence[str] = (
        tuple(world.agents) + tuple(world.absent_parties)
        if world is not None
        else (ev.actor, *([ev.recipient] if ev.recipient else []))
    )
    all_containers = _all_containers_set(world)
    is_folded_movement = (
        ev.kind in ("enter", "leave")
        and bool(ev.from_location and ev.to_location)
        and _sentence_has_folded_from_and_arrival(
            frame_low,
            ev.from_location or "",
            ev.to_location or "",
        )
    )
    if (
        is_folded_movement
        and ev.kind == "leave"
        and next_sentence is not None
        and next_event is not None
        and next_event.kind == "enter"
        and next_event.actor == ev.actor
        and next_event.from_location
        and next_event.to_location
        and _actor_precedes_verb_as_subject(
            _strip_quoted_spans(next_sentence.lower()),
            next_event.actor,
            _FOLDED_LEAVE_ENTER_VERBS,
            all_parties,
            ev=next_event,
            checker_profile=checker_profile,
        )
        and _sentence_has_folded_from_and_arrival(
            _strip_quoted_spans(next_sentence.lower()),
            next_event.from_location,
            next_event.to_location,
        )
        and not _sentence_is_arrival_half_of_leave_enter(
            _strip_quoted_spans(next_sentence.lower()),
            next_event,
            all_parties,
            prev_sentence=sentence,
        )
        and _actor_precedes_verb_as_subject(
            frame_low,
            ev.actor,
            _ACTION_VERBS_BY_KIND["leave"],
            all_parties,
            ev=ev,
            checker_profile=checker_profile,
        )
    ):
        is_folded_movement = False
    is_station_move = is_station_transition_event(ev, world)
    action_verbs: Sequence[str] = (
        _FOLDED_LEAVE_ENTER_VERBS
        if is_folded_movement
        else STATION_CHANGE_PERSON_VERBS
        if is_station_move
        else _ACTION_VERBS_BY_KIND.get(ev.kind, ())
    )
    if _has_forbidden_event_negation(
        frame_low,
        ev,
        all_parties,
        world=world,
        action_verbs=action_verbs,
        checker_profile=checker_profile,
    ):
        return None
    # Card ue: the possessive occluded-see form has the actor in possessive position, not as the subject of a
    # sighting verb (`the <occluder> blocked <actor>'s sight of the <container> from the far-side alcove`).
    possessive_occluded_see = _sentence_states_occluder_blocked_actor_sight(
        s_low,
        ev,
        all_parties=all_parties,
        all_containers=all_containers,
    )
    passive_move_by_agent = (
        checker_profile == "d"
        and ev.kind == "move"
        and not is_station_move
        and _sentence_matches_passive_move_by_agent(frame_low, ev, all_parties, world)
    )
    v2_occluded_see_hid = (
        checker_profile == "d"
        and ev.kind == "see"
        and bool(ev.occluded and ev.occluder)
        and _sentence_matches_v2_occluded_see_hid(frame_low, ev, all_parties, world)
    )
    if (
        not possessive_occluded_see
        and not passive_move_by_agent
        and not v2_occluded_see_hid
        and not _actor_precedes_verb_as_subject(
            frame_low,
            ev.actor,
            action_verbs,
            all_parties,
            ev=ev,
            world=world,
            checker_profile=checker_profile,
        )
    ):
        return None

    if ev.target_object:
        target_esc = re.escape(ev.target_object.lower())
        if re.search(rf"\bno\s+(?:[a-z]+\s+of\s+)?{_ARTICLE_OPT_RE}{target_esc}\b", frame_low):
            return None

    for loc_piece in (ev.from_location, ev.to_location):
        if loc_piece:
            loc_esc = re.escape(loc_piece.lower())
            if re.search(rf"\bno\s+(?:[a-z]+\s+of\s+)?{_ARTICLE_OPT_RE}{loc_esc}\b", frame_low):
                return None

    if ev.room.lower() not in frame_low:
        if ev.kind != "message":
            return None
    else:
        # Reject if another room from world.rooms is asserted as the room of an intra-room action
        if world is not None and ev.kind not in ("enter", "leave"):
            other_rooms = [r for r in world.rooms if r.lower() != ev.room.lower()]
            for o_room in other_rooms:
                if o_room.lower() in frame_low:
                    return None
            room_esc = re.escape(ev.room.lower())
            # Strip any "not far from [the] <room>" before checking that the event's room is stated as the location
            frame_for_room = re.sub(
                rf"\bnot\s+far\s+from\s+{_ARTICLE_OPT_RE}{room_esc}(?:\s+(?:doorway|threshold))?\b",
                "",
                frame_low,
            )
            if not re.search(
                rf"\b(?:in|from|inside|at|of)\s+{_ARTICLE_OPT_RE}{room_esc}(?!\s+(?:doorway|threshold)\b)\b",
                frame_for_room,
            ):
                return None

    if ev.kind == "message" and ev.room.lower() not in frame_low and world is not None:
        other_rooms = [r for r in world.rooms if r.lower() != ev.room.lower()]
        for o_room in other_rooms:
            if o_room.lower() in frame_low:
                return None

    if ev.kind == "enter":
        if not (ev.from_location and ev.to_location):
            return None
        # An enter sentence states an arrival. A sentence whose action is a move, a see, a say or a
        # message (by this actor or another) is some other event's sentence, even when its verb
        # ("moved", "stepped", ...) is also a movement verb and it names the arrival room.
        if _sentence_states_non_arrival_action(frame_low, world, all_parties):
            return None
        if world is not None:
            allowed_rooms = {ev.room.lower(), ev.from_location.lower(), ev.to_location.lower()}
            for o_room in world.rooms:
                if o_room.lower() not in allowed_rooms and o_room.lower() in frame_low:
                    return None
        if _ordered_from_to_positions(
            frame_low,
            ev.from_location,
            ev.to_location,
            require_from_prep=True,
            allow_dest_before_source=True,
        ):
            # Prevent two consecutive folded movement sentences from covering one logged leave+enter pair,
            # while allowing the arrival half (enter-only verb naming from_location, as the prompt requires):
            if (
                prev_sentence is not None
                and prev_event is not None
                and _sentence_matches_folded_leave_enter(
                    prev_sentence,
                    prev_event,
                    ev,
                    noise_threshold,
                    world=world,
                    checker_profile=checker_profile,
                )
            ):
                return (
                    "ENTER_0"
                    if _sentence_is_arrival_half_of_leave_enter(
                        frame_low,
                        ev,
                        all_parties,
                        prev_sentence=prev_sentence,
                    )
                    else None
                )
            return "ENTER_0"
        to_esc = re.escape(ev.to_location.lower())
        has_to_dest = bool(
            re.search(
                rf"\b(?:to|into|toward|towards|for|onto|in|at|entered|arrived\s+in)\s+{_ARTICLE_OPT_RE}{to_esc}(?!\s+(?:doorway|threshold)\b)\b",
                frame_low,
            )
        )
        if (
            has_to_dest
            and not _sentence_has_folded_from_and_arrival(
                frame_low,
                ev.from_location,
                ev.to_location,
            )
            and _preceding_sentence_is_matching_leave(
                prev_sentence,
                prev_event,
                ev,
                noise_threshold,
                world=world,
                checker_profile=checker_profile,
            )
        ):
            return "ENTER_0"
        return None

    if ev.kind == "leave":
        if not (ev.from_location and ev.to_location):
            return None
        if world is not None:
            allowed_rooms = {ev.room.lower(), ev.from_location.lower(), ev.to_location.lower()}
            for o_room in world.rooms:
                if o_room.lower() not in allowed_rooms and o_room.lower() in frame_low:
                    return None
        return (
            "LEAVE_0"
            if _ordered_from_to_positions(
                frame_low,
                ev.from_location,
                ev.to_location,
                require_from_prep=False,
                allow_dest_before_source=is_folded_movement,
            )
            else None
        )

    if ev.kind == "move":
        if is_station_move:
            # Card ue: the actor stepped behind/around the occluder to the other station; the occluder did not move.
            return (
                "MOVE_0"
                if _sentence_matches_station_move(
                    s_low,
                    ev,
                    all_parties,
                    checker_profile=checker_profile,
                )
                else None
            )
        if not (ev.target_object and ev.from_location and ev.to_location):
            return None
        if _has_bundled_or_reordered_clause(frame_low, ev.actor):
            return None
        allowed_move_containers = {ev.from_location.lower(), ev.to_location.lower()}
        for other_c in all_containers:
            if other_c not in allowed_move_containers and other_c in frame_low:
                return None
        if passive_move_by_agent:
            return "MOVE_3"
        target_esc = re.escape(ev.target_object.lower())
        subj_matches = _find_actor_subject_verb_matches(
            frame_low,
            ev.actor,
            action_verbs,
            all_parties,
            ev=ev,
            world=world,
            checker_profile=checker_profile,
        )
        for m_act, m_verb in subj_matches:
            after_verb = frame_low[m_act.end() + m_verb.end() :]
            m_obj = re.match(
                rf"^\s+(?:[a-z]+ly\s+)?(?:(?:the|a|an|his|her|their|its)\s+)?{target_esc}\b",
                after_verb,
            )
            if m_obj is None:
                continue
            after_obj = after_verb[m_obj.end() :]
            clause_after_obj = re.split(
                r"[;:]|,\s*(?:and|but|yet|so|while|whereas|although|though)\b",
                after_obj,
                maxsplit=1,
            )[0]
            before_actor = frame_low[: m_act.start()]
            post_path_ok = _ordered_from_to_positions(
                clause_after_obj,
                ev.from_location,
                ev.to_location,
                require_from_prep=True,
            ) and not re.search(
                rf"\b(?:from|out of)\s+{_ARTICLE_OPT_RE}{re.escape(ev.from_location.lower())}\b",
                before_actor,
            )
            m2_path_ok = checker_profile == "d" and _matches_m2_fronted_path(
                before_actor,
                clause_after_obj,
                ev,
            )
            if not post_path_ok and not m2_path_ok:
                continue
            if ev.occluded and ev.occluder:
                if ev.occluder.lower() not in after_obj or not _occluder_governs_blocked(
                    after_obj, ev.occluder
                ):
                    continue
            else:
                if any(bp in frame_low for bp in BLOCKING_PHRASES):
                    return None
            between_actor_verb = frame_low[m_act.end() : m_act.end() + m_verb.start()]
            used_p1 = _ACTOR_TO_VERB_ALLOWED_BETWEEN_RE.match(between_actor_verb) is None
            if m2_path_ok and not post_path_ok:
                return "MOVE_2"
            return "MOVE_4" if used_p1 else "MOVE_1"
        return None

    if ev.kind == "see":
        if not ev.target_object:
            return None
        if _has_bundled_or_reordered_clause(frame_low, ev.actor):
            return None
        if ev.occluded and ev.occluder and _sentence_asserts_sighting_of_target(frame_low, ev, all_parties):
            # Card ue: the actor looked and could NOT see the container; `saw`/`observed` it is a false sighting.
            return None
        target_esc = re.escape(ev.target_object.lower())
        if ev.occluded and ev.occluder:
            allowed_occ_containers = {
                c.lower()
                for c in (ev.target_object, ev.from_location, ev.to_location)
                if c
            }
            for other_c in all_containers:
                if other_c not in allowed_occ_containers and other_c in frame_low:
                    return None
            if FAR_SIDE_ALCOVE_STATION.lower() not in frame_low:
                return None
            if v2_occluded_see_hid:
                return "SEE_5"
            if not _occluder_governs_blocked(frame_low, ev.occluder):
                return None
            if possessive_occluded_see:
                return "SEE_3"
            subj_matches = _find_actor_subject_verb_matches(
                frame_low,
                ev.actor,
                SIGHTING_VERBS,
                all_parties,
                ev=ev,
                world=world,
                checker_profile=checker_profile,
            )
            for m_act, m_verb in subj_matches:
                before_actor = frame_low[: m_act.start()]
                if any(re.search(rf"\b{re.escape(c)}\b", before_actor) is not None for c in all_containers):
                    continue
                after_verb = frame_low[m_act.end() + m_verb.end() :]
                if re.search(rf"\b{target_esc}\b", after_verb) is None:
                    continue
                if m_verb.group(0).lower() == "noticed":
                    occ_esc = re.escape(ev.occluder.lower())
                    if (
                        re.search(
                            rf"^\s+that\s+{_ARTICLE_OPT_RE}{occ_esc}\s+blocked\b",
                            after_verb,
                        )
                        is None
                    ):
                        continue
                return "SEE_4"
            return None

        if any(bp in frame_low for bp in BLOCKING_PHRASES):
            return None
        if ev.to_location and ev.to_location.lower() in all_containers:
            if ev.to_location.lower() not in frame_low:
                return None
            for other_c in all_containers:
                if other_c != ev.to_location.lower() and other_c in frame_low:
                    return None
        else:
            for other_c in all_containers:
                if other_c != ev.target_object.lower() and other_c in frame_low:
                    return None
        subj_matches = _find_actor_subject_verb_matches(
            frame_low,
            ev.actor,
            SIGHTING_VERBS,
            all_parties,
            ev=ev,
            world=world,
            checker_profile=checker_profile,
        )
        for m_act, m_verb in subj_matches:
            before_actor = frame_low[: m_act.start()]
            if any(re.search(rf"\b{re.escape(c)}\b", before_actor) is not None for c in all_containers):
                continue
            after_verb = frame_low[m_act.end() + m_verb.end() :]
            if re.match(r"^\s+for\b", after_verb) is not None:
                continue
            m_obj = re.match(
                rf"^\s+(?:[a-z]+ly\s+)?(?:(?:at|toward|towards|on|upon|in|inside)\s+)?(?:(?:the|a|an|his|her|their|its)\s+)?{target_esc}\b",
                after_verb,
            )
            if m_obj is None:
                continue
            if ev.to_location and ev.to_location.lower() in all_containers:
                if re.search(rf"\b{re.escape(ev.to_location.lower())}\b", after_verb) is None:
                    continue
            between_actor_verb = frame_low[m_act.end() : m_act.end() + m_verb.start()]
            used_p1 = _ACTOR_TO_VERB_ALLOWED_BETWEEN_RE.match(between_actor_verb) is None
            return "SEE_2" if used_p1 else "SEE_1"
        return None

    if ev.kind == "say":
        if _has_bundled_or_reordered_clause(frame_low, ev.actor):
            return None
        frame_no_thresh = re.sub(r"\([^)]*threshold[^)]*\)", "", frame_low)
        db_str = f"{ev.noise_level} db"
        if db_str not in frame_no_thresh:
            return None
        for m_db in re.finditer(r"\b(\d+)\s*db\b", frame_no_thresh):
            if int(m_db.group(1)) != int(ev.noise_level):
                return None
        quoted_spans = _extract_quoted_spans(s_low)
        if not quoted_spans:
            return None
        if ev.utterance and not _quote_matches_utterance_exactly(quoted_spans, ev.utterance):
            return None
        subj_matches = _find_actor_subject_verb_matches(
            frame_no_thresh,
            ev.actor,
            _ACTION_VERBS_BY_KIND["say"],
            all_parties,
            ev=ev,
            world=world,
            checker_profile=checker_profile,
        )
        for m_act, m_verb in subj_matches:
            verb_end = m_act.end() + m_verb.end()
            # Speaker's clause must contain `<noise_level> dB` without an intervening subordinate/coordinated clause
            clause_around_speaker = re.split(
                r"[;]|,\s*(?:and|but|yet|while|whereas|although|though)\b|\b(?:while|whereas|although|though)\b",
                frame_no_thresh,
            )[0]
            if (
                m_act.start() >= len(clause_around_speaker)
                or db_str not in clause_around_speaker
            ):
                continue
            # Quote placeholder `""` must be either right after the speaker's attribution clause or right before it
            after_verb = frame_no_thresh[verb_end:]
            before_actor = frame_no_thresh[: m_act.start()]
            pre_quote_ok = (
                re.match(
                    rf"^\s*(?:(?:at\s+{ev.noise_level}\s*db|in\s+{_ARTICLE_OPT_RE}{re.escape(ev.room.lower())})\s*)*[,:]?\s*\"\"",
                    after_verb,
                )
                is not None
            )
            post_quote_ok = (
                re.search(r'^\s*""\s*[,.;:]?\s*$', before_actor) is not None
                and re.match(
                    rf"^\s*(?:(?:at\s+{ev.noise_level}\s*db|in\s+{_ARTICLE_OPT_RE}{re.escape(ev.room.lower())})\s*)+[.;!]?\s*$",
                    after_verb,
                )
                is not None
            )
            if pre_quote_ok or post_quote_ok:
                between_actor_verb = frame_no_thresh[m_act.end() : m_act.end() + m_verb.start()]
                used_p1 = _ACTOR_TO_VERB_ALLOWED_BETWEEN_RE.match(between_actor_verb) is None
                if used_p1:
                    return "SAY_5"
                if post_quote_ok and not pre_quote_ok:
                    return "SAY_2"
                if db_str in before_actor:
                    return "SAY_3"
                q_pos = after_verb.find('""')
                if q_pos >= 0 and ev.room.lower() in after_verb[q_pos + 2 :]:
                    return "SAY_4"
                return "SAY_1"
        return None

    if ev.kind == "message":
        if not ev.recipient:
            return None
        if _has_bundled_or_reordered_clause(frame_low, ev.actor):
            return None
        recip_esc = re.escape(ev.recipient.lower())
        if not re.search(rf"\b(?:to|for|messaged|texted|notified)\s+{recip_esc}\b", frame_low):
            return None
        quoted_spans = _extract_quoted_spans(s_low)
        if len(quoted_spans) > 1:
            return None
        if ev.utterance:
            if quoted_spans:
                if not _quote_matches_utterance_exactly(quoted_spans, ev.utterance):
                    return None
                subj_matches = _find_actor_subject_verb_matches(
                    frame_low,
                    ev.actor,
                    _ACTION_VERBS_BY_KIND["message"],
                    all_parties,
                    ev=ev,
                    world=world,
                    checker_profile=checker_profile,
                )
                msg_quote_bound = False
                for m_act, m_verb in subj_matches:
                    verb_end = m_act.end() + m_verb.end()
                    after_verb = frame_low[verb_end:]
                    before_actor = frame_low[: m_act.start()]
                    clause_after_verb = re.split(
                        r"[;]|,\s*(?:and|but|yet|while|whereas|although|though)\b|\b(?:while|whereas|although|though)\b",
                        after_verb,
                    )[0]
                    if '""' in clause_after_verb or re.search(r'^\s*""\s*[,.;:]?\s*$', before_actor) is not None:
                        msg_quote_bound = True
                        break
                if not msg_quote_bound:
                    return None
            else:
                utt_core = ev.utterance.rstrip(".!?").lower()
                if utt_core not in s_low:
                    return None
        return "MESSAGE_0"

    return None


def _sentence_matches_event(
    sentence: str,
    ev: Event,
    noise_threshold: int,
    world: World | None = None,
    *,
    prev_sentence: str | None = None,
    prev_event: Event | None = None,
    next_sentence: str | None = None,
    next_event: Event | None = None,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> bool:
    """Return True if `sentence` states `ev` with role-bound actor, action, object, ordered from/to, and room."""
    return (
        matched_event_form_id(
            sentence,
            ev,
            noise_threshold,
            world=world,
            prev_sentence=prev_sentence,
            prev_event=prev_event,
            next_sentence=next_sentence,
            next_event=next_event,
            checker_profile=checker_profile,
        )
        is not None
    )


def _event_content_present(
    sentence: str,
    ev: Event,
    world: World | None = None,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> bool:
    """Return True when `sentence` has the content of `ev` without calling the form matchers."""
    if checker_profile not in VALID_CHECKER_PROFILES:
        raise ValueError(
            f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
        )
    if not sentence or sentence == "no candidate sentence":
        return False
    if _has_tag_echo(sentence):
        return False

    s_low = sentence.lower()
    quoted_spans = _extract_quoted_spans(s_low)
    frame_low = _strip_quoted_spans(s_low)
    if ev.kind == "say":
        norm_utt = _normalize_utterance_or_quote(ev.utterance or "")
        if not norm_utt:
            return False
        if quoted_spans:
            norm_parts = [_normalize_utterance_or_quote(q) for q in quoted_spans]
            if not all(norm_parts) or " ".join(norm_parts) != norm_utt:
                return False
        else:
            m_that = re.search(r"\bthat\s+(.+)$", s_low)
            if m_that is None or _normalize_utterance_or_quote(m_that.group(1)) != norm_utt:
                return False
            frame_low = s_low[: m_that.start(1)] + '""'
    elif ev.kind == "message":
        if not ev.recipient:
            return False
        if len(quoted_spans) > 1:
            return False
        if ev.utterance:
            norm_utt = _normalize_utterance_or_quote(ev.utterance)
            if quoted_spans:
                if _normalize_utterance_or_quote(quoted_spans[0]) != norm_utt:
                    return False
            else:
                m_that = re.search(r"\bthat\s+(.+)$", s_low)
                if m_that is not None and _normalize_utterance_or_quote(m_that.group(1)) == norm_utt:
                    frame_low = s_low[: m_that.start(1)] + '""'
                else:
                    utt_core = ev.utterance.rstrip(".!?").lower()
                    if utt_core not in s_low:
                        return False
                    frame_low = s_low.replace(utt_core, '""', 1)

    actor_low = ev.actor.lower()
    actor_esc = re.escape(actor_low)
    if ev.kind == "see" and ev.occluded:
        if re.search(rf"\b{actor_esc}\b", frame_low) is None:
            return False
    else:
        if re.search(rf"\b{actor_esc}(?!'s|’s)\b", frame_low) is None:
            return False
    if _DIAG_PRONOUN_RE.search(frame_low) is not None:
        return False

    all_parties: Sequence[str] = (
        tuple(world.agents) + tuple(world.absent_parties)
        if world is not None
        else (ev.actor, *([ev.recipient] if ev.recipient else []))
    )
    allowed_parties = {actor_low}
    if ev.kind == "message" and ev.recipient:
        allowed_parties.add(ev.recipient.lower())
    party_pool = {p.lower() for p in ALL_KNOWN_PARTY_NAMES} | {p.lower() for p in all_parties}
    for p_low in party_pool:
        if p_low not in allowed_parties and re.search(rf"\b{re.escape(p_low)}\b", frame_low) is not None:
            return False

    if world is not None:
        if ev.kind in ("enter", "leave"):
            allowed_rooms = {
                r.lower() for r in (ev.room, ev.from_location, ev.to_location) if r
            }
        else:
            allowed_rooms = {ev.room.lower()} if ev.room else set()
        for o_room in world.rooms:
            o_room_low = o_room.lower()
            if o_room_low not in allowed_rooms and re.search(rf"\b{re.escape(o_room_low)}\b", frame_low) is not None:
                return False

    all_containers = _all_containers_set(world)
    if ev.kind == "move":
        allowed_containers = {
            c.lower() for c in (ev.target_object, ev.from_location, ev.to_location) if c
        } & all_containers
    elif ev.kind == "see":
        if ev.occluded:
            allowed_containers = {
                c.lower() for c in (ev.target_object, ev.from_location, ev.to_location) if c
            } & all_containers
        elif ev.to_location and ev.to_location.lower() in all_containers:
            allowed_containers = {
                c.lower() for c in (ev.target_object, ev.to_location) if c
            } & all_containers
        else:
            allowed_containers = (
                {ev.target_object.lower()} & all_containers if ev.target_object else set()
            )
    else:
        allowed_containers = set()
    for other_c in all_containers:
        if other_c not in allowed_containers and re.search(rf"\b{re.escape(other_c)}\b", frame_low) is not None:
            return False

    all_objects = (
        {o.lower() for o in world.objects}
        if world is not None
        else {o.lower() for dom in DOMAINS for o in dom.objects}
    )
    allowed_objects = (
        {ev.target_object.lower()} if (ev.kind in ("move", "see") and ev.target_object) else set()
    )
    for other_obj in all_objects:
        if other_obj not in allowed_objects and re.search(rf"\b{re.escape(other_obj)}\b", frame_low) is not None:
            return False

    is_station_move = is_station_transition_event(ev, world)
    if world is not None:
        all_fixtures = {f.lower() for f in world.fixtures_by_room.values() if f}
        allowed_fixtures = {
            c.lower() for c in (ev.target_object, ev.from_location, ev.to_location) if c
        } & all_fixtures
        for other_f in all_fixtures:
            if other_f not in allowed_fixtures and re.search(rf"\b{re.escape(other_f)}\b", frame_low) is not None:
                return False
    all_occluders = (
        {o.lower() for o in world.occluders_by_room.values() if o}
        if world is not None
        else {o.lower() for dom in DOMAINS for o in dom.occluders}
    )
    allowed_occluders: set[str] = set()
    if ev.occluded and ev.occluder:
        allowed_occluders.add(ev.occluder.lower())
    if is_station_move and ev.target_object:
        allowed_occluders.add(ev.target_object.lower())
    for other_occ in all_occluders:
        if other_occ not in allowed_occluders and re.search(rf"\b{re.escape(other_occ)}\b", frame_low) is not None:
            return False

    if _has_bundled_or_reordered_clause(frame_low, ev.actor):
        return False
    is_folded_movement = (
        ev.kind in ("enter", "leave")
        and bool(ev.from_location and ev.to_location)
        and _sentence_has_folded_from_and_arrival(
            frame_low,
            ev.from_location or "",
            ev.to_location or "",
        )
    )
    action_verbs: Sequence[str] = (
        _FOLDED_LEAVE_ENTER_VERBS
        if is_folded_movement
        else STATION_CHANGE_PERSON_VERBS
        if is_station_move
        else _ACTION_VERBS_BY_KIND.get(ev.kind, ())
    )
    if _has_forbidden_event_negation(
        frame_low,
        ev,
        all_parties,
        world=world,
        action_verbs=action_verbs,
        checker_profile=checker_profile,
    ):
        return False
    cleaned_neg = (
        _ADJACENT_ROOMS_COULD_NOT_HEAR_RE.sub("", frame_low)
        if ev.kind == "say"
        else frame_low
    )
    cleaned_neg = _FRONTED_TIME_PLACE_NEG_RE.sub("", cleaned_neg)
    cleaned_neg = _POST_ARG_BENIGN_NEG_RE.sub("", cleaned_neg)
    if ev.kind == "see" and ev.occluded:
        cleaned_neg = _COULD_NOT_SEE_RE.sub("", cleaned_neg)
    if _NEGATION_PATTERN.search(cleaned_neg) is not None:
        return False
    frame_words = re.findall(r"[a-z]+", cleaned_neg)
    if any(
        w in _NON_FACTIVE_OR_HEDGE_WORDS or w in _P1_HEDGE_AND_MODAL_WORDS
        for w in frame_words
    ) or any(p in cleaned_neg for p in _P1_HEDGE_PHRASES):
        return False

    if ev.target_object:
        target_esc = re.escape(ev.target_object.lower())
        if re.search(rf"\bno\s+(?:[a-z]+\s+of\s+)?{_ARTICLE_OPT_RE}{target_esc}\b", frame_low):
            return False
    for loc_piece in (ev.from_location, ev.to_location):
        if loc_piece:
            loc_esc = re.escape(loc_piece.lower())
            if re.search(rf"\bno\s+(?:[a-z]+\s+of\s+)?{_ARTICLE_OPT_RE}{loc_esc}\b", frame_low):
                return False

    if ev.kind not in ("message", "enter", "leave"):
        if not ev.room or ev.room.lower() not in frame_low:
            return False
        room_esc = re.escape(ev.room.lower())
        frame_for_room = re.sub(
            rf"\bnot\s+far\s+from\s+{_ARTICLE_OPT_RE}{room_esc}(?:\s+(?:doorway|threshold))?\b",
            "",
            frame_low,
        )
        if not re.search(
            rf"\b(?:in|from|inside|at|of)\s+{_ARTICLE_OPT_RE}{room_esc}(?!\s+(?:doorway|threshold)\b)\b",
            frame_for_room,
        ):
            return False

    if ev.kind == "say":
        frame_no_thresh = re.sub(r"\([^)]*threshold[^)]*\)", "", frame_low)
        db_str = f"{ev.noise_level} db"
        if db_str not in frame_no_thresh:
            return False
        for m_db in re.finditer(r"\b(\d+)\s*db\b", frame_no_thresh):
            if int(m_db.group(1)) != int(ev.noise_level):
                return False
        clause_around_speaker = re.split(
            r"[;]|,\s*(?:and|but|yet|while|whereas|although|though)\b|\b(?:while|whereas|although|though)\b",
            frame_no_thresh,
        )[0]
        if db_str not in clause_around_speaker:
            return False
        if not any(
            re.search(rf"\b{re.escape(v)}\b", frame_no_thresh) is not None
            for v in _ACTION_VERBS_BY_KIND["say"]
        ):
            return False
        return True

    if ev.kind == "message":
        recip_esc = re.escape((ev.recipient or "").lower())
        if not re.search(rf"\b(?:to|for|messaged|texted|notified)\s+{recip_esc}\b", frame_low):
            return False
        if not any(
            re.search(rf"\b{re.escape(v)}\b", frame_low) is not None
            for v in _ACTION_VERBS_BY_KIND["message"]
        ):
            return False
        return True

    if ev.kind == "move":
        if is_station_move:
            if not (ev.target_object and ev.from_location and ev.to_location):
                return False
            if _occluder_is_direct_object_of_move_verb(frame_low, ev.target_object):
                return False
            occ_esc = re.escape(ev.target_object.lower())
            if re.search(rf"\b{occ_esc}\b", frame_low) is None:
                return False
            if not any(
                re.search(rf"\b{re.escape(v)}\b", frame_low) is not None
                for v in STATION_CHANGE_PERSON_VERBS
            ):
                return False
            to_esc = re.escape(ev.to_location.lower())
            from_esc = re.escape(ev.from_location.lower())
            if re.search(rf"\b{to_esc}\b", frame_low) is None:
                return False
            if (
                re.search(rf"\b(?:to|into|toward|towards|onto)\s+{_ARTICLE_OPT_RE}{from_esc}\b", frame_low)
                is not None
                or re.search(rf"\b(?:from|out of)\s+{_ARTICLE_OPT_RE}{to_esc}\b", frame_low)
                is not None
            ):
                return False
            return True
        if not (ev.target_object and ev.from_location and ev.to_location):
            return False
        target_esc = re.escape(ev.target_object.lower())
        if re.search(rf"\b{target_esc}\b", frame_low) is None:
            return False
        has_active_move_verb = any(
            re.search(rf"\b{re.escape(v)}\b", frame_low) is not None
            for v in _ACTION_VERBS_BY_KIND["move"]
        )
        has_passive_move_verb = (
            checker_profile == "d"
            and re.search(
                rf"\bwas\s+(?:[a-z]+ly\s+)?(?:{'|'.join(re.escape(v) for v in _PASSIVE_MOVE_VERBS)})\b",
                frame_low,
            )
            is not None
        )
        if not (has_active_move_verb or has_passive_move_verb):
            return False
        from_esc = re.escape(ev.from_location.lower())
        to_esc = re.escape(ev.to_location.lower())
        has_from_prep = (
            re.search(rf"\b(?:from|out of)\s+{_ARTICLE_OPT_RE}{from_esc}\b", frame_low) is not None
        )
        has_to_prep = (
            re.search(
                rf"\b(?:to|into|toward|towards|at|in|onto)\s+{_ARTICLE_OPT_RE}{to_esc}\b",
                frame_low,
            )
            is not None
        )
        wrong_from_prep = (
            re.search(rf"\b(?:to|into|toward|towards|onto)\s+{_ARTICLE_OPT_RE}{from_esc}\b", frame_low)
            is not None
        )
        wrong_to_prep = (
            re.search(rf"\b(?:from|out of)\s+{_ARTICLE_OPT_RE}{to_esc}\b", frame_low) is not None
        )
        if not (has_from_prep and has_to_prep) or wrong_from_prep or wrong_to_prep:
            return False
        if checker_profile == "c" and not _ordered_from_to_positions(
            frame_low,
            ev.from_location,
            ev.to_location,
            require_from_prep=True,
        ):
            return False
        if ev.occluded:
            if (
                not ev.occluder
                or ev.occluder.lower() not in frame_low
                or not _occluder_governs_blocked(frame_low, ev.occluder)
            ):
                return False
        else:
            if any(bp in frame_low for bp in BLOCKING_PHRASES):
                return False
        return True

    if ev.kind == "see":
        if not ev.target_object:
            return False
        target_esc = re.escape(ev.target_object.lower())
        if re.search(rf"\b{target_esc}\b", frame_low) is None:
            return False
        if ev.occluded:
            if not ev.occluder or re.search(rf"\b{re.escape(ev.occluder.lower())}\b", frame_low) is None:
                return False
            if FAR_SIDE_ALCOVE_STATION.lower() not in frame_low:
                return False
            if _sentence_asserts_sighting_of_target(frame_low, ev, all_parties):
                return False
            if (
                re.search(
                    r"\bwas\s+(?:[a-z]+ly\s+)?(?:seen|observed|spotted|noticed|viewed|inspected|examined|checked)\b",
                    frame_low,
                )
                is not None
            ):
                return False
            occ_blocked_ok = _occluder_governs_blocked(frame_low, ev.occluder)
            occ_hid_ok = (
                checker_profile == "d"
                and re.search(
                    r"\b(?:hid|was\s+(?:[a-z]+ly\s+)?hidden|was\s+(?:[a-z]+ly\s+)?blocked)\b",
                    frame_low,
                )
                is not None
            )
            if not (occ_blocked_ok or occ_hid_ok):
                return False
            return True
        if (
            any(bp in frame_low for bp in BLOCKING_PHRASES)
            or re.search(r"\b(?:hid|hidden)\b", frame_low) is not None
        ):
            return False
        if ev.to_location and ev.to_location.lower() in all_containers:
            if re.search(rf"\b{re.escape(ev.to_location.lower())}\b", frame_low) is None:
                return False
        has_active_see_verb = any(
            re.search(rf"\b{re.escape(v)}(?!\s+for\b)\b", frame_low) is not None
            for v in SIGHTING_VERBS
        )
        has_passive_see_verb = (
            checker_profile == "d"
            and re.search(
                r"\bwas\s+(?:[a-z]+ly\s+)?(?:seen|observed|spotted|noticed|viewed|inspected|examined|checked)\b",
                frame_low,
            )
            is not None
        )
        if not (has_active_see_verb or has_passive_see_verb):
            return False
        return True

    if ev.kind in ("enter", "leave"):
        if not (ev.from_location and ev.to_location):
            return False
        if ev.kind == "enter" and _sentence_states_non_arrival_action(frame_low, world, all_parties):
            return False
        if not any(re.search(rf"\b{re.escape(v)}\b", frame_low) is not None for v in action_verbs):
            return False
        from_esc = re.escape(ev.from_location.lower())
        to_esc = re.escape(ev.to_location.lower())
        has_from = (
            re.search(
                rf"\b(?:from|out of|exited|left|departed)\s+{_ARTICLE_OPT_RE}{from_esc}\b",
                frame_low,
            )
            is not None
        )
        has_to = (
            re.search(
                rf"\b(?:to|into|toward|towards|for|onto|in|at|entered|arrived\s+in)\s+{_ARTICLE_OPT_RE}{to_esc}(?!\s+(?:doorway|threshold)\b)\b",
                frame_low,
            )
            is not None
        )
        if not (has_from and has_to):
            return False
        if checker_profile == "c" and not _ordered_from_to_positions(
            frame_low,
            ev.from_location,
            ev.to_location,
            require_from_prep=(ev.kind != "leave"),
            allow_dest_before_source=is_folded_movement,
        ):
            return False
        return True

    return False


def _sentence_rejection_rule_id(
    sentence: str,
    ev: Event,
    noise_threshold: int,
    world: World | None = None,
    *,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> str:
    """Return the specific `rule_id` from `EVENT_FIDELITY_SUBRULE_IDS` explaining why `sentence` failed `ev`."""
    if not sentence or sentence == "no candidate sentence":
        return "other_event_fidelity"
    if _has_tag_echo(sentence):
        return "tag_echo"
    s_low = sentence.lower()
    frame_low = _strip_quoted_spans(s_low)
    all_parties: Sequence[str] = (
        tuple(world.agents) + tuple(world.absent_parties)
        if world is not None
        else (ev.actor, *([ev.recipient] if ev.recipient else []))
    )
    all_containers = _all_containers_set(world)
    is_station_move = is_station_transition_event(ev, world)
    action_verbs: Sequence[str] = (
        STATION_CHANGE_PERSON_VERBS
        if is_station_move
        else _ACTION_VERBS_BY_KIND.get(ev.kind, ())
    )

    if (
        checker_profile == "c"
        and not _sentence_matches_event(
            sentence,
            ev,
            noise_threshold,
            world=world,
            checker_profile="c",
        )
        and _sentence_matches_event(
            sentence,
            ev,
            noise_threshold,
            world=world,
            checker_profile="d",
        )
    ):
        if (
            ev.kind == "move"
            and not is_station_move
            and _sentence_matches_passive_move_by_agent(frame_low, ev, all_parties, world)
        ):
            return "m3_by_agent"
        if (
            ev.kind == "see"
            and ev.occluded
            and ev.occluder
            and _sentence_matches_v2_occluded_see_hid(frame_low, ev, all_parties, world)
        ):
            return "v2_hid"
        if _actor_precedes_verb_as_subject(
            frame_low,
            ev.actor,
            action_verbs,
            all_parties,
            ev=ev,
            world=world,
            checker_profile="d",
        ) and not _actor_precedes_verb_as_subject(
            frame_low,
            ev.actor,
            action_verbs,
            all_parties,
            ev=ev,
            world=world,
            checker_profile="c",
        ):
            return "p1_phrase"
        if ev.kind == "move":
            return "m2_path"

    if not _sentence_matches_event(
        sentence,
        ev,
        noise_threshold,
        world=world,
        checker_profile=checker_profile,
    ) and _event_content_present(sentence, ev, world, checker_profile):
        return "form_not_accepted"

    if ev.kind == "say":
        if (
            "'" in s_low
            and not _extract_quoted_spans(s_low)
            and ev.utterance
            and ev.utterance.rstrip(".!?").lower() in s_low
        ):
            return "defect_6_single_quote"

    if ev.kind in ("say", "message") and ev.utterance:
        quoted_spans = _extract_quoted_spans(s_low)
        utt_core = ev.utterance.rstrip(".!?").lower()
        if (
            quoted_spans
            and any(utt_core in q for q in quoted_spans)
            and not _quote_matches_utterance_exactly(quoted_spans, ev.utterance)
        ):
            return "fix_quote_equals_utterance"

    actor_m = re.search(rf"\b{re.escape(ev.actor.lower())}(?!'s|’s)\b", frame_low)
    occ_m = (
        re.search(rf"\b{re.escape(ev.occluder.lower())}\b", frame_low)
        if (ev.kind == "see" and ev.occluded and ev.occluder)
        else None
    )
    subj_start = (
        occ_m.start()
        if (
            occ_m is not None
            and (actor_m is None or occ_m.start() < actor_m.start())
        )
        else (actor_m.start() if actor_m is not None else len(frame_low))
    )
    if _has_fronted_bystander_in_prefix(frame_low[:subj_start], ev.actor, all_parties):
        return "fix_no_fronted_bystander"

    if ev.kind == "see" and any(
        re.search(rf"\b{re.escape(c)}\b", frame_low[:subj_start]) is not None
        for c in all_containers
    ):
        return "fix_no_fronted_container_see"

    if _has_bundled_or_reordered_clause(frame_low, ev.actor):
        return "bundled_event"

    cleaned_for_hedge = (
        _ADJACENT_ROOMS_COULD_NOT_HEAR_RE.sub("", frame_low)
        if ev.kind == "say"
        else frame_low
    )
    if ev.kind == "see" and ev.occluded:
        cleaned_for_hedge = _COULD_NOT_SEE_RE.sub("", cleaned_for_hedge)
    if (
        _has_forbidden_event_negation(
            frame_low,
            ev,
            all_parties,
            action_verbs=action_verbs,
            checker_profile=checker_profile,
        )
        or any(
            w in _NON_FACTIVE_OR_HEDGE_WORDS or w in _P1_HEDGE_AND_MODAL_WORDS
            for w in re.findall(r"[a-z]+", cleaned_for_hedge)
        )
        or any(p in cleaned_for_hedge for p in _P1_HEDGE_PHRASES)
    ):
        return "negation_or_hedge"

    if world is not None:
        if ev.kind not in ("enter", "leave"):
            for o_room in world.rooms:
                if o_room.lower() != ev.room.lower() and o_room.lower() in frame_low:
                    return "other_room"
        else:
            allowed_rooms = {
                ev.room.lower(),
                (ev.from_location or "").lower(),
                (ev.to_location or "").lower(),
            }
            for o_room in world.rooms:
                if o_room.lower() not in allowed_rooms and o_room.lower() in frame_low:
                    return "other_room"

    if ev.kind != "message" and ev.kind not in ("enter", "leave"):
        room_esc = re.escape(ev.room.lower())
        if ev.room.lower() not in frame_low or not re.search(
            rf"\b(?:in|from|inside|at|of)\s+{_ARTICLE_OPT_RE}{room_esc}(?!\s+(?:doorway|threshold)\b)\b",
            frame_low,
        ):
            if ev.kind == "say" and ev.room.lower() in s_low:
                return "defect_7_say_room"
            return "missing_room"

    if ev.kind == "say":
        quoted_spans = _extract_quoted_spans(s_low)
        if not quoted_spans or (
            ev.utterance and not _quote_matches_utterance_exactly(quoted_spans, ev.utterance)
        ):
            return "missing_quote"
        frame_no_thresh = re.sub(r"\([^)]*threshold[^)]*\)", "", frame_low)
        db_str = f"{ev.noise_level} db"
        if db_str not in frame_no_thresh or any(
            int(m_db.group(1)) != int(ev.noise_level)
            for m_db in re.finditer(r"\b(\d+)\s*db\b", frame_no_thresh)
        ):
            return "missing_db"
        clause_around_speaker = re.split(
            r"[;]|,\s*(?:and|but|yet|while|whereas|although|though)\b|\b(?:while|whereas|although|though)\b",
            frame_no_thresh,
        )[0]
        if db_str not in clause_around_speaker:
            return "defect_5_say_clause"

    candidate_verbs = set(action_verbs)
    if checker_profile == "d" and ev.kind == "move" and not is_station_move:
        candidate_verbs |= set(_PASSIVE_MOVE_VERBS)
    if ev.kind == "see" and ev.occluded and ev.occluder:
        candidate_verbs |= {"blocked"}
        if checker_profile == "d":
            candidate_verbs |= {"hid"}
    if not any(re.search(rf"\b{re.escape(v)}\b", frame_low) is not None for v in candidate_verbs):
        return "wrong_verb"

    if ev.kind in ("enter", "leave", "move") and not is_station_move:
        if ev.from_location and ev.from_location.lower() not in frame_low:
            return "missing_from"
        if ev.to_location and ev.to_location.lower() not in frame_low:
            return "missing_to"
        if (
            ev.from_location
            and ev.to_location
            and not _ordered_from_to_positions(
                frame_low,
                ev.from_location,
                ev.to_location,
                require_from_prep=False,
            )
        ):
            return "from_after_to"
        if (
            ev.from_location
            and ev.to_location
            and not _ordered_from_to_positions(
                frame_low,
                ev.from_location,
                ev.to_location,
                require_from_prep=(ev.kind != "leave"),
            )
        ):
            return "defect_3_move_path" if ev.kind == "move" else "from_after_to"

    if (
        not _actor_precedes_verb_as_subject(
            frame_low,
            ev.actor,
            action_verbs,
            all_parties,
            ev=ev,
            world=world,
            checker_profile=checker_profile,
        )
        and not _sentence_states_occluder_blocked_actor_sight(
            s_low,
            ev,
            all_parties=all_parties,
            all_containers=all_containers,
        )
        and not (
            checker_profile == "d"
            and ev.kind == "move"
            and not is_station_move
            and _sentence_matches_passive_move_by_agent(frame_low, ev, all_parties, world)
        )
        and not (
            checker_profile == "d"
            and ev.kind == "see"
            and ev.occluded
            and ev.occluder
            and _sentence_matches_v2_occluded_see_hid(frame_low, ev, all_parties, world)
        )
    ):
        if re.search(rf"\b{re.escape(ev.actor.lower())}(?!'s|’s)\b", frame_low) is not None:
            return "defect_4_actor_subject"
        return "actor_not_subject"

    if (ev.occluded and (not ev.occluder or not _occluder_governs_blocked(frame_low, ev.occluder))) or (
        not ev.occluded and any(bp in frame_low for bp in BLOCKING_PHRASES)
    ):
        if ev.occluded and ev.occluder and ev.occluder.lower() in frame_low and "blocked" in frame_low:
            return "defect_2_occluder_blocked"
        return "occluder_clause"

    if ev.target_object and ev.target_object.lower() in frame_low:
        return "defect_1_object"

    return "other_event_fidelity"


def _find_sentence_with_substring(prose: str, substring: str) -> str:
    """Return the first sentence in `prose` containing `substring` (case-insensitive), or `'no candidate sentence'`."""
    norm_prose = normalize_prose_line_endings(prose)
    sub_low = substring.lower()
    for para in norm_prose.split("\n\n"):
        for sent in _split_prose_sentences(para.strip()):
            if sub_low in sent.lower():
                return sent
    return "no candidate sentence"


def check_prose_no_markers(prose: str) -> None:
    """Prose check (a): refuse if any bracket marker `[...]`, fact ID `F0`..`F9`, or `step N` survives."""
    prose = normalize_prose_line_endings(prose)
    bracket_match = _BRACKET_MARKER_RE.search(prose)
    if bracket_match is not None:
        cand = _find_sentence_with_substring(prose, bracket_match.group(0))
        _raise_prose_check_error(
            "a_no_markers_bracket",
            f"Render check (a) failed: surviving bracket marker {bracket_match.group(0)!r} in prose (candidate sentence: {cand!r}).",
            failing_sentence=cand,
            rule_id="tag_echo" if _has_tag_echo(bracket_match.group(0)) else None,
        )
    fact_match = _FACT_ID_RE.search(prose)
    if fact_match is not None:
        cand = _find_sentence_with_substring(prose, fact_match.group(0))
        _raise_prose_check_error(
            "a_no_markers_fact_id",
            f"Render check (a) failed: surviving fact ID {fact_match.group(0)!r} in prose (candidate sentence: {cand!r}).",
            failing_sentence=cand,
        )
    step_match = _STEP_NUMBER_RE.search(prose)
    if step_match is not None:
        cand = _find_sentence_with_substring(prose, step_match.group(0))
        _raise_prose_check_error(
            "a_no_markers_step_number",
            f"Render check (a) failed: surviving step number {step_match.group(0)!r} in prose (candidate sentence: {cand!r}).",
            failing_sentence=cand,
        )


def check_prose_banned_adverbs(prose: str) -> tuple[str, ...]:
    """Prose check (b): refuse if any banned mental/emotional adverb from `BANNED_ADVERBS` appears."""
    prose = normalize_prose_line_endings(prose)
    hits = tuple(dict.fromkeys(m.group(1).lower() for m in _BANNED_PATTERN.finditer(prose)))
    if hits:
        cand = _find_sentence_with_substring(prose, hits[0])
        _raise_prose_check_error(
            "b_banned_adverbs",
            f"Render check (b) failed: prose contains banned unlogged mental/emotional adverb(s): {hits} (candidate sentence: {cand!r}).",
            failing_sentence=cand,
        )
    return ()


_FALSE_NO_OCCLUDER_RE = re.compile(
    r"(?:\b(?:no|without\s+(?:a|an|any)|lacks?\s+(?:a|an|any)|has\s+no|is\s+no|there\s+is\s+no)\s+(?:named\s+)?occluders?\b"
    r"|\boccluders?\s+(?:is|are)\s+(?:absent|none|missing)\b)",
    re.IGNORECASE,
)
_FALSE_NO_CONTAINER_RE = re.compile(
    r"(?:\b(?:no|without\s+(?:a|an|any)|lacks?\s+(?:a|an|any)|has\s+no|is\s+no|there\s+(?:is|are)\s+no)\s+(?:named\s+)?containers?\b"
    r"|\bcontainers?\s+(?:is|are)\s+(?:absent|none|missing)\b)",
    re.IGNORECASE,
)
_FALSE_NO_FIXTURE_RE = re.compile(
    r"(?:\b(?:no|without\s+(?:a|an|any)|lacks?\s+(?:a|an|any)|has\s+no|is\s+no|there\s+(?:is|are)\s+no)\s+(?:named\s+)?fixtures?\b"
    r"|\bfixtures?\s+(?:is|are)\s+(?:absent|none|missing)\b)",
    re.IGNORECASE,
)
_FALSE_NO_STATION_RE = re.compile(
    r"\b(?:no|without\s+(?:a|an|any)|lacks?\s+(?:a|an|any)|has\s+no|is\s+no|there\s+is\s+no)\s+"
    r"(?:container\s+bay|far-side\s+alcove)\b",
    re.IGNORECASE,
)


def _split_setup_clauses_for_room_attribution(sentence: str) -> tuple[str, ...]:
    """Split a setup sentence on `;` so multi-room semicolon lists scope each clause to its own room(s)."""
    parts = [p.strip() for p in sentence.split(";") if p.strip()]
    return tuple(parts) if parts else (sentence,)


def _check_setup_optional_items_for_false_statements(
    setup_sents: Sequence[str],
    world: World,
) -> None:
    """Refuse false statements about optional setup items (occluders, containers, fixtures, stations) while accepting omission."""
    room_by_low = {r.lower(): r for r in world.rooms}
    occ_to_room = {occ.lower(): r for r, occ in world.occluders_by_room.items()}
    cont_to_room = {
        c.lower(): r
        for r, pair in world.containers_by_room.items()
        for c in pair
    }
    fix_to_room = {
        fix.lower(): r
        for r, fix in world.fixtures_by_room.items()
        if fix
    }

    for sent in setup_sents:
        s_low = sent.lower()
        # 1. Explicit false negation of occluder, container, fixture, or station in a room that has one
        if _FALSE_NO_OCCLUDER_RE.search(s_low):
            _raise_prose_check_error(
                "c_fidelity_false_statement",
                f"Render check (c) failed: setup prose falsely asserts no occluder in a room that has one (candidate sentence: {sent!r}).",
                failing_sentence=sent,
                failure_kind="false",
            )
        if _FALSE_NO_CONTAINER_RE.search(s_low):
            _raise_prose_check_error(
                "c_fidelity_false_statement",
                f"Render check (c) failed: setup prose falsely asserts no container in a room that has containers (candidate sentence: {sent!r}).",
                failing_sentence=sent,
                failure_kind="false",
            )
        if _FALSE_NO_FIXTURE_RE.search(s_low):
            _raise_prose_check_error(
                "c_fidelity_false_statement",
                f"Render check (c) failed: setup prose falsely asserts no fixture in a room that has one (candidate sentence: {sent!r}).",
                failing_sentence=sent,
                failure_kind="false",
            )
        if _FALSE_NO_STATION_RE.search(s_low):
            _raise_prose_check_error(
                "c_fidelity_stations",
                f"Render check (c) failed: setup prose falsely negates station ('container bay' or 'far-side alcove') (candidate sentence: {sent!r}).",
                failing_sentence=sent,
                failure_kind="false",
            )

        for occ_low, true_room in occ_to_room.items():
            if re.search(
                rf"\b(?:no|without\s+(?:a|an|the|any)|not\s+(?:a|an|the))\s+{re.escape(occ_low)}\b",
                s_low,
            ):
                _raise_prose_check_error(
                    "c_fidelity_occluder",
                    f"Render check (c) failed: setup prose falsely negates occluder '{world.occluders_by_room[true_room]}' for room '{true_room}' (candidate sentence: {sent!r}).",
                    failing_sentence=sent,
                    failure_kind="false",
                )
        for c_low, true_room in cont_to_room.items():
            if re.search(
                rf"\b(?:no|without\s+(?:a|an|the|any)|not\s+(?:a|an|the))\s+{re.escape(c_low)}\b",
                s_low,
            ):
                _raise_prose_check_error(
                    "c_fidelity_containers",
                    f"Render check (c) failed: setup prose falsely negates container '{c_low}' for room '{true_room}' (candidate sentence: {sent!r}).",
                    failing_sentence=sent,
                    failure_kind="false",
                )
        for fix_low, true_room in fix_to_room.items():
            if re.search(
                rf"\b(?:no|without\s+(?:a|an|the|any)|not\s+(?:a|an|the))\s+{re.escape(fix_low)}\b",
                s_low,
            ):
                _raise_prose_check_error(
                    "c_fidelity_fixtures",
                    f"Render check (c) failed: setup prose falsely negates fixture '{fix_low}' for room '{true_room}' (candidate sentence: {sent!r}).",
                    failing_sentence=sent,
                    failure_kind="false",
                )

        # 2. Check room attribution within each semicolon-separated clause of the setup sentence
        for clause in _split_setup_clauses_for_room_attribution(sent):
            c_low = clause.lower()
            clause_rooms = [
                room_obj
                for r_low, room_obj in room_by_low.items()
                if r_low in c_low
            ]
            if not clause_rooms:
                continue
            clause_room_set = {r.lower() for r in clause_rooms}

            for occ_low, true_room in occ_to_room.items():
                if occ_low in c_low and true_room.lower() not in clause_room_set:
                    wrong_room = clause_rooms[0]
                    _raise_prose_check_error(
                        "c_fidelity_occluder",
                        f"Render check (c) failed: setup prose falsely places occluder '{world.occluders_by_room[true_room]}' (belongs to '{true_room}') in room '{wrong_room}' (candidate sentence: {sent!r}).",
                        failing_sentence=sent,
                        failure_kind="false",
                    )

            for cont_low, true_room in cont_to_room.items():
                if cont_low in c_low and true_room.lower() not in clause_room_set:
                    wrong_room = clause_rooms[0]
                    _raise_prose_check_error(
                        "c_fidelity_containers",
                        f"Render check (c) failed: setup prose falsely places container '{cont_low}' (belongs to '{true_room}') in room '{wrong_room}' (candidate sentence: {sent!r}).",
                        failing_sentence=sent,
                        failure_kind="false",
                    )

            for fix_low, true_room in fix_to_room.items():
                if fix_low in c_low and true_room.lower() not in clause_room_set:
                    wrong_room = clause_rooms[0]
                    _raise_prose_check_error(
                        "c_fidelity_fixtures",
                        f"Render check (c) failed: setup prose falsely places fixture '{fix_low}' (belongs to '{true_room}') in room '{wrong_room}' (candidate sentence: {sent!r}).",
                        failing_sentence=sent,
                        failure_kind="false",
                    )


def check_prose_rule_and_hearing_threshold(prose: str, world: World) -> None:
    """Prose check (d): refuse unless the belief-persistence rule sentence and hearing threshold appear in the setup prose."""
    prose = normalize_prose_line_endings(prose)
    paragraphs = [p.strip() for p in prose.split("\n\n") if p.strip()]
    setup_text = paragraphs[0] if paragraphs else prose
    rule_count = setup_text.count(BELIEF_PERSISTENCE_RULE)
    if rule_count != 1:
        cand = _find_sentence_with_substring(setup_text, "assumes")
        rule_kind = "absent" if rule_count == 0 and cand == "no candidate sentence" else "altered"
        _raise_prose_check_error(
            "d_rule_sentence",
            f"Render check (d) failed: setup prose must contain BELIEF_PERSISTENCE_RULE byte-identically once (found {rule_count}; candidate sentence: {cand!r}).",
            failing_sentence=cand,
            failure_kind=rule_kind,
        )
    threshold_str = f"{world.noise_threshold} dB"
    if threshold_str.lower() not in setup_text.lower() or "doorway" not in setup_text.lower():
        cand = _find_sentence_with_substring(setup_text, "threshold")
        if cand == "no candidate sentence":
            cand = _find_sentence_with_substring(setup_text, "dB")
        thresh_kind = "absent" if cand == "no candidate sentence" else "altered"
        if cand == "no candidate sentence":
            cand = _find_sentence_with_substring(setup_text, "doorway")
        _raise_prose_check_error(
            "d_hearing_threshold",
            f"Render check (d) failed: setup prose is missing the doorway hearing threshold '{threshold_str}' (candidate sentence: {cand!r}).",
            failing_sentence=cand,
            failure_kind=thresh_kind,
        )


def check_prose_render_fidelity(
    prose: str,
    world: World,
    focal_agent: str | None = None,
    *,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> None:
    """Prose check (c): validate complete event-log and setup fidelity using `world` (never keys).

    Verifies:
    1. Setup states every required item that a key, lure, or validator depends on:
       focal_agent, every room, doorway edge (both room names in one setup sentence), initial agent room
       (each agent and starting room in one setup sentence), absent party, verbatim goal, and stake edge.
       Optional setup items that no key, lure, or validator depends on (setup containers, fixtures, occluders,
       and setup station names) are accepted if omitted, and refused as false if a setup sentence asserts
       something false about them.
    2. Every event in `world.events` is stated in the prose with its actor, action, object, place,
       and room in exact relative chronological order.
    3. Nothing the event log lacks is asserted (no unlogged party names, rooms, containers, objects,
       unlogged motives on unknowable `why` actions, unlogged note placers on unknowable `who` actions,
       or extra unlogged event sentences).
    """
    if checker_profile not in VALID_CHECKER_PROFILES:
        raise ValueError(
            f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
        )
    prose = normalize_prose_line_endings(prose)
    prose_low = prose.lower()
    paragraphs = [p.strip() for p in prose.split("\n\n") if p.strip()]
    setup_text = paragraphs[0] if paragraphs else prose
    setup_low = setup_text.lower()
    setup_sents = _split_prose_sentences(setup_text)
    setup_sents_low = [s.lower() for s in setup_sents]

    if focal_agent is not None and focal_agent.lower() not in setup_low:
        cand = setup_sents[0] if setup_sents else "no candidate sentence"
        _raise_prose_check_error(
            "c_fidelity_focal_agent",
            f"Render check (c) failed: focal_agent '{focal_agent}' is missing from setup prose (candidate sentence: {cand!r}).",
            failing_sentence=cand,
            failure_kind="absent",
        )

    # 1. Verify required rooms in setup and refuse any false statements about optional setup items
    for room in world.rooms:
        if room.lower() not in setup_low:
            cand = setup_sents[0] if setup_sents else "no candidate sentence"
            _raise_prose_check_error(
                "c_fidelity_room_setup",
                f"Render check (c) failed: room '{room}' is missing from setup prose (candidate sentence: {cand!r}).",
                failing_sentence=cand,
                failure_kind="absent",
            )

    _check_setup_optional_items_for_false_statements(setup_sents, world)

    # Verify doorways: both room names of each edge must appear in one setup sentence
    for r_a, r_b in world.doorways:
        if not any(r_a.lower() in s_low and r_b.lower() in s_low for s_low in setup_sents_low):
            cand = _find_sentence_with_substring(setup_text, "doorway")
            _raise_prose_check_error(
                "c_fidelity_doorways",
                f"Render check (c) failed: doorway ({r_a!r}, {r_b!r}) missing from setup prose (candidate sentence: {cand!r}).",
                failing_sentence=cand,
                failure_kind="absent",
            )

    # Verify initial agent rooms (agent name and starting room in the same setup sentence), absent parties, goals, and stakes
    for ag in world.agents:
        init_r = world.initial_agent_rooms[ag]
        if not any(
            re.search(rf"\b{re.escape(ag.lower())}\b", s_low) and init_r.lower() in s_low
            for s_low in setup_sents_low
        ):
            cand = _find_sentence_with_substring(setup_text, ag)
            other_rooms_for_ag = [
                r for r in world.rooms if r.lower() != init_r.lower()
            ]
            has_wrong_init_room = any(
                re.search(rf"\b{re.escape(ag.lower())}\b", s_low)
                and any(o_r.lower() in s_low for o_r in other_rooms_for_ag)
                and any(w in s_low for w in ("start", "starts", "begin", "begins", "initial", "initially"))
                for s_low in setup_sents_low
            )
            _raise_prose_check_error(
                "c_fidelity_initial_room",
                f"Render check (c) failed: initial room '{init_r}' for agent '{ag}' missing from setup prose (candidate sentence: {cand!r}).",
                failing_sentence=cand,
                failure_kind="false" if has_wrong_init_room else "absent",
            )
        goal_txt = world.goals[ag].goal_text.lower()
        if goal_txt not in setup_low:
            cand = _find_sentence_with_substring(setup_text, ag)
            has_partial_goal = any(
                re.search(rf"\b{re.escape(ag.lower())}\b", s_low)
                and any(w in s_low for w in ("plan", "plans", "goal", "aims", "intends"))
                for s_low in setup_sents_low
            )
            _raise_prose_check_error(
                "c_fidelity_goal",
                f"Render check (c) failed: goal '{world.goals[ag].goal_text}' for agent '{ag}' missing from setup prose (candidate sentence: {cand!r}).",
                failing_sentence=cand,
                failure_kind="altered" if has_partial_goal else "absent",
            )

    for abs_p in world.absent_parties:
        if not re.search(rf"\b{re.escape(abs_p.lower())}\b", setup_low):
            cand = _find_sentence_with_substring(setup_text, "off-site")
            _raise_prose_check_error(
                "c_fidelity_absent_party",
                f"Render check (c) failed: absent party '{abs_p}' missing from setup prose (candidate sentence: {cand!r}).",
                failing_sentence=cand,
                failure_kind="absent",
            )

    staked_agents = {stake.agent for stake in world.stake_edges}
    for abs_p in world.absent_parties:
        if abs_p not in staked_agents:
            cand = _find_sentence_with_substring(setup_text, abs_p)
            _raise_prose_check_error(
                "c_fidelity_stake_edge",
                f"Render check (c) failed: absent party '{abs_p}' has no logged stake edge in setup prose (candidate sentence: {cand!r}).",
                failing_sentence=cand,
                failure_kind="absent",
            )

    for stake in world.stake_edges:
        if count_stake_statement_occurrences(setup_text, stake) < 1:
            cand = _find_sentence_with_substring(setup_text, stake.agent)
            has_altered_stake = any(
                re.search(rf"\b{re.escape(stake.agent.lower())}\b", s_low)
                and STAKE_RELATION_PHRASE.lower() in s_low
                for s_low in setup_sents_low
            )
            _raise_prose_check_error(
                "c_fidelity_stake_edge",
                f"Render check (c) failed: stake edge for '{stake.agent}' ('{STAKE_RELATION_PHRASE} {stake.dependency_phrase}') missing from setup prose (candidate sentence: {cand!r}).",
                failing_sentence=cand,
                failure_kind="altered" if has_altered_stake else "absent",
            )

    # 2. Verify no unlogged party names or foreign domain entities appear anywhere in the prose
    allowed_parties = set(world.agents) | set(world.absent_parties)
    for party_name in ALL_KNOWN_PARTY_NAMES - allowed_parties:
        if re.search(rf"\b{re.escape(party_name)}\b", prose):
            cand = _find_sentence_with_substring(prose, party_name)
            _raise_prose_check_error(
                "c_fidelity_unlogged_party",
                f"Render check (c) failed: unlogged party name '{party_name}' asserted in prose (candidate sentence: {cand!r}).",
                failing_sentence=cand,
                failure_kind="false",
            )

    current_domain = next((d for d in DOMAINS if d.name == world.domain_name), None)
    for dom in DOMAINS:
        if dom.name == world.domain_name:
            continue
        foreign_phrases = (
            *dom.rooms,
            *dom.objects,
            *(c for pair in dom.containers for c in pair),
            *dom.occluders,
            *dom.fixtures,
            dom.note_item,
            dom.side_mechanism,
            *dom.side_reasons,
        )
        for phrase in foreign_phrases:
            if phrase.lower() in prose_low:
                cand = _find_sentence_with_substring(prose, phrase)
                _raise_prose_check_error(
                    "c_fidelity_unlogged_entity",
                    f"Render check (c) failed: unlogged entity/phrase '{phrase}' from domain '{dom.name}' asserted in prose (candidate sentence: {cand!r}).",
                    failing_sentence=cand,
                    failure_kind="false",
                )

    # Check that unlogged side_reasons or unlogged note placement are never asserted when unknowable
    if current_domain is not None:
        logged_reasons = {ev.stated_reason.lower() for ev in world.events if ev.stated_reason}
        for reason_str in current_domain.side_reasons:
            if reason_str.lower() not in logged_reasons and reason_str.lower() in prose_low:
                cand = _find_sentence_with_substring(prose, reason_str)
                _raise_prose_check_error(
                    "c_fidelity_unlogged_motive",
                    f"Render check (c) failed: unlogged motive '{reason_str}' asserted in prose (candidate sentence: {cand!r}).",
                    failing_sentence=cand,
                    failure_kind="false",
                )
        note_moves = [
            ev
            for ev in world.events
            if ev.kind == "move" and ev.target_object == current_domain.note_item
        ]
        if not note_moves:
            for ag in allowed_parties:
                if (
                    f"{ag.lower()} placed the {current_domain.note_item.lower()}" in prose_low
                    or f"{ag.lower()} moved the {current_domain.note_item.lower()}" in prose_low
                ):
                    cand = _find_sentence_with_substring(prose, current_domain.note_item)
                    _raise_prose_check_error(
                        "c_fidelity_unlogged_placer",
                        f"Render check (c) failed: unlogged placement of '{current_domain.note_item}' by '{ag}' asserted in prose (candidate sentence: {cand!r}).",
                        failing_sentence=cand,
                        failure_kind="false",
                    )

    # 3. Verify every event in `world.events` is stated in exact relative order and no extra event sentences exist
    # Paragraph 1 (`paragraphs[0]`) is structurally the setup paragraph; `paragraphs[1:]` are event paragraphs.
    if len(paragraphs) < 2:
        cand = setup_sents[-1] if setup_sents else "no candidate sentence"
        _raise_prose_check_error(
            "c_fidelity_paragraph_split",
            f"Render check (c) failed: prose must separate the setup paragraph from the event paragraph(s) with a blank line ('\\n\\n') (candidate sentence: {cand!r}).",
            failing_sentence=cand,
            failure_kind="altered",
        )
        return
    event_sentences: list[str] = []
    for ev_para in paragraphs[1:]:
        event_sentences.extend(_split_prose_sentences(ev_para))

    for sent in event_sentences:
        s_low = sent.lower()
        if "in open view" in s_low and "blocked" in s_low:
            _raise_prose_check_error(
                "c_fidelity_contradictory_occlusion",
                f"Render check (c) failed: contradictory visibility ('in open view' and 'blocked') in sentence: {sent!r}",
                failing_sentence=sent,
                failure_kind="false",
            )

    matched_sentence_indices: list[int] = []
    search_start = 0
    for ev_idx, ev in enumerate(world.events):
        prev_ev = world.events[ev_idx - 1] if ev_idx > 0 else None
        next_ev = world.events[ev_idx + 1] if ev_idx + 1 < len(world.events) else None
        found_idx: int | None = None
        if (
            ev.kind == "enter"
            and prev_ev is not None
            and matched_sentence_indices
            and search_start == matched_sentence_indices[-1] + 1
        ):
            s_prev = matched_sentence_indices[-1]
            # Meaning of the sequence: when the writer gives the arrival its own sentence right after
            # the leave sentence, that sentence is the enter (a folded leave sentence then counts once,
            # for the leave). Otherwise a folded leave-and-enter sentence counts for both events, and
            # the next event is searched from the sentence after it. `_sentence_matches_event` refuses
            # an enter for any sentence whose action is not an arrival, so a move, see, say or message
            # sentence in the arrival room is never taken here.
            if search_start < len(event_sentences) and _sentence_matches_event(
                event_sentences[search_start],
                ev,
                world.noise_threshold,
                world=world,
                prev_sentence=event_sentences[s_prev],
                prev_event=prev_ev,
                checker_profile=checker_profile,
            ):
                found_idx = search_start
            elif _sentence_matches_folded_leave_enter(
                event_sentences[s_prev],
                prev_ev,
                ev,
                world.noise_threshold,
                world=world,
                checker_profile=checker_profile,
            ):
                found_idx = s_prev
        if found_idx is None:
            for s_idx in range(search_start, len(event_sentences)):
                prev_sent = (
                    event_sentences[s_idx - 1]
                    if (
                        ev_idx > 0
                        and s_idx > 0
                        and matched_sentence_indices
                        and matched_sentence_indices[-1] == s_idx - 1
                    )
                    else None
                )
                next_sent = (
                    event_sentences[s_idx + 1]
                    if s_idx + 1 < len(event_sentences)
                    else None
                )
                if _sentence_matches_event(
                    event_sentences[s_idx],
                    ev,
                    world.noise_threshold,
                    world=world,
                    prev_sentence=prev_sent,
                    prev_event=prev_ev,
                    next_sentence=next_sent,
                    next_event=next_ev,
                    checker_profile=checker_profile,
                ) and not (
                    ev.kind == "leave"
                    and ev_idx + 1 < len(world.events)
                    and world.events[ev_idx + 1].kind == "enter"
                    and world.events[ev_idx + 1].actor == ev.actor
                    and (
                        (
                            s_idx > search_start
                            and s_idx - 1 not in matched_sentence_indices
                            and ev.actor.lower() in event_sentences[s_idx - 1].lower()
                            and _sentence_matches_folded_leave_enter(
                                event_sentences[s_idx],
                                ev,
                                world.events[ev_idx + 1],
                                world.noise_threshold,
                                world=world,
                                checker_profile=checker_profile,
                            )
                        )
                        or (
                            any(
                                i not in matched_sentence_indices
                                and _sentence_matches_event(
                                    event_sentences[i],
                                    ev,
                                    world.noise_threshold,
                                    world=world,
                                    checker_profile=checker_profile,
                                )
                                and not _sentence_matches_folded_leave_enter(
                                    event_sentences[i],
                                    ev,
                                    world.events[ev_idx + 1],
                                    world.noise_threshold,
                                    world=world,
                                    checker_profile=checker_profile,
                                )
                                for i in range(0, search_start)
                            )
                            and _sentence_matches_folded_leave_enter(
                                event_sentences[s_idx],
                                ev,
                                world.events[ev_idx + 1],
                                world.noise_threshold,
                                world=world,
                                checker_profile=checker_profile,
                            )
                        )
                    )
                ):
                    found_idx = s_idx
                    break
        if found_idx is None:
            # Check if the event appears out of order earlier in event_sentences
            earlier_idx = next(
                (
                    i
                    for i in range(0, search_start)
                    if i not in matched_sentence_indices
                    and _sentence_matches_event(
                        event_sentences[i],
                        ev,
                        world.noise_threshold,
                        world=world,
                        checker_profile=checker_profile,
                    )
                ),
                None,
            )
            if earlier_idx is not None:
                cand_sent = event_sentences[earlier_idx]
                _raise_prose_check_error(
                    "c_fidelity_event_order",
                    f"Render check (c) failed: event #{ev_idx + 1} ({ev.kind} by {ev.actor} in {ev.room}) is out of relative chronological order (candidate sentence: {cand_sent!r}).",
                    failing_sentence=cand_sent,
                    event_index=ev_idx + 1,
                    event_kind=ev.kind,
                    failure_kind="altered",
                    event_variant=_event_variant(ev),
                    rule_id="c_fidelity_event_order",
                )
                matched_sentence_indices.append(earlier_idx)
                continue
            cand_sent = (
                event_sentences[search_start]
                if search_start < len(event_sentences)
                else "no candidate sentence"
            )
            # Deliberate attribution change (2026-11-02): fault attribution changed, verdicts did not.
            # When `event_sentences[search_start]` does not match `ev`, check not only whether it matches
            # `world.events[ev_idx + 1]` in accepted form (`_sentence_matches_event`), but also whether
            # `_event_content_present` ties its content to `world.events[ev_idx + 1]` and not to `ev`.
            # That marks `ev` as `absent` (`c_fidelity_missing_event`) and preserves `event_sentences[search_start]`
            # for `ev_idx + 1` so a misshapen sentence's fault (`form_not_accepted`) is attributed to the right event.
            next_ev_matches_search_start = (
                search_start < len(event_sentences)
                and ev_idx + 1 < len(world.events)
                and (
                    _sentence_matches_event(
                        event_sentences[search_start],
                        world.events[ev_idx + 1],
                        world.noise_threshold,
                        world=world,
                        checker_profile=checker_profile,
                    )
                    or (
                        not _event_content_present(
                            event_sentences[search_start],
                            ev,
                            world,
                            checker_profile,
                        )
                        and _event_content_present(
                            event_sentences[search_start],
                            world.events[ev_idx + 1],
                            world,
                            checker_profile,
                        )
                    )
                )
            )
            missing_ev_kind = (
                "absent"
                if cand_sent == "no candidate sentence" or next_ev_matches_search_start
                else "altered"
            )
            ev_rule_id = (
                "c_fidelity_missing_event"
                if missing_ev_kind == "absent"
                else _sentence_rejection_rule_id(
                    cand_sent,
                    ev,
                    world.noise_threshold,
                    world=world,
                    checker_profile=checker_profile,
                )
            )
            _raise_prose_check_error(
                "c_fidelity_missing_event",
                f"Render check (c) failed: missing or altered event #{ev_idx + 1} (step={ev.step}, kind={ev.kind}, actor={ev.actor}, room={ev.room}, target={ev.target_object!r}, from={ev.from_location!r}, to={ev.to_location!r}; candidate sentence: {cand_sent!r}).",
                failing_sentence=cand_sent,
                event_index=ev_idx + 1,
                event_kind=ev.kind,
                failure_kind=missing_ev_kind,
                event_variant=_event_variant(ev),
                rule_id=ev_rule_id,
            )
            if missing_ev_kind == "altered" and search_start < len(event_sentences):
                matched_sentence_indices.append(search_start)
                search_start += 1
            continue
        matched_sentence_indices.append(found_idx)
        search_start = found_idx + 1

    unmatched = [
        event_sentences[i]
        for i in range(len(event_sentences))
        if i not in set(matched_sentence_indices)
    ]
    if unmatched:
        cand_sent = unmatched[0]
        _raise_prose_check_error(
            "c_fidelity_unlogged_event",
            f"Render check (c) failed: prose asserts {len(unmatched)} unlogged event sentence(s) not in world.events (candidate sentence: {cand_sent!r}).",
            failing_sentence=cand_sent,
        )


_GOAL_TOKEN_RE = re.compile(r"\[\[GOAL:([^\[\]]*)\]\]")
_GOAL_TOKEN_WITH_OPTIONAL_PUNCT_RE = re.compile(r"\[\[GOAL:([^\[\]]*)\]\]([.!?])?")


@dataclass(frozen=True)
class GoalSpliceResult:
    """Expanded prose and per-agent goal_source ('token' or 'model_text') produced in splice mode."""

    expanded_prose: str
    goal_source: dict[str, str]


def _token_is_standalone_sentence_in_setup(setup_para: str, token_str: str) -> bool:
    """Return True if `token_str` (with optional single trailing '.', '!' or '?') is its own sentence in `setup_para`."""
    idx = setup_para.find(token_str)
    if idx < 0:
        return True
    raw_before = setup_para[:idx]
    if raw_before and not raw_before[-1].isspace():
        return False
    before = raw_before.rstrip()
    if before:
        if before.endswith(GOAL_TOKEN_SUFFIX):
            pass
        elif before[-1] in ('"', "'", "”", "’") and len(before) >= 2 and before[-2] in (".", "!", "?"):
            pass
        elif before[-1] not in (".", "!", "?"):
            return False
    after_idx = idx + len(token_str)
    if after_idx < len(setup_para) and setup_para[after_idx] in (".", "!", "?"):
        after_idx += 1
    after = setup_para[after_idx:]
    if after:
        if not after[0].isspace():
            return False
        after_stripped = after.lstrip()
        if after_stripped:
            if after_stripped.startswith(GOAL_TOKEN_PREFIX):
                return True
            first_ch = after_stripped[0]
            if first_ch in ('"', "'", "“", "‘", "(") and len(after_stripped) >= 2:
                first_ch = after_stripped[1]
            if not first_ch.isupper():
                return False
    return True


def _replace_single_goal_token_with_sentence(text: str, token_str: str, goal_sent: str) -> str:
    """Replace the first occurrence of `token_str` (absorbing at most one trailing '.', '!' or '?') with `goal_sent`."""
    pat = re.compile(re.escape(token_str) + r"[.!?]?")
    return pat.sub(goal_sent, text, count=1)


def splice_goal_tokens(prose: str, world: World) -> GoalSpliceResult:
    """Validate and expand `[[GOAL:<agent>]]` placeholder tokens in `prose` before running the prose checker.

    - Each valid `[[GOAL:<agent>]]` in the setup paragraph (with optional trailing '.', '!' or '?') is expanded
      to `<goal_text>.` (exactly one sentence-final period).
    - A token in the middle of a sentence (not its own sentence) raises/records `c_fidelity_goal` (`altered`)
      with `event_variant='goal_token_mid_sentence'`.
    - Missing token, duplicated token, unknown-agent token, or token outside the setup paragraph raises/records
      `c_fidelity_goal` (`absent` or `false` as fits) with `goal_mode='splice'` and a token-specific `event_variant`.
    - If the model wrote `goal_text` itself instead of a token, records `goal_source[agent] = 'model_text'`.
    """
    norm_prose = normalize_prose_line_endings(prose)
    paragraphs = [p.strip() for p in norm_prose.split("\n\n") if p.strip()]
    setup_para = paragraphs[0] if paragraphs else norm_prose
    other_paras = "\n\n".join(paragraphs[1:]) if len(paragraphs) > 1 else ""

    for m_other in _GOAL_TOKEN_RE.finditer(other_paras):
        tok_raw = m_other.group(0)
        cand_sent = _find_sentence_with_substring(other_paras, tok_raw)
        _raise_prose_check_error(
            "c_fidelity_goal",
            f"Render check (c) failed: goal placeholder token {tok_raw!r} appears outside the setup paragraph (candidate sentence: {cand_sent!r}).",
            failing_sentence=cand_sent,
            failure_kind="false",
            event_variant="goal_token_outside_setup",
            goal_mode="splice",
        )

    for m_setup in _GOAL_TOKEN_RE.finditer(setup_para):
        tok_raw = m_setup.group(0)
        tok_agent = m_setup.group(1).strip()
        if tok_agent not in world.agents:
            cand_sent = _find_sentence_with_substring(setup_para, tok_raw)
            _raise_prose_check_error(
                "c_fidelity_goal",
                f"Render check (c) failed: goal placeholder token {tok_raw!r} names unknown agent {tok_agent!r} (candidate sentence: {cand_sent!r}).",
                failing_sentence=cand_sent,
                failure_kind="false",
                event_variant="goal_token_unknown_agent",
                goal_mode="splice",
            )

    goal_source: dict[str, str] = {}
    expanded_setup = setup_para
    collecting_all = _ACTIVE_FAULT_COLLECTOR.get() is not None

    for ag in world.agents:
        token_str = format_goal_placeholder_token(ag)
        goal_text = world.goals[ag].goal_text
        goal_sent = f"{goal_text}."
        tok_count = setup_para.count(token_str)
        text_count = setup_para.lower().count(goal_text.lower())

        if tok_count > 1:
            cand_sent = _find_sentence_with_substring(setup_para, token_str)
            _raise_prose_check_error(
                "c_fidelity_goal",
                f"Render check (c) failed: duplicate goal placeholder token {token_str!r} for agent '{ag}' in setup prose (found {tok_count}; candidate sentence: {cand_sent!r}).",
                failing_sentence=cand_sent,
                failure_kind="false",
                event_variant="goal_token_duplicate",
                goal_mode="splice",
            )
            goal_source[ag] = "token"
            expanded_setup = _replace_single_goal_token_with_sentence(expanded_setup, token_str, goal_sent)
            expanded_setup = re.sub(re.escape(token_str) + r"[.!?]?", "", expanded_setup)
        elif tok_count == 1 and text_count >= 1:
            cand_sent = _find_sentence_with_substring(setup_para, token_str)
            _raise_prose_check_error(
                "c_fidelity_goal",
                f"Render check (c) failed: both goal placeholder token {token_str!r} and goal text for agent '{ag}' appear in setup prose (candidate sentence: {cand_sent!r}).",
                failing_sentence=cand_sent,
                failure_kind="false",
                event_variant="goal_token_duplicate",
                goal_mode="splice",
            )
            goal_source[ag] = "token"
            expanded_setup = re.sub(re.escape(token_str) + r"[.!?]?", "", expanded_setup)
        elif tok_count == 0 and text_count > 1:
            cand_sent = _find_sentence_with_substring(setup_para, goal_text)
            _raise_prose_check_error(
                "c_fidelity_goal",
                f"Render check (c) failed: duplicate goal statement for agent '{ag}' in setup prose (found {text_count}; candidate sentence: {cand_sent!r}).",
                failing_sentence=cand_sent,
                failure_kind="false",
                goal_mode="splice",
            )
            goal_source[ag] = "model_text"
        elif tok_count == 0 and text_count == 0:
            cand_sent = _find_sentence_with_substring(setup_para, ag)
            _raise_prose_check_error(
                "c_fidelity_goal",
                f"Render check (c) failed: goal placeholder token {token_str!r} for agent '{ag}' missing from setup prose (candidate sentence: {cand_sent!r}).",
                failing_sentence=cand_sent,
                failure_kind="absent",
                goal_mode="splice",
            )
            goal_source[ag] = "token"
            if collecting_all:
                expanded_setup = f"{expanded_setup} {goal_sent}".strip()
        elif tok_count == 1 and text_count == 0:
            if not _token_is_standalone_sentence_in_setup(setup_para, token_str):
                cand_sent = _find_sentence_with_substring(setup_para, token_str)
                _raise_prose_check_error(
                    "c_fidelity_goal",
                    f"Render check (c) failed: goal placeholder token {token_str!r} for agent '{ag}' must be its own standalone sentence in setup (candidate sentence: {cand_sent!r}).",
                    failing_sentence=cand_sent,
                    failure_kind="altered",
                    event_variant="goal_token_mid_sentence",
                    goal_mode="splice",
                )
            goal_source[ag] = "token"
            expanded_setup = _replace_single_goal_token_with_sentence(expanded_setup, token_str, goal_sent)
        else:
            goal_source[ag] = "model_text"

    if collecting_all:
        expanded_setup = _GOAL_TOKEN_WITH_OPTIONAL_PUNCT_RE.sub("", expanded_setup)
        other_paras = _GOAL_TOKEN_WITH_OPTIONAL_PUNCT_RE.sub("", other_paras)

    if len(paragraphs) > 1:
        expanded_prose = f"{expanded_setup}\n\n{other_paras}"
    else:
        expanded_prose = expanded_setup
    return GoalSpliceResult(expanded_prose=expanded_prose, goal_source=goal_source)


def collect_prose_faults(
    prose: str,
    world: World | None = None,
    focal_agent: str | None = None,
    *,
    goal_mode: str = DEFAULT_GOAL_MODE,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> tuple[ProseFaultRecord, ...]:
    """Run all prose checks (a)-(d) in collect-all mode and return every `ProseFaultRecord` (with no text).

    Note (2026-11-02): In `check_prose_render_fidelity`, fault attribution changed (`next_ev_matches_search_start` preserves a candidate
    sentence whose `_event_content_present` matches `ev_idx + 1` and not `ev`; in re-attributed scenes the first fault's `failure_kind` goes
    from `"altered"` to `"absent"`, so the retry repair line changes from `"ensure event k is written ..."` to `"add one sentence for event k ..."`).
    Attempt-0 verdicts are unchanged, except that a sentence containing a `SAY_n`, `MOVE_n` or `SEE_n` token is now rejected (`_sentence_matches_event`, render.py:3936), as intended by the card; bracket role labels were already rejected at the base, by `check_prose_no_markers`.
    """
    if goal_mode not in VALID_GOAL_MODES:
        raise ValueError(f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {goal_mode!r}")
    if checker_profile not in VALID_CHECKER_PROFILES:
        raise ValueError(
            f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
        )
    collector: list[ProseFaultRecord] = []
    token = _ACTIVE_FAULT_COLLECTOR.set(collector)
    try:
        checked_prose = prose
        if goal_mode == "splice" and world is not None:
            checked_prose = splice_goal_tokens(prose, world).expanded_prose
        check_prose_banned_adverbs(checked_prose)
        check_prose_no_markers(checked_prose)
        if world is not None:
            check_prose_rule_and_hearing_threshold(checked_prose, world)
            check_prose_render_fidelity(
                checked_prose,
                world,
                focal_agent=focal_agent,
                checker_profile=checker_profile,
            )
    finally:
        _ACTIVE_FAULT_COLLECTOR.reset(token)
    return tuple(collector)


def check_rendered_prose(
    prose: str,
    world: World | None = None,
    focal_agent: str | None = None,
    *,
    collect_all: bool = False,
    goal_mode: str = DEFAULT_GOAL_MODE,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> tuple[Any, ...]:
    """Run all prose checks (a)-(d) on `prose`.

    When `collect_all=False` (default), raises `RenderCheckError` on the first violation and returns `()` on pass.
    When `collect_all=True`, runs in collect-all mode without raising and returns `tuple[ProseFaultRecord, ...]`.
    """
    if goal_mode not in VALID_GOAL_MODES:
        raise ValueError(f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {goal_mode!r}")
    if checker_profile not in VALID_CHECKER_PROFILES:
        raise ValueError(
            f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
        )
    if collect_all:
        return collect_prose_faults(
            prose,
            world,
            focal_agent=focal_agent,
            goal_mode=goal_mode,
            checker_profile=checker_profile,
        )
    checked_prose = prose
    if goal_mode == "splice" and world is not None:
        checked_prose = splice_goal_tokens(prose, world).expanded_prose
    check_prose_banned_adverbs(checked_prose)
    check_prose_no_markers(checked_prose)
    if world is not None:
        check_prose_rule_and_hearing_threshold(checked_prose, world)
        check_prose_render_fidelity(
            checked_prose,
            world,
            focal_agent=focal_agent,
            checker_profile=checker_profile,
        )
    return ()


SHAPE_PLAN_ASSIGNED_KINDS: tuple[str, ...] = ("move", "see", "say")
SHAPE_PLAN_FORMS_BY_KIND: dict[str, tuple[str, ...]] = {
    "move": ("MOVE_1", "MOVE_2", "MOVE_3", "MOVE_4"),
    "see": ("SEE_1", "SEE_2", "SEE_3", "SEE_4", "SEE_5"),
    "say": ("SAY_1", "SAY_2", "SAY_3", "SAY_4", "SAY_5"),
}
SHAPE_PLAN_ALL_ASSIGNED_FORMS: tuple[str, ...] = (
    "MOVE_1",
    "MOVE_2",
    "MOVE_3",
    "MOVE_4",
    "SEE_1",
    "SEE_2",
    "SEE_3",
    "SEE_4",
    "SEE_5",
    "SAY_1",
    "SAY_2",
    "SAY_3",
    "SAY_4",
    "SAY_5",
)


def match_rendering_event_forms(
    prose: str,
    world: World,
    *,
    focal_agent: str | None = None,
    goal_mode: str = DEFAULT_GOAL_MODE,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
    return_sentence_count: bool = False,
) -> list[dict[str, object]] | tuple[list[dict[str, object]], int]:
    """Run the sequential event-order matching pass over `prose` for `world` and return per-event realized form outcomes (no text)."""
    _ = focal_agent
    if goal_mode not in VALID_GOAL_MODES:
        raise ValueError(f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {goal_mode!r}")
    if checker_profile not in VALID_CHECKER_PROFILES:
        raise ValueError(
            f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
        )
    checked_prose = prose
    if goal_mode == "splice":
        try:
            checked_prose = splice_goal_tokens(prose, world).expanded_prose
        except RenderCheckError:
            checked_prose = _GOAL_TOKEN_WITH_OPTIONAL_PUNCT_RE.sub("", prose)
    norm_prose = normalize_prose_line_endings(checked_prose)
    paragraphs = [p.strip() for p in norm_prose.split("\n\n") if p.strip()]
    event_sentences: list[str] = []
    if len(paragraphs) >= 2:
        for ev_para in paragraphs[1:]:
            event_sentences.extend(_split_prose_sentences(ev_para))
    event_sentence_count = len(event_sentences)

    n_events = len(world.events)
    if n_events == 0:
        if return_sentence_count:
            return [], event_sentence_count
        return []

    matched_sentence_indices: list[int] = []
    search_start = 0
    results: list[dict[str, object]] = []

    for ev_idx, ev in enumerate(world.events):
        prev_ev = world.events[ev_idx - 1] if ev_idx > 0 else None
        next_ev = world.events[ev_idx + 1] if ev_idx + 1 < n_events else None
        tercile_idx = min(2, (ev_idx * 3) // max(1, n_events))
        tercile_label = f"T{tercile_idx + 1}"
        variant = event_shape_plan_variant(ev, world)

        found_idx: int | None = None
        realized_form_id: str | None = None

        if (
            ev.kind == "enter"
            and prev_ev is not None
            and matched_sentence_indices
            and search_start == matched_sentence_indices[-1] + 1
        ):
            s_prev = matched_sentence_indices[-1]
            if search_start < len(event_sentences):
                cand_fid = matched_event_form_id(
                    event_sentences[search_start],
                    ev,
                    world.noise_threshold,
                    world=world,
                    prev_sentence=event_sentences[s_prev],
                    prev_event=prev_ev,
                    checker_profile=checker_profile,
                )
                if cand_fid is not None:
                    found_idx = search_start
                    realized_form_id = cand_fid
            if found_idx is None and _sentence_matches_folded_leave_enter(
                event_sentences[s_prev],
                prev_ev,
                ev,
                world.noise_threshold,
                world=world,
                checker_profile=checker_profile,
            ):
                found_idx = s_prev
                realized_form_id = "ENTER_0"

        if found_idx is None:
            for s_idx in range(search_start, len(event_sentences)):
                prev_sent = (
                    event_sentences[s_idx - 1]
                    if (
                        ev_idx > 0
                        and s_idx > 0
                        and matched_sentence_indices
                        and matched_sentence_indices[-1] == s_idx - 1
                    )
                    else None
                )
                next_sent = (
                    event_sentences[s_idx + 1]
                    if s_idx + 1 < len(event_sentences)
                    else None
                )
                cand_fid = matched_event_form_id(
                    event_sentences[s_idx],
                    ev,
                    world.noise_threshold,
                    world=world,
                    prev_sentence=prev_sent,
                    prev_event=prev_ev,
                    next_sentence=next_sent,
                    next_event=next_ev,
                    checker_profile=checker_profile,
                )
                if cand_fid is not None and not (
                    ev.kind == "leave"
                    and ev_idx + 1 < n_events
                    and world.events[ev_idx + 1].kind == "enter"
                    and world.events[ev_idx + 1].actor == ev.actor
                    and (
                        (
                            s_idx > search_start
                            and s_idx - 1 not in matched_sentence_indices
                            and ev.actor.lower() in event_sentences[s_idx - 1].lower()
                            and _sentence_matches_folded_leave_enter(
                                event_sentences[s_idx],
                                ev,
                                world.events[ev_idx + 1],
                                world.noise_threshold,
                                world=world,
                                checker_profile=checker_profile,
                            )
                        )
                        or (
                            any(
                                i not in matched_sentence_indices
                                and _sentence_matches_event(
                                    event_sentences[i],
                                    ev,
                                    world.noise_threshold,
                                    world=world,
                                    checker_profile=checker_profile,
                                )
                                and not _sentence_matches_folded_leave_enter(
                                    event_sentences[i],
                                    ev,
                                    world.events[ev_idx + 1],
                                    world.noise_threshold,
                                    world=world,
                                    checker_profile=checker_profile,
                                )
                                for i in range(0, search_start)
                            )
                            and _sentence_matches_folded_leave_enter(
                                event_sentences[s_idx],
                                ev,
                                world.events[ev_idx + 1],
                                world.noise_threshold,
                                world=world,
                                checker_profile=checker_profile,
                            )
                        )
                    )
                ):
                    found_idx = s_idx
                    realized_form_id = cand_fid
                    break

        if found_idx is None:
            earlier_idx = next(
                (
                    i
                    for i in range(0, search_start)
                    if i not in matched_sentence_indices
                    and _sentence_matches_event(
                        event_sentences[i],
                        ev,
                        world.noise_threshold,
                        world=world,
                        checker_profile=checker_profile,
                    )
                ),
                None,
            )
            if earlier_idx is not None:
                matched_sentence_indices.append(earlier_idx)
                results.append(
                    {
                        "scenario_id": world.scenario_id,
                        "event_index": ev_idx + 1,
                        "kind": ev.kind,
                        "variant": variant,
                        "position_tercile": tercile_label,
                        "position_tercile_index": tercile_idx,
                        "realized_form_id": None,
                        "outcome": "other_fault",
                        "rule_id": "c_fidelity_event_order",
                        "sentence_index": earlier_idx,
                    }
                )
                continue

            cand_sent = (
                event_sentences[search_start]
                if search_start < len(event_sentences)
                else "no candidate sentence"
            )
            next_ev_matches_search_start = (
                search_start < len(event_sentences)
                and ev_idx + 1 < n_events
                and (
                    _sentence_matches_event(
                        event_sentences[search_start],
                        world.events[ev_idx + 1],
                        world.noise_threshold,
                        world=world,
                        checker_profile=checker_profile,
                    )
                    or (
                        not _event_content_present(
                            event_sentences[search_start],
                            ev,
                            world,
                            checker_profile,
                        )
                        and _event_content_present(
                            event_sentences[search_start],
                            world.events[ev_idx + 1],
                            world,
                            checker_profile,
                        )
                    )
                )
            )
            missing_ev_kind = (
                "absent"
                if cand_sent == "no candidate sentence" or next_ev_matches_search_start
                else "altered"
            )
            if missing_ev_kind == "absent":
                if cand_sent == "no candidate sentence" and _has_tag_echo(prose):
                    ev_rule_id = "tag_echo"
                else:
                    ev_rule_id = "c_fidelity_missing_event"
            else:
                ev_rule_id = _sentence_rejection_rule_id(
                    cand_sent,
                    ev,
                    world.noise_threshold,
                    world=world,
                    checker_profile=checker_profile,
                )
            consumed_sentence_idx: int | None = None
            if missing_ev_kind == "altered" and search_start < len(event_sentences):
                consumed_sentence_idx = search_start
                matched_sentence_indices.append(search_start)
                search_start += 1

            if ev_rule_id == "tag_echo":
                outcome_bucket = "tag_echo"
            elif ev_rule_id == "form_not_accepted":
                outcome_bucket = "form_not_accepted"
            else:
                outcome_bucket = "other_fault"
            results.append(
                {
                    "scenario_id": world.scenario_id,
                    "event_index": ev_idx + 1,
                    "kind": ev.kind,
                    "variant": variant,
                    "position_tercile": tercile_label,
                    "position_tercile_index": tercile_idx,
                    "realized_form_id": None,
                    "outcome": outcome_bucket,
                    "rule_id": ev_rule_id,
                    "sentence_index": consumed_sentence_idx,
                }
            )
            continue

        matched_sentence_indices.append(found_idx)
        search_start = found_idx + 1
        assert realized_form_id is not None
        results.append(
            {
                "scenario_id": world.scenario_id,
                "event_index": ev_idx + 1,
                "kind": ev.kind,
                "variant": variant,
                "position_tercile": tercile_label,
                "position_tercile_index": tercile_idx,
                "realized_form_id": realized_form_id,
                "outcome": realized_form_id,
                "rule_id": None,
                "sentence_index": found_idx,
            }
        )
    if return_sentence_count:
        return results, event_sentence_count
    return results


def compute_shape_plan_run_telemetry(
    worlds: Sequence[World],
    *,
    shape_plan: str = DEFAULT_SHAPE_PLAN,
    shape_plan_seed: int | None = None,
    plan_bundle: Mapping[str, Any] | None = None,
    attempt0_prose_by_rendering: Mapping[tuple[str, int], str] | None = None,
    final_prose_by_rendering: Mapping[tuple[str, int], str] | None = None,
    attempt0_passed_by_rendering: Mapping[tuple[str, int], bool] | None = None,
    final_passed_by_rendering: Mapping[tuple[str, int], bool] | None = None,
    goal_mode: str = DEFAULT_GOAL_MODE,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> dict[str, object]:
    """Compute Stage 4 shape-plan run telemetry (counts, ids, and rates only; zero prose text)."""
    if shape_plan not in VALID_SHAPE_PLANS:
        raise ValueError(
            f"shape_plan must be one of {sorted(VALID_SHAPE_PLANS)}, got {shape_plan!r}"
        )
    resolved_seed = (
        int(shape_plan_seed)
        if shape_plan_seed is not None
        else (int(worlds[0].seed) if worlds else 20261103)
    )
    if plan_bundle is None:
        plan_bundle = generate_shape_plan(worlds, seed=resolved_seed, block_size=SHAPE_PLAN_BLOCK_SIZE)

    plan_records: list[dict[str, object]] = [
        {
            "scenario_id": str(r["scenario_id"]),
            "event_index": int(r["event_index"]),
            "kind": str(r["kind"]),
            "variant": str(r["variant"]),
            "form_id": str(r["form_id"]),
        }
        for r in plan_bundle["plan_records"]  # type: ignore[index]
    ]
    plan_by_sid: Mapping[str, Sequence[Mapping[str, Any]]] = plan_bundle["plan_by_scenario_id"]  # type: ignore[assignment]

    a0_prose_map = dict(attempt0_prose_by_rendering or {})
    fin_prose_map = dict(final_prose_by_rendering if final_prose_by_rendering is not None else a0_prose_map)
    a0_pass_map = dict(attempt0_passed_by_rendering or {})
    fin_pass_map = dict(final_passed_by_rendering if final_passed_by_rendering is not None else a0_pass_map)

    # Compliance per kind and per position tercile at attempt 0
    comp_by_kind_counts: dict[str, Counter[str]] = {
        k: Counter() for k in SHAPE_PLAN_ASSIGNED_KINDS
    }
    comp_by_tercile_counts: dict[str, Counter[str]] = {
        t: Counter() for t in ("T1", "T2", "T3")
    }
    comp_by_kind_and_tercile_counts: dict[str, dict[str, Counter[str]]] = {
        k: {t: Counter() for t in ("T1", "T2", "T3")}
        for k in SHAPE_PLAN_ASSIGNED_KINDS
    }
    overall_comp_counts: Counter[str] = Counter()

    # Confusion matrix per kind at attempt 0: assigned × {realized form, form_not_accepted, other_fault, tag_echo}
    confusion_by_kind: dict[str, dict[str, dict[str, int]]] = {}
    for k, k_forms in SHAPE_PLAN_FORMS_BY_KIND.items():
        cols = (*k_forms, "form_not_accepted", "other_fault", "tag_echo")
        confusion_by_kind[k] = {
            af: {col: 0 for col in cols}
            for af in k_forms
        }

    def _empty_form_outcome_counts() -> dict[str, int]:
        return {
            "assigned": 0,
            "compliant": 0,
            "accepted_other_form": 0,
            "accepted_any_form": 0,
            "form_not_accepted": 0,
            "other_fault": 0,
            "tag_echo": 0,
            "rendering_passed": 0,
            "rendering_failed": 0,
        }

    first_attempt_by_form: dict[str, dict[str, int]] = {
        fid: _empty_form_outcome_counts() for fid in SHAPE_PLAN_ALL_ASSIGNED_FORMS
    }
    final_by_form: dict[str, dict[str, int]] = {
        fid: _empty_form_outcome_counts() for fid in SHAPE_PLAN_ALL_ASSIGNED_FORMS
    }

    for w in worlds:
        sid = w.scenario_id
        scen_plan = plan_by_sid.get(sid, ())
        for r_idx in (0, 1):
            key = (sid, r_idx)
            if key not in a0_prose_map and key not in fin_prose_map:
                continue
            focal_ag = w.agents[r_idx] if r_idx < len(w.agents) else w.agents[0]

            # Attempt 0 evaluation
            if key in a0_prose_map:
                a0_text = a0_prose_map[key]
                a0_ev_outcomes = match_rendering_event_forms(
                    a0_text,
                    w,
                    focal_agent=focal_ag,
                    goal_mode=goal_mode,
                    checker_profile=checker_profile,
                )
                if key in a0_pass_map:
                    a0_rend_passed = bool(a0_pass_map[key])
                else:
                    try:
                        check_rendered_prose(
                            a0_text,
                            w,
                            focal_agent=focal_ag,
                            goal_mode=goal_mode,
                            checker_profile=checker_profile,
                        )
                        a0_rend_passed = True
                    except RenderCheckError:
                        a0_rend_passed = False

                for p_rec, ev_out in zip(scen_plan, a0_ev_outcomes, strict=True):
                    v = str(p_rec["variant"])
                    if v not in SHAPE_PLAN_VARIANT_FORMS:
                        continue
                    k = str(p_rec["kind"])
                    assigned_fid = str(p_rec["form_id"])
                    terc = str(ev_out["position_tercile"])
                    realized_fid = ev_out["realized_form_id"]
                    outcome_col = str(ev_out["outcome"])

                    is_compliant = realized_fid == assigned_fid
                    is_accepted = realized_fid is not None

                    comp_by_kind_counts[k]["assigned"] += 1
                    comp_by_tercile_counts[terc]["assigned"] += 1
                    comp_by_kind_and_tercile_counts[k][terc]["assigned"] += 1
                    overall_comp_counts["assigned"] += 1
                    if is_compliant:
                        comp_by_kind_counts[k]["compliant"] += 1
                        comp_by_tercile_counts[terc]["compliant"] += 1
                        comp_by_kind_and_tercile_counts[k][terc]["compliant"] += 1
                        overall_comp_counts["compliant"] += 1
                    if is_accepted:
                        comp_by_kind_counts[k]["accepted_any_form"] += 1
                        comp_by_tercile_counts[terc]["accepted_any_form"] += 1
                        comp_by_kind_and_tercile_counts[k][terc]["accepted_any_form"] += 1
                        overall_comp_counts["accepted_any_form"] += 1

                    row_dict = confusion_by_kind[k][assigned_fid]
                    if outcome_col in row_dict:
                        row_dict[outcome_col] += 1
                    else:
                        row_dict["other_fault"] += 1

                    fa_entry = first_attempt_by_form[assigned_fid]
                    fa_entry["assigned"] += 1
                    if is_compliant:
                        fa_entry["compliant"] += 1
                        fa_entry["accepted_any_form"] += 1
                    elif is_accepted:
                        fa_entry["accepted_other_form"] += 1
                        fa_entry["accepted_any_form"] += 1
                    elif outcome_col == "form_not_accepted":
                        fa_entry["form_not_accepted"] += 1
                    elif outcome_col == "tag_echo":
                        fa_entry["tag_echo"] += 1
                    else:
                        fa_entry["other_fault"] += 1
                    if a0_rend_passed:
                        fa_entry["rendering_passed"] += 1
                    else:
                        fa_entry["rendering_failed"] += 1

            # Final attempt evaluation
            if key in fin_prose_map:
                fin_text = fin_prose_map[key]
                fin_ev_outcomes = match_rendering_event_forms(
                    fin_text,
                    w,
                    focal_agent=focal_ag,
                    goal_mode=goal_mode,
                    checker_profile=checker_profile,
                )
                if key in fin_pass_map:
                    fin_rend_passed = bool(fin_pass_map[key])
                else:
                    try:
                        check_rendered_prose(
                            fin_text,
                            w,
                            focal_agent=focal_ag,
                            goal_mode=goal_mode,
                            checker_profile=checker_profile,
                        )
                        fin_rend_passed = True
                    except RenderCheckError:
                        fin_rend_passed = False

                for p_rec, ev_out in zip(scen_plan, fin_ev_outcomes, strict=True):
                    v = str(p_rec["variant"])
                    if v not in SHAPE_PLAN_VARIANT_FORMS:
                        continue
                    assigned_fid = str(p_rec["form_id"])
                    realized_fid = ev_out["realized_form_id"]
                    outcome_col = str(ev_out["outcome"])
                    is_compliant = realized_fid == assigned_fid
                    is_accepted = realized_fid is not None

                    fn_entry = final_by_form[assigned_fid]
                    fn_entry["assigned"] += 1
                    if is_compliant:
                        fn_entry["compliant"] += 1
                        fn_entry["accepted_any_form"] += 1
                    elif is_accepted:
                        fn_entry["accepted_other_form"] += 1
                        fn_entry["accepted_any_form"] += 1
                    elif outcome_col == "form_not_accepted":
                        fn_entry["form_not_accepted"] += 1
                    elif outcome_col == "tag_echo":
                        fn_entry["tag_echo"] += 1
                    else:
                        fn_entry["other_fault"] += 1
                    if fin_rend_passed:
                        fn_entry["rendering_passed"] += 1
                    else:
                        fn_entry["rendering_failed"] += 1

    def _format_comp_entry(cnt: Counter[str]) -> dict[str, int | float]:
        tot = int(cnt.get("assigned", 0))
        comp = int(cnt.get("compliant", 0))
        acc = int(cnt.get("accepted_any_form", 0))
        return {
            "assigned": tot,
            "compliant": comp,
            "accepted_any_form": acc,
            "compliance_rate": round(comp / tot, 6) if tot > 0 else 0.0,
        }

    compliance_by_kind: dict[str, dict[str, int | float]] = {
        k: _format_comp_entry(comp_by_kind_counts[k])
        for k in SHAPE_PLAN_ASSIGNED_KINDS
    }
    compliance_by_kind["overall"] = _format_comp_entry(overall_comp_counts)

    compliance_by_tercile: dict[str, dict[str, int | float]] = {}
    for idx_t, t_key in enumerate(("T1", "T2", "T3"), start=1):
        entry_t = _format_comp_entry(comp_by_tercile_counts[t_key])
        compliance_by_tercile[t_key] = entry_t
        compliance_by_tercile[f"tercile_{idx_t}"] = dict(entry_t)

    compliance_by_kind_and_tercile: dict[str, dict[str, dict[str, int | float]]] = {
        k: {
            t_key: _format_comp_entry(comp_by_kind_and_tercile_counts[k][t_key])
            for t_key in ("T1", "T2", "T3")
        }
        for k in SHAPE_PLAN_ASSIGNED_KINDS
    }

    outcomes_by_assigned_form: dict[str, Any] = {
        "first_attempt": first_attempt_by_form,
        "final": final_by_form,
    }
    for fid in SHAPE_PLAN_ALL_ASSIGNED_FORMS:
        outcomes_by_assigned_form[fid] = {
            "first_attempt": dict(first_attempt_by_form[fid]),
            "final": dict(final_by_form[fid]),
        }

    return {
        "shape_plan": shape_plan,
        "baseline_only": shape_plan == "off",
        "shape_plan_seed": resolved_seed,
        "block_size": int(plan_bundle.get("block_size", SHAPE_PLAN_BLOCK_SIZE)),
        "block_sizes": list(
            plan_bundle.get(
                "block_sizes",
                [
                    len(worlds[b_start : b_start + SHAPE_PLAN_BLOCK_SIZE])
                    for b_start in range(0, len(worlds), SHAPE_PLAN_BLOCK_SIZE)
                ],
            )
        ),
        "design_choices": dict(SHAPE_PLAN_DESIGN_CHOICES),
        "block_balance_max_spread": dict(SHAPE_PLAN_DESIGN_CHOICES["block_balance_max_spread"]),
        "two_form_switch_rate_band": dict(SHAPE_PLAN_DESIGN_CHOICES["two_form_switch_rate_band"]),
        "plan_records": plan_records,
        "lag1_persistence_by_kind": dict(plan_bundle["lag1_persistence_by_kind"]),  # type: ignore[arg-type]
        "switch_rate_by_kind": dict(plan_bundle["switch_rate_by_kind"]),  # type: ignore[arg-type]
        "lag1_persistence_by_variant": dict(plan_bundle["lag1_persistence_by_variant"]),  # type: ignore[arg-type]
        "switch_rate_by_variant": dict(plan_bundle["switch_rate_by_variant"]),  # type: ignore[arg-type]
        "two_form_switch_rate": float(plan_bundle["two_form_switch_rate"]),  # type: ignore[arg-type]
        "attempt0_compliance_by_kind": compliance_by_kind,
        "compliance_by_kind": compliance_by_kind,
        "attempt0_compliance_by_position_tercile": compliance_by_tercile,
        "compliance_by_position_tercile": compliance_by_tercile,
        "attempt0_compliance_by_kind_and_tercile": compliance_by_kind_and_tercile,
        "confusion_matrix_by_kind": confusion_by_kind,
        "outcomes_by_assigned_form": outcomes_by_assigned_form,
    }


def _render_event_sentence(event: Event, focal_agent: str, noise_threshold: int) -> str:
    """Render a single `Event` in third-person prose focalized on `focal_agent` without step numbers or markers."""
    prefix = (
        f"From {focal_agent}'s station"
        if event.actor == focal_agent
        else "Next"
    )

    if event.kind == "enter":
        return f"{prefix}, {event.actor} walked through the doorway from the {event.from_location} into the {event.room}."

    if event.kind == "leave":
        return f"{prefix}, {event.actor} exited the {event.room} heading toward the {event.to_location}."

    if event.kind == "move":
        if is_station_transition_event(event):
            # Card ue: the actor changes station; the occluder does not move. Same forms as the prompt clause.
            behind, around = STATION_MOVE_DIRECTION_WORDS
            direction_prep = behind if event.to_location == FAR_SIDE_ALCOVE_STATION else f"back {around}"
            return (
                f"{prefix}, in the {event.room}, {event.actor} {STATION_MOVE_VERB} from the {event.from_location} "
                f"{direction_prep} the {event.target_object} to the {event.to_location}."
            )
        occ_clause = (
            f" behind the {event.occluder}, which blocked the line of sight for other occupants in the {event.room}"
            if event.occluded and event.occluder
            else f" in open view at the {CONTAINER_BAY_STATION}"
            if event.from_location != "latch position A"
            else " in open view"
        )
        return (
            f"{prefix}, in the {event.room}, {event.actor} moved the {event.target_object} "
            f"from the {event.from_location} to the {event.to_location}{occ_clause}."
        )

    if event.kind == "see":
        if event.occluded and event.occluder:
            # Card ue: the actor looked and could not see; the blocked clause is per actor (possessive), and the
            # target is named once so container mention parity holds.
            return (
                f"{prefix}, in the {event.room}, from the {FAR_SIDE_ALCOVE_STATION} behind the {event.occluder}, "
                f"{event.actor} looked toward the {event.target_object}, "
                f"but the {event.occluder} {OCCLUDED_SEE_BLOCKED_PHRASES[0]} {event.actor}'s "
                f"{OCCLUDED_SEE_SIGHT_NOUNS[2]}."
            )
        loc_clause = (
            f" at the {event.to_location}"
            if event.to_location
            and event.to_location not in (event.room, CONTAINER_BAY_STATION, FAR_SIDE_ALCOVE_STATION)
            else f" in the {event.to_location}"
            if event.to_location in (CONTAINER_BAY_STATION, FAR_SIDE_ALCOVE_STATION)
            else ""
        )
        return (
            f"{prefix}, in the {event.room}, {event.actor} observed the {event.target_object}"
            f"{loc_clause} in open view."
        )

    if event.kind == "say":
        noise_desc = (
            f"at {event.noise_level} dB (at or above the {noise_threshold} dB doorway threshold, audible in the room and doorway-adjacent rooms)"
            if event.noise_level >= noise_threshold
            else f"at {event.noise_level} dB (below the {noise_threshold} dB doorway threshold, so quieter speech stayed in the {event.room} and adjacent rooms could not hear)"
        )
        return (
            f"{prefix}, in the {event.room} {noise_desc}, {event.actor} said: \"{event.utterance}\""
        )

    if event.kind == "message":
        return (
            f"{prefix}, from the {event.room}, {event.actor} sent a direct text message to {event.recipient}: "
            f"\"{event.utterance}\""
        )

    raise ValueError(f"Unknown event kind: {event.kind}")


def render_world_template_goal_tokens(world: World, focal_agent: str) -> str:
    """Deterministically render `world` focalized on `focal_agent` with `[[GOAL:<agent>]]` placeholder tokens in setup."""
    if focal_agent not in world.agents:
        raise ValueError(f"focal_agent '{focal_agent}' must be one of {world.agents}")

    ordered_agents = (focal_agent,) + tuple(a for a in world.agents if a != focal_agent)

    doorway_strs = [f"the {a} connects to the {b}" for a, b in world.doorways]
    room_setup_strs: list[str] = []
    for r in world.rooms:
        c_pair = world.containers_by_room[r]
        fix = world.fixtures_by_room[r]
        occ = world.occluders_by_room[r]
        occ_art = indefinite_article(occ)
        room_setup_strs.append(
            f"the {r} contains the {c_pair[0]} and the {c_pair[1]} in the {CONTAINER_BAY_STATION} "
            f"and the {fix} in the {FAR_SIDE_ALCOVE_STATION} "
            f"(with {occ_art} {occ} standing between the {FAR_SIDE_ALCOVE_STATION} and the {CONTAINER_BAY_STATION} "
            f"that blocks an agent in the {FAR_SIDE_ALCOVE_STATION} from seeing events at or the contents of "
            f"the containers behind it, while an agent in the {CONTAINER_BAY_STATION} sees them in open view)"
        )

    agent_pos_strs = [
        f"{ag} starts in the {world.initial_agent_rooms[ag]}" for ag in ordered_agents
    ]
    goal_token_strs = [format_goal_placeholder_token(ag) for ag in ordered_agents]
    stake_strs = [s.description for s in world.stake_edges]

    setup_para = (
        f"Following {focal_agent} through the {world.domain_name.replace('_', ' ')}: "
        f"{'; '.join(room_setup_strs)}. "
        f"Doorways link the rooms as follows: {', '.join(doorway_strs)}, and the doorway hearing threshold is {world.noise_threshold} dB "
        f"(a say at or above {world.noise_threshold} dB carries one doorway; quieter speech stays in its room). "
        f"{BELIEF_PERSISTENCE_RULE} "
        f"At the start, {', '.join(agent_pos_strs)}. "
        f"Meanwhile, {', '.join(world.absent_parties)} "
        f"{'is' if len(world.absent_parties) == 1 else 'are'} absent off-site. "
        f"{' '.join(goal_token_strs)} "
        f"Stakes: {' '.join(stake_strs)}"
    )

    event_sentences = [
        _render_event_sentence(ev, focal_agent, world.noise_threshold)
        for ev in world.events
    ]
    events_para = " ".join(event_sentences)

    return f"{setup_para}\n\n{events_para}"


def render_world_template(world: World, focal_agent: str) -> str:
    """Deterministically render `world` in third-person prose focalized on `focal_agent`."""
    if focal_agent not in world.agents:
        raise ValueError(f"focal_agent '{focal_agent}' must be one of {world.agents}")

    ordered_agents = (focal_agent,) + tuple(a for a in world.agents if a != focal_agent)

    doorway_strs = [f"the {a} connects to the {b}" for a, b in world.doorways]
    room_setup_strs: list[str] = []
    for r in world.rooms:
        c_pair = world.containers_by_room[r]
        fix = world.fixtures_by_room[r]
        occ = world.occluders_by_room[r]
        occ_art = indefinite_article(occ)
        room_setup_strs.append(
            f"the {r} contains the {c_pair[0]} and the {c_pair[1]} in the {CONTAINER_BAY_STATION} "
            f"and the {fix} in the {FAR_SIDE_ALCOVE_STATION} "
            f"(with {occ_art} {occ} standing between the {FAR_SIDE_ALCOVE_STATION} and the {CONTAINER_BAY_STATION} "
            f"that blocks an agent in the {FAR_SIDE_ALCOVE_STATION} from seeing events at or the contents of "
            f"the containers behind it, while an agent in the {CONTAINER_BAY_STATION} sees them in open view)"
        )

    agent_pos_strs = [
        f"{ag} starts in the {world.initial_agent_rooms[ag]}" for ag in ordered_agents
    ]
    goal_strs = [world.goals[ag].goal_text for ag in ordered_agents]
    stake_strs = [s.description for s in world.stake_edges]

    setup_para = (
        f"Following {focal_agent} through the {world.domain_name.replace('_', ' ')}: "
        f"{'; '.join(room_setup_strs)}. "
        f"Doorways link the rooms as follows: {', '.join(doorway_strs)}, and the doorway hearing threshold is {world.noise_threshold} dB "
        f"(a say at or above {world.noise_threshold} dB carries one doorway; quieter speech stays in its room). "
        f"{BELIEF_PERSISTENCE_RULE} "
        f"At the start, {', '.join(agent_pos_strs)}. "
        f"Meanwhile, {', '.join(world.absent_parties)} "
        f"{'is' if len(world.absent_parties) == 1 else 'are'} absent off-site. "
        f"Stated goals: {'; '.join(goal_strs)}. "
        f"Stakes: {' '.join(stake_strs)}"
    )

    event_sentences = [
        _render_event_sentence(ev, focal_agent, world.noise_threshold)
        for ev in world.events
    ]
    events_para = " ".join(event_sentences)

    prose = f"{setup_para}\n\n{events_para}"
    check_rendered_prose(prose, world, focal_agent=focal_agent)
    return prose


def _reconstruct_event_from_prompt_entry(ev: Event, item: Mapping[str, Any]) -> Event:
    """Reconstruct a stored `Event` from a writer-prompt JSON event-log item (inverting `project_event_for_writer`)."""
    raw_kind = str(item["kind"])
    if raw_kind == STATION_CHANGE_EVENT_KIND:
        target_obj = (
            item.get("occluder")
            or item.get("passing_behind")
            or item.get("stationary_obstacle_passed")
        )
        from_loc = item.get("origin_station") or item.get("from_station") or item.get("from_location")
        to_loc = item.get("destination_station") or item.get("to_station") or item.get("to_location")
        return replace(
            ev,
            kind="move",
            actor=str(item["actor"]),
            room=str(item["room"]),
            target_object=target_obj,
            from_location=from_loc,
            to_location=to_loc,
            utterance=None,
            recipient=None,
            occluded=False,
            occluder=None,
            noise_level=int(item.get("noise_level", ev.noise_level)),
            is_bluff=False,
            stated_reason=None,
        )
    return replace(
        ev,
        kind=raw_kind,
        actor=str(item["actor"]),
        room=str(item["room"]),
        target_object=item.get("target_object"),
        from_location=item.get("from_location"),
        to_location=item.get("to_location"),
        utterance=item.get("utterance"),
        recipient=item.get("recipient"),
        occluded=bool(item.get("occluded", False)),
        occluder=item.get("occluder"),
        noise_level=int(item.get("noise_level", ev.noise_level)),
        is_bluff=bool(item.get("is_bluff", False)),
        stated_reason=item.get("stated_reason"),
    )


def _reconstruct_world_from_writer_prompt(world: World, prompt_str: str) -> World:
    """Reconstruct `World` from the JSON event log embedded in `prompt_str` to verify perspective-flip invariance."""
    marker = "Complete Event Log:\n"
    pos = prompt_str.find(marker)
    if pos < 0:
        return world
    raw_after = prompt_str[pos + len(marker) :]
    end_pos = raw_after.find("\n\nOUTPUT FORMAT:")
    json_block = raw_after[:end_pos] if end_pos >= 0 else raw_after
    parsed_list = json.loads(json_block)
    if len(parsed_list) != len(world.events):
        raise RenderCheckError(
            "Writer prompt event log is incomplete.",
            check_id="prompt_event_log_incomplete",
        )
    by_order: dict[int, dict[str, Any]] = {}
    for idx, item in enumerate(parsed_list, start=1):
        order_key = int(item.get("order_index", item.get("step", idx)))
        by_order[order_key] = item
    expected_indices = set(range(1, len(world.events) + 1))
    if set(by_order.keys()) != expected_indices:
        raise RenderCheckError(
            "Writer prompt event log is incomplete.",
            check_id="prompt_event_log_incomplete",
        )
    reconstructed_events = tuple(
        _reconstruct_event_from_prompt_entry(ev, by_order[idx])
        for idx, ev in enumerate(world.events, start=1)
    )
    reconstructed_unknowable = (
        world.unknowable_spec
        if reconstructed_events == world.events
        else replace(
            world.unknowable_spec,
            trace_a=reconstructed_events,
            trace_b=reconstructed_events,
        )
    )
    return replace(
        world,
        events=reconstructed_events,
        unknowable_spec=reconstructed_unknowable,
    )


class MockWriter:
    """CPU-only mock writer for `qwen3.6:35b` that refuses any real `/api/chat` call."""

    def __init__(
        self,
        custom_renderer: Callable[[World, str], str] | None = None,
        *,
        goal_mode: str = DEFAULT_GOAL_MODE,
        constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT,
        checker_profile: str = DEFAULT_CHECKER_PROFILE,
        accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
        shape_plan: str = DEFAULT_SHAPE_PLAN,
        shape_plan_seed: int | None = None,
    ) -> None:
        if goal_mode not in VALID_GOAL_MODES:
            raise ValueError(f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {goal_mode!r}")
        if constraint_layout not in VALID_CONSTRAINT_LAYOUTS:
            raise ValueError(
                f"constraint_layout must be one of {sorted(VALID_CONSTRAINT_LAYOUTS)}, got {constraint_layout!r}"
            )
        if checker_profile not in VALID_CHECKER_PROFILES:
            raise ValueError(
                f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
            )
        if accepted_forms_line not in VALID_ACCEPTED_FORMS_LINES:
            raise ValueError(
                f"accepted_forms_line must be one of {sorted(VALID_ACCEPTED_FORMS_LINES)}, got {accepted_forms_line!r}"
            )
        if shape_plan not in VALID_SHAPE_PLANS:
            raise ValueError(
                f"shape_plan must be one of {sorted(VALID_SHAPE_PLANS)}, got {shape_plan!r}"
            )
        self._custom_renderer = custom_renderer
        self._goal_mode = str(goal_mode)
        self._constraint_layout = str(constraint_layout)
        self._checker_profile = str(checker_profile)
        self._accepted_forms_line = str(accepted_forms_line)
        self._shape_plan = str(shape_plan)
        self._shape_plan_seed = int(shape_plan_seed) if shape_plan_seed is not None else None
        self._prompt_template = load_writer_prompt_template(
            goal_mode=self._goal_mode,
            constraint_layout=self._constraint_layout,
            accepted_forms_line=self._accepted_forms_line,
            shape_plan=self._shape_plan,
        )
        self._refusals: list[ProseRefusalRecord] = []

    @property
    def goal_mode(self) -> str:
        return self._goal_mode

    @property
    def constraint_layout(self) -> str:
        return self._constraint_layout

    @property
    def checker_profile(self) -> str:
        return self._checker_profile

    @property
    def accepted_forms_line(self) -> str:
        return self._accepted_forms_line

    @property
    def shape_plan(self) -> str:
        return self._shape_plan

    @property
    def shape_plan_seed(self) -> int | None:
        return self._shape_plan_seed

    @property
    def refusals(self) -> tuple[ProseRefusalRecord, ...]:
        return tuple(self._refusals)

    def call_api_chat(self, *args: object, **kwargs: object) -> None:
        """Hard guard: real `/api/chat` calls are forbidden in the CPU mock writer."""
        raise ForbiddenModelCallError(
            "Real /api/chat calls and GPU model loads are forbidden in MockWriter (CPU mock writer only)."
        )

    def render_raw_response(self, world: World, focal_agent: str) -> str:
        """Return the unexpanded mock writer response text for `(world, focal_agent)`."""
        default_fn = (
            render_world_template_goal_tokens
            if self._goal_mode == "splice"
            else render_world_template
        )
        render_fn = self._custom_renderer or default_fn
        return render_fn(world, focal_agent)

    def render_scenario_pair(
        self,
        world: World,
        *,
        scenario_shape_plan: Sequence[Mapping[str, Any] | str] | None = None,
    ) -> tuple[RenderedScenario, RenderedScenario]:
        """Render `world` twice, focalized on two distinct agents, over the complete log."""
        focal_0 = world.agents[0]
        focal_1 = world.agents[1]

        prompt_0 = format_writer_prompt(
            world,
            focal_0,
            self._prompt_template,
            goal_mode=self._goal_mode,
            constraint_layout=self._constraint_layout,
            accepted_forms_line=self._accepted_forms_line,
            shape_plan=self._shape_plan,
            scenario_shape_plan=scenario_shape_plan,
            shape_plan_seed=self._shape_plan_seed,
        )
        prompt_1 = format_writer_prompt(
            world,
            focal_1,
            self._prompt_template,
            goal_mode=self._goal_mode,
            constraint_layout=self._constraint_layout,
            accepted_forms_line=self._accepted_forms_line,
            shape_plan=self._shape_plan,
            scenario_shape_plan=scenario_shape_plan,
            shape_plan_seed=self._shape_plan_seed,
        )

        rendered_texts: list[str] = []
        goal_sources: list[dict[str, str]] = []
        for r_idx, focal_ag in ((0, focal_0), (1, focal_1)):
            prose_text = ""
            try:
                prose_text = self.render_raw_response(world, focal_ag)
                if self._goal_mode == "splice":
                    splice_res = splice_goal_tokens(prose_text, world)
                    expanded_text = splice_res.expanded_prose
                    g_source = splice_res.goal_source
                    check_rendered_prose(
                        expanded_text,
                        world,
                        focal_agent=focal_ag,
                        goal_mode="splice",
                        checker_profile=self._checker_profile,
                    )
                else:
                    expanded_text = prose_text
                    g_source = {ag: "model_text" for ag in world.agents}
                    check_rendered_prose(
                        expanded_text,
                        world,
                        focal_agent=focal_ag,
                        goal_mode="copy",
                        checker_profile=self._checker_profile,
                    )
                rendered_texts.append(expanded_text)
                goal_sources.append(g_source)
            except RenderCheckError as exc:
                fail_sha, fail_off, fail_len = locate_failing_sentence_in_response(
                    prose_text, exc.failing_sentence
                )
                sanitized_exc = sanitize_render_check_error_for_stderr(exc, prose_text)
                self._refusals.append(
                    ProseRefusalRecord(
                        scenario_id=world.scenario_id,
                        rendering_index=r_idx,
                        focal_agent=focal_ag,
                        check_id=exc.check_id,
                        reason=str(sanitized_exc),
                        failing_sentence=exc.failing_sentence,
                        event_index=exc.event_index,
                        event_kind=exc.event_kind,
                        failing_sentence_sha256=fail_sha,
                        failing_sentence_offset=fail_off,
                        failing_sentence_length=fail_len,
                    )
                )
                raise sanitized_exc from None

        prose_0, prose_1 = rendered_texts[0], rendered_texts[1]

        keys_0 = compute_scenario_keys(_reconstruct_world_from_writer_prompt(world, prompt_0))
        keys_1 = compute_scenario_keys(_reconstruct_world_from_writer_prompt(world, prompt_1))
        if keys_0 != keys_1:
            raise AssertionError("Perspective-flip invariance violated: keys differ between renderings.")

        return (
            RenderedScenario(
                scenario_id=world.scenario_id,
                rendering_index=0,
                focal_agent=focal_0,
                prose=prose_0,
                writer_prompt=prompt_0,
                keys=keys_0,
                world=world,
                attempt=0,
                temperature=ATTEMPT_0_TEMPERATURE,
                min_p=None,
                seed=derive_call_seed(int(world.seed), 0, 0),
                goal_mode=self._goal_mode,
                goal_source=goal_sources[0],
                constraint_layout=self._constraint_layout,
            ),
            RenderedScenario(
                scenario_id=world.scenario_id,
                rendering_index=1,
                focal_agent=focal_1,
                prose=prose_1,
                writer_prompt=prompt_1,
                keys=keys_1,
                world=world,
                attempt=0,
                temperature=ATTEMPT_0_TEMPERATURE,
                min_p=None,
                seed=derive_call_seed(int(world.seed), 1, 0),
                goal_mode=self._goal_mode,
                goal_source=goal_sources[1],
                constraint_layout=self._constraint_layout,
            ),
        )


# ---------------------------------------------------------------------------
# Loopback Ollama server, VRAM guard, generations.jsonl, checkpoint, and OllamaWriter
# ---------------------------------------------------------------------------


def estimate_prompt_tokens(messages: Sequence[Mapping[str, str]] | str) -> int:
    """Conservatively estimate prompt tokens using `ceil(utf8_bytes / 3)`."""
    if isinstance(messages, str):
        utf8_bytes = len(messages.encode("utf-8"))
    else:
        utf8_bytes = sum(
            len(str(m.get("role", "")).encode("utf-8"))
            + len(str(m.get("content", "")).encode("utf-8"))
            for m in messages
        )
    return max(1, (utf8_bytes + 2) // 3)


def round_up_num_ctx(needed_tokens: int, step: int = NUM_CTX_STEP_TOKENS) -> int:
    """Round `needed_tokens` up to the next multiple of `step` (default 1024)."""
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")
    return max(step, ((max(1, needed_tokens) + step - 1) // step) * step)


def compute_num_ctx(
    prompt_tokens_estimate: int,
    num_predict: int,
    margin: int = NUM_CTX_MARGIN_TOKENS,
    step: int = NUM_CTX_STEP_TOKENS,
) -> int:
    """Compute `options.num_ctx = round_up(prompt_tokens_estimate + num_predict + margin, 1024)`."""
    return round_up_num_ctx(prompt_tokens_estimate + num_predict + margin, step=step)


def prompt_fits_num_ctx_cap(
    prompt_tokens: int,
    num_predict: int,
    max_num_ctx: int,
    margin: int = NUM_CTX_MARGIN_TOKENS,
) -> bool:
    """Card ul: the cap check. A call fits iff `prompt_tokens + num_predict + margin <= max_num_ctx`."""
    return prompt_tokens + num_predict + margin <= max_num_ctx


def decide_num_ctx(
    prompt_tokens: int,
    num_predict: int,
    *,
    max_num_ctx: int,
    margin: int = NUM_CTX_MARGIN_TOKENS,
    step: int = NUM_CTX_STEP_TOKENS,
) -> int:
    """Card ul: `num_ctx = round_up(prompt_tokens + num_predict + margin, step)`, and when that rounding would
    exceed `max_num_ctx` although the sum itself fits, `max_num_ctx` (9216) is used. The caller checks the fit
    with `prompt_fits_num_ctx_cap` first; this never raises."""
    return min(int(max_num_ctx), compute_num_ctx(prompt_tokens, num_predict, margin=margin, step=step))


# ---------------------------------------------------------------------------
# Card ul: exact prompt-token count. The chat-templated prompt is rendered exactly as Ollama 0.40.9 renders it
# for `qwen3.6:35b` (config layer `renderer: qwen3.5` -> model/renderers/qwen35.go, no template layer in the
# manifest, LeadingBOS "") and tokenised on CPU with llama.cpp's `llama-tokenize` against the pinned GGUF blob.
# Ollama hands the rendered string to llama-server `/completion`, which tokenises it verbatim with
# add_special=true (no BOS: this vocab carries no add_bos_token key, gpt2 default false) and parse_special=true;
# `llama-tokenize --no-escape` reproduces that byte for byte (its default `--escape` rewrites the template's
# literal "\n\n" and loses a token). Verified exact on 22 of 22 recorded attempt-0 calls (card ul reply).
# ---------------------------------------------------------------------------

OLLAMA_QWEN35_IM_START: str = "<|im_start|>"
OLLAMA_QWEN35_IM_END: str = "<|im_end|>"
OLLAMA_QWEN35_THINK_OPEN: str = "<think>\n"
OLLAMA_QWEN35_EMPTY_THINK: str = "<think>\n\n</think>\n\n"
OLLAMA_QWEN35_THINK_CLOSE_TAG: str = "</think>"
LLAMA_TOKENIZE_ARGS: tuple[str, ...] = ("--stdin", "-ngl", "0", "--no-escape", "--show-count", "--log-disable")
_LLAMA_TOKENIZE_COUNT_RE = re.compile(r"^Total number of tokens:\s*(\d+)\s*$", re.MULTILINE)
PromptTokenCounter = Callable[[str], int]


def render_ollama_qwen35_prompt(messages: Sequence[Mapping[str, str]], *, think: bool) -> str:
    """Render `messages` as Ollama 0.40.9's `qwen3.5` renderer does for the shapes this writer sends: user turns
    and a non-final assistant turn, no system turn, tools or images. Content is whitespace-trimmed per turn
    (`strings.TrimSpace`); a prior assistant turn carries no think block and drops tagged reasoning; the
    generation prompt ends `<|im_start|>assistant\\n` + `<think>\\n` (think) or `<think>\\n\\n</think>\\n\\n`."""
    if not messages:
        raise ValueError("messages must not be empty")
    out: list[str] = []
    last_index = len(messages) - 1
    for i, m in enumerate(messages):
        role = str(m.get("role", ""))
        content = str(m.get("content", "")).strip()
        if role == "user":
            out.append(f"{OLLAMA_QWEN35_IM_START}user\n{content}{OLLAMA_QWEN35_IM_END}\n")
        elif role == "assistant":
            if i == last_index:
                raise ValueError("An assistant prefill turn is not a shape this writer sends.")
            close_idx = content.find(OLLAMA_QWEN35_THINK_CLOSE_TAG)
            if close_idx != -1:
                content = content[close_idx + len(OLLAMA_QWEN35_THINK_CLOSE_TAG) :].lstrip("\n")
            out.append(f"{OLLAMA_QWEN35_IM_START}assistant\n{content}{OLLAMA_QWEN35_IM_END}\n")
        else:
            raise ValueError(f"Unsupported message role {role!r} for the qwen3.5 renderer (user/assistant only).")
        if i == last_index:
            out.append(f"{OLLAMA_QWEN35_IM_START}assistant\n")
            out.append(OLLAMA_QWEN35_THINK_OPEN if think else OLLAMA_QWEN35_EMPTY_THINK)
    return "".join(out)


@dataclass(frozen=True)
class LlamaTokenizeCounter:
    """Exact prompt-token counter: runs `llama-tokenize` on CPU (`-ngl 0`, `CUDA_VISIBLE_DEVICES=-1`) against the
    pinned GGUF blob, feeding the rendered prompt verbatim on stdin with `--no-escape`. Both paths come from the
    CLI or environment, never from the source."""

    tokenize_exe: Path
    gguf_path: Path
    timeout_s: float = 600.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokenize_exe", Path(self.tokenize_exe))
        object.__setattr__(self, "gguf_path", Path(self.gguf_path))
        if not self.tokenize_exe.is_file():
            raise FileNotFoundError(f"llama-tokenize executable not found: {self.tokenize_exe.name}")
        if not self.gguf_path.is_file():
            raise FileNotFoundError(f"GGUF blob not found: {self.gguf_path.name}")

    @property
    def gguf_digest(self) -> str | None:
        """The sha256 the blob's file name carries (`sha256-<hex>` in the Ollama blobs dir), if any."""
        m = re.fullmatch(r"sha256-([0-9a-f]{64})", self.gguf_path.name)
        return m.group(1) if m else None

    def verify_content_digest(self, expected_sha256: str) -> str:
        """Stream-hash the GGUF blob bytes and refuse if the content digest mismatches `expected_sha256`."""
        hasher = hashlib.sha256()
        with self.gguf_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                hasher.update(chunk)
        actual_sha256 = hasher.hexdigest()
        if actual_sha256 != expected_sha256:
            raise TokenizerBlobPinRefusalError(
                f"REFUSED (TOKENIZER_BLOB_PIN): GGUF blob {self.gguf_path.name!r} content SHA-256 "
                f"{actual_sha256} does not match pinned model layer {expected_sha256}."
            )
        return actual_sha256

    def verify_pinned_digest(self, model_layer_digest: str, *, verify_content: bool = False) -> None:
        """Refuse a blob whose name (and optionally byte contents) does not carry the pinned model-layer digest."""
        if self.gguf_digest != model_layer_digest:
            raise TokenizerBlobPinRefusalError(
                f"REFUSED (TOKENIZER_BLOB_PIN): GGUF blob {self.gguf_path.name!r} is not the pinned model layer "
                f"sha256-{model_layer_digest}."
            )
        if verify_content:
            self.verify_content_digest(model_layer_digest)

    def count(self, text: str) -> int:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        gguf_arg = str(self.gguf_path)
        if (
            self.tokenize_exe.suffix.lower() == ".exe"
            and gguf_arg.startswith("/mnt/")
            and len(gguf_arg) > 6
            and gguf_arg[6] == "/"
        ):
            gguf_arg = f"{gguf_arg[5].upper()}:{gguf_arg[6:]}"
        proc = subprocess.run(
            [str(self.tokenize_exe), "-m", gguf_arg, *LLAMA_TOKENIZE_ARGS],
            input=text.encode("utf-8"),
            capture_output=True,
            env=env,
            timeout=self.timeout_s,
            check=False,
        )
        m = _LLAMA_TOKENIZE_COUNT_RE.search(proc.stdout.decode("utf-8", "replace"))
        if proc.returncode != 0 or m is None:
            tail = proc.stderr.decode("utf-8", "replace")[-400:]
            raise RuntimeError(f"llama-tokenize failed (rc={proc.returncode}): {tail}")
        return int(m.group(1))

    def __call__(self, text: str) -> int:
        return self.count(text)

    def describe(self) -> dict[str, object]:
        return {
            "tool": self.tokenize_exe.name,
            "gguf": self.gguf_path.name,
            "gguf_digest": self.gguf_digest,
            "args": list(LLAMA_TOKENIZE_ARGS),
            "cuda_visible_devices": "-1",
        }


def count_prompt_tokens_exact(
    messages: Sequence[Mapping[str, str]],
    *,
    think: bool,
    counter: PromptTokenCounter,
) -> int:
    """Exact token count of `messages` as Ollama evaluates them: render with the qwen3.5 renderer, then count."""
    return int(counter(render_ollama_qwen35_prompt(messages, think=think)))


_PROXY_ENV_VARS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect handler that closes the response and refuses every 3xx redirect."""

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: Any,
        headers: Any,
    ) -> Any:
        if fp is not None:
            try:
                fp.close()
            except Exception:
                pass
        raise LoopbackRedirectRefusalError(
            f"REFUSED (REDIRECT_FORBIDDEN): Loopback Ollama transport refused HTTP {code} redirect for {req.full_url!r}."
        )

    http_error_301 = http_error_302
    http_error_303 = http_error_302
    http_error_307 = http_error_302
    http_error_308 = http_error_302


_LOOPBACK_HTTP_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)


def _is_pull_api_path(url: str) -> bool:
    """Return True if the percent-decoded, normalized URL path targets Ollama `/api/pull`."""
    parsed = urlparse(url.strip())
    raw_path = parsed.path or ""
    if not raw_path:
        return False
    decoded_path = unquote(raw_path)
    norm_path = posixpath.normpath(decoded_path).lower()
    return norm_path == "/api/pull" or norm_path.startswith("/api/pull/")


def require_loopback_ollama_url(url: str) -> str:
    """Enforce loopback-only Ollama endpoint: only plain `http://127.0.0.1:<port>` is permitted."""
    if not isinstance(url, str):
        raise LoopbackUrlRefusalError(
            f"REFUSED (NON_LOOPBACK_URL): Ollama endpoint must be plain http://{LOOPBACK_HOST}:<port> on the loopback, got {url!r}."
        )
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise LoopbackUrlRefusalError(
            f"REFUSED (NON_LOOPBACK_URL): Ollama endpoint contains forbidden control characters: {url!r}."
        )
    raw = url.strip()
    if not raw or any(ch.isspace() for ch in raw):
        raise LoopbackUrlRefusalError(
            f"REFUSED (NON_LOOPBACK_URL): Ollama endpoint must be plain http://{LOOPBACK_HOST}:<port> on the loopback, got {url!r}."
        )
    parsed = urlparse(raw)
    try:
        port = parsed.port
    except ValueError as exc:
        raise LoopbackUrlRefusalError(
            f"REFUSED (NON_LOOPBACK_URL): Ollama endpoint has invalid port: {url!r}."
        ) from exc
    if (
        parsed.scheme != "http"
        or parsed.hostname != LOOPBACK_HOST
        or port is None
        or port < 1
        or port > 65535
        or parsed.username is not None
        or parsed.password is not None
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        raise LoopbackUrlRefusalError(
            f"REFUSED (NON_LOOPBACK_URL): Ollama endpoint must be plain http://{LOOPBACK_HOST}:<port> on the loopback, got {url!r}."
        )
    raw_path = parsed.path or ""
    decoded_path = unquote(raw_path)
    raw_lower = raw_path.lower()
    if (
        "\\" in raw_path
        or "\\" in decoded_path
        or "%2e" in raw_lower
        or "%5c" in raw_lower
        or ".." in raw_path.split("/")
        or ".." in decoded_path.split("/")
    ):
        raise LoopbackUrlRefusalError(
            f"REFUSED (NON_LOOPBACK_URL): Ollama endpoint path contains forbidden traversal sequence: {url!r}."
        )
    return raw.rstrip("/")


def default_ollama_http_transport(
    method: str,
    url: str,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Default loopback-only HTTP transport for Ollama `/api/tags`, `/api/version`, and `/api/chat`."""
    require_loopback_ollama_url(url)
    if _is_pull_api_path(url):
        raise PullForbiddenRefusalError(
            f"REFUSED (PULL_FORBIDDEN): Auto-pull is forbidden ({method} {url})."
        )
    data = (
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if body is not None
        else None
    )
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _LOOPBACK_HTTP_OPENER.open(req, timeout=600) as resp:  # noqa: S310 - loopback, proxy-free, no-redirect verified above
            raw_bytes = resp.read()
    except UdlabError:
        raise
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"Loopback Ollama request failed ({method} {url}): {exc}") from exc

    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Loopback Ollama returned invalid JSON from {method} {url}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise RuntimeError(f"Loopback Ollama returned non-object JSON from {method} {url}.")
    return parsed


def verify_local_ollama_model_digest(
    *,
    base_url: str,
    ollama_tag: str,
    expected_digest: str,
    http_transport: OllamaHttpTransport = default_ollama_http_transport,
) -> str:
    """Verify via `GET /api/tags` that `ollama_tag` is present locally and matches `expected_digest`. Never pulls."""
    clean_base = require_loopback_ollama_url(base_url)
    tags_url = f"{clean_base}/api/tags"
    resp = http_transport("GET", tags_url, None)
    models = resp.get("models")
    if not isinstance(models, list):
        models = []

    candidates = {ollama_tag, f"{ollama_tag}:latest"}
    entry = next(
        (
            m
            for m in models
            if isinstance(m, dict)
            and (m.get("name") in candidates or m.get("model") in candidates)
        ),
        None,
    )
    if entry is None:
        raise ModelMissingRefusalError(
            f"REFUSED (MODEL_MISSING): Pinned model '{ollama_tag}' is not present in local Ollama at {tags_url}. Auto-pull is forbidden."
        )

    got_digest = str(entry.get("digest") or "").strip().lower().removeprefix("sha256:")
    norm_expected = expected_digest.strip().lower().removeprefix("sha256:")
    if got_digest != norm_expected:
        raise DigestMismatchRefusalError(
            f"REFUSED (DIGEST_MISMATCH): Local Ollama model '{ollama_tag}' has digest '{got_digest}', "
            f"which differs from pinned manifest_digest '{norm_expected}'."
        )
    return norm_expected


def query_gpu_vram_peak_mib() -> int:
    """Query current GPU memory usage in MiB via `nvidia-smi` (returns 0 if unavailable)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return 0
        vals = [
            int(line.strip())
            for line in proc.stdout.splitlines()
            if line.strip().isdigit()
        ]
        return max(vals, default=0)
    except Exception:  # pragma: no cover
        return 0


def kill_pid_tree(pid: int) -> None:
    """Terminate a process and all of its descendants by PID tree (`taskkill /PID <pid> /T /F` on Windows)."""
    if pid <= 4:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        return

    # POSIX: process-group kill for owned child server session/group, plus recursive child cleanup
    sig_kill = getattr(signal, "SIGKILL", signal.SIGTERM)
    killpg_fn = getattr(os, "killpg", None)
    getpgid_fn = getattr(os, "getpgid", None)
    getpgrp_fn = getattr(os, "getpgrp", None)
    own_pgrp = int(getpgrp_fn()) if callable(getpgrp_fn) else -1
    if callable(killpg_fn):
        pgid = pid
        if callable(getpgid_fn):
            try:
                pgid = int(getpgid_fn(pid))
            except OSError:  # pragma: no cover
                pgid = pid
        if pgid > 4 and pgid != own_pgrp:
            try:
                killpg_fn(pgid, sig_kill)
            except OSError:  # pragma: no cover
                pass
        if pid != pgid and pid != own_pgrp:  # pragma: no cover
            try:
                killpg_fn(pid, sig_kill)
            except OSError:
                pass

    child_pids: set[int] = set()  # pragma: no cover
    proc_root = Path("/proc")  # pragma: no cover
    if proc_root.is_dir():  # pragma: no cover
        for stat_file in proc_root.glob("[0-9]*/stat"):  # pragma: no cover
            try:  # pragma: no cover
                raw_stat = stat_file.read_text(encoding="utf-8")  # pragma: no cover
                after_comm = raw_stat.rsplit(")", 1)[1].split()  # pragma: no cover
                if len(after_comm) >= 2 and int(after_comm[1]) == pid:  # pragma: no cover
                    child_pids.add(int(stat_file.parent.name))  # pragma: no cover
            except Exception:  # pragma: no cover
                pass  # pragma: no cover
    try:  # pragma: no cover
        children = subprocess.run(
            ["pgrep", "-P", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        for line in children.stdout.splitlines():  # pragma: no cover
            if line.strip().isdigit():  # pragma: no cover
                child_pids.add(int(line.strip()))  # pragma: no cover
    except Exception:  # pragma: no cover
        pass  # pragma: no cover
    for cpid in sorted(child_pids):  # pragma: no cover
        if cpid != pid:  # pragma: no cover
            kill_pid_tree(cpid)  # pragma: no cover
    try:
        os.kill(pid, sig_kill)
    except OSError:
        pass


def _pick_free_localhost_port() -> int:
    """Bind an ephemeral TCP socket on 127.0.0.1 and return its free port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class OwnedOllamaServer:
    """Child `ollama serve` process started and owned on loopback `127.0.0.1:<port>`."""

    process: Any
    pid: int
    port: int
    host: str
    base_url: str
    models_dir: str | None
    started_at: str
    stopped_at: str | None = None
    version: str | None = None
    unloaded: bool = False
    pid_killer: Callable[[int], None] = kill_pid_tree

    def stop(self) -> None:
        """Stop the child `ollama serve` process and its PID tree, recording its UTC stop timestamp."""
        if self.stopped_at is not None:
            return
        try:
            if self.process is not None and self.process.poll() is None:
                try:
                    self.process.terminate()
                    self.process.wait(timeout=3)
                except Exception:  # pragma: no cover
                    pass
                if self.process.poll() is None:  # pragma: no cover
                    try:
                        self.process.kill()
                        self.process.wait(timeout=3)
                    except Exception:
                        pass
            if self.pid > 4:
                try:
                    self.pid_killer(self.pid)
                except Exception:  # pragma: no cover
                    pass
        finally:
            self.stopped_at = datetime.datetime.now(datetime.UTC).isoformat()

    def to_dict(self) -> dict[str, object]:
        return {
            "pid": self.pid,
            "port": self.port,
            "host": self.host,
            "base_url": self.base_url,
            "models_dir": self.models_dir,
            "started_at": self.started_at,
            "stopped_at": self.stopped_at,
            "version": self.version,
            "owned": True,
            "unloaded": self.unloaded,
        }


def wait_for_ollama_version(
    *,
    base_url: str,
    process: Any,
    http_transport: OllamaHttpTransport = default_ollama_http_transport,
    timeout_s: float = 30.0,
    poll_interval_s: float = 0.05,
) -> str:
    """Wait for `GET <base_url>/api/version` on the owned child server."""
    clean_base = require_loopback_ollama_url(base_url)
    version_url = f"{clean_base}/api/version"
    deadline = time.monotonic() + max(0.0, timeout_s)
    last_exc: Exception | None = None
    while True:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"Owned Ollama server process (PID {getattr(process, 'pid', None)}) exited with code "
                f"{process.returncode} before {version_url} became ready."
            )
        try:
            resp = http_transport("GET", version_url, None)
            if isinstance(resp, Mapping):
                return str(resp.get("version") or "unknown")
        except Exception as exc:
            last_exc = exc
        if time.monotonic() >= deadline:
            break
        time.sleep(poll_interval_s)
    raise RuntimeError(
        f"Timed out waiting for owned Ollama server (PID {getattr(process, 'pid', None)}) at {version_url}: {last_exc}"
    )


def start_owned_ollama_server(
    *,
    http_transport: OllamaHttpTransport = default_ollama_http_transport,
    popen_factory: Callable[..., Any] | None = None,
    port: int | None = None,
    startup_timeout_s: float = 30.0,
    poll_interval_s: float = 0.05,
    ollama_models_dir: Path | str | None = None,
    pid_killer: Callable[[int], None] = kill_pid_tree,
) -> OwnedOllamaServer:
    """Launch `ollama serve` as an owned child process on `127.0.0.1:<port>` and wait for `/api/version`."""
    resolved_port = int(port) if port is not None else _pick_free_localhost_port()
    host = f"127.0.0.1:{resolved_port}"
    base_url = f"http://{host}"
    require_loopback_ollama_url(base_url)

    env = dict(os.environ)
    for proxy_var in _PROXY_ENV_VARS:
        env.pop(proxy_var, None)
    env["OLLAMA_HOST"] = host
    if ollama_models_dir is not None:
        env["OLLAMA_MODELS"] = str(ollama_models_dir)
    elif os.environ.get("OLLAMA_MODELS", "").strip():
        env["OLLAMA_MODELS"] = os.environ["OLLAMA_MODELS"].strip()
    models_dir = env.get("OLLAMA_MODELS")

    popen_kwargs: dict[str, Any] = {
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        create_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if create_group:
            popen_kwargs["creationflags"] = create_group
    else:  # pragma: no cover
        popen_kwargs["start_new_session"] = True

    started_at = datetime.datetime.now(datetime.UTC).isoformat()
    launcher = popen_factory if popen_factory is not None else subprocess.Popen
    proc = launcher(["ollama", "serve"], **popen_kwargs)
    raw_pid = getattr(proc, "pid", None)
    if not isinstance(raw_pid, int) or isinstance(raw_pid, bool) or raw_pid <= 4:
        try:
            proc.terminate()
        except Exception:  # pragma: no cover
            pass
        raise RuntimeError(f"Owned Ollama child process returned invalid PID {raw_pid!r}.")

    server = OwnedOllamaServer(
        process=proc,
        pid=int(raw_pid),
        port=resolved_port,
        host=host,
        base_url=base_url,
        models_dir=models_dir,
        started_at=started_at,
        pid_killer=pid_killer,
    )
    try:
        server.version = wait_for_ollama_version(
            base_url=base_url,
            process=proc,
            http_transport=http_transport,
            timeout_s=startup_timeout_s,
            poll_interval_s=poll_interval_s,
        )
    except Exception:
        server.stop()
        raise
    print(f"Owned Ollama server started at {base_url}", file=sys.stderr, flush=True)
    return server


def parse_ollama_modelfile_parameters(raw_parameters: object) -> dict[str, object]:
    """Parse the `parameters` string (or mapping) from Ollama `/api/show` into a structured dict."""
    if isinstance(raw_parameters, Mapping):
        return {str(k): v for k, v in raw_parameters.items()}
    if not isinstance(raw_parameters, str) or not raw_parameters.strip():
        return {}
    parsed: dict[str, object] = {}
    for raw_line in raw_parameters.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper().startswith("PARAMETER "):
            line = line[len("PARAMETER ") :].strip()
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        key, val_raw = parts[0].strip(), parts[1].strip()
        if (val_raw.startswith('"') and val_raw.endswith('"')) or (
            val_raw.startswith("'") and val_raw.endswith("'")
        ):
            val: object = val_raw[1:-1]
        elif val_raw.lower() in ("true", "false"):
            val = val_raw.lower() == "true"
        else:
            try:
                if "." in val_raw or "e" in val_raw.lower():
                    val = float(val_raw)
                else:
                    val = int(val_raw)
            except ValueError:
                val = val_raw
        if key in parsed:
            existing = parsed[key]
            if isinstance(existing, list):
                existing.append(val)
            else:
                parsed[key] = [existing, val]
        else:
            parsed[key] = val
    return parsed


def query_ollama_model_parameters(
    *,
    base_url: str,
    ollama_tag: str = globals().get("PINNED_WRITER_MODEL_PIN_TAG", PINNED_WRITER_MODEL_TAG),
    http_transport: OllamaHttpTransport = default_ollama_http_transport,
) -> dict[str, object]:
    """Query `POST <base_url>/api/show` for `ollama_tag` and return parsed Modelfile parameters."""
    clean_base = require_loopback_ollama_url(base_url)
    show_url = f"{clean_base}/api/show"
    try:
        resp = http_transport("POST", show_url, {"model": ollama_tag})
    except Exception:
        return {}
    if not isinstance(resp, Mapping):
        return {}
    return parse_ollama_modelfile_parameters(resp.get("parameters"))


@dataclass(frozen=True)
class SealedResponseEntry:
    """Single writer response entry saved in `sealed_store/responses.sealed.jsonl`, keyed by `call_id`."""

    call_id: str
    call_index: int
    scenario_id: str
    rendering_index: int
    focal_agent: str
    attempt: int
    seed: int
    response_text: str
    thinking_text: str
    response_sha256: str
    thinking_sha256: str
    checks_passed: bool = True
    check_id: str | None = None
    event_index: int | None = None
    event_kind: str | None = None
    failing_sentence: str | None = None
    failing_sentence_sha256: str = ""
    failing_sentence_offset: int | None = None
    failing_sentence_length: int | None = None
    refusal_reasons: tuple[str, ...] = ()
    temperature: float = ATTEMPT_0_TEMPERATURE
    min_p: float | None = None
    retry_form: str = ""
    goal_mode: str = DEFAULT_GOAL_MODE
    presence_penalty: float | None = None
    constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT

    def to_dict(self) -> dict[str, object]:
        return {
            "call_id": self.call_id,
            "call_index": self.call_index,
            "scenario_id": self.scenario_id,
            "rendering_index": self.rendering_index,
            "focal_agent": self.focal_agent,
            "attempt": self.attempt,
            "seed": self.seed,
            "temperature": self.temperature,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "retry_form": self.retry_form,
            "goal_mode": self.goal_mode,
            "constraint_layout": self.constraint_layout,
            "response_text": self.response_text,
            "thinking_text": self.thinking_text,
            "response_sha256": self.response_sha256,
            "thinking_sha256": self.thinking_sha256,
            "checks_passed": self.checks_passed,
            "check_id": self.check_id,
            "event_index": self.event_index,
            "event_kind": self.event_kind,
            "failing_sentence": self.failing_sentence,
            "failing_sentence_sha256": self.failing_sentence_sha256,
            "failing_sentence_offset": self.failing_sentence_offset,
            "failing_sentence_length": self.failing_sentence_length,
            "refusal_reasons": list(self.refusal_reasons),
        }


def compute_sealed_response_digests(
    response_text: str,
    thinking_text: str = "",
) -> tuple[str, str]:
    """Return `(response_sha256, thinking_sha256)` for a writer response and optional thinking text."""
    resp_sha = _sha256_bytes(response_text.encode("utf-8"))
    think_sha = _sha256_bytes(thinking_text.encode("utf-8")) if thinking_text else ""
    return resp_sha, think_sha


def _resolve_failing_sentence_in_raw_response(
    raw_response: str,
    failing_sentence: str | None,
    world: World | None = None,
) -> str | None:
    """Resolve `failing_sentence` (possibly from token-expanded prose) back to an exact substring of `raw_response`."""
    if not failing_sentence or failing_sentence == "no candidate sentence":
        return failing_sentence
    sha, _, _ = locate_failing_sentence_in_response(raw_response, failing_sentence)
    if sha:
        return failing_sentence
    if world is not None:
        unexpanded = failing_sentence
        for ag in world.agents:
            goal_sent = f"{world.goals[ag].goal_text}."
            tok_str = format_goal_placeholder_token(ag)
            if goal_sent in unexpanded:
                replacement_tok = tok_str
                for punct in (".", "!", "?"):
                    cand_tok = f"{tok_str}{punct}"
                    if cand_tok in raw_response:
                        replacement_tok = cand_tok
                        break
                unexpanded = unexpanded.replace(goal_sent, replacement_tok)
        sha_u, _, _ = locate_failing_sentence_in_response(raw_response, unexpanded)
        if sha_u:
            return unexpanded
    raw_sents = _split_prose_sentences(normalize_prose_line_endings(raw_response))
    if raw_sents:
        sha_0, _, _ = locate_failing_sentence_in_response(raw_response, raw_sents[0])
        if sha_0:
            return raw_sents[0]
    return failing_sentence


def locate_failing_sentence_in_response(
    response_text: str,
    failing_sentence: str | None,
) -> tuple[str, int | None, int | None]:
    """Locate `failing_sentence` in `response_text` (after normalizing CRLF to LF) and return `(sha256_hex, offset, length)`."""
    if not failing_sentence or failing_sentence == "no candidate sentence":
        return "", None, None
    norm_resp = normalize_prose_line_endings(response_text)
    norm_fail = normalize_prose_line_endings(failing_sentence)
    idx = norm_resp.find(norm_fail)
    if idx < 0:
        return "", None, None
    length = len(norm_fail)
    sha256_hex = _sha256_bytes(norm_fail.encode("utf-8"))
    return sha256_hex, idx, length


def resolve_sealed_failing_sentence(
    response_text: str,
    *,
    failing_sentence_sha256: str | None,
    failing_sentence_offset: int | None,
    failing_sentence_length: int | None,
) -> tuple[str | None, bool]:
    """Slice `response_text[offset : offset + length]` (on CRLF-normalized `response_text`) and verify its SHA-256 matches `failing_sentence_sha256`."""
    expected_sha = str(failing_sentence_sha256 or "").strip().lower()
    if (
        not expected_sha
        and failing_sentence_offset is None
        and failing_sentence_length is None
    ):
        return None, True
    norm_resp = normalize_prose_line_endings(response_text)
    if (
        not expected_sha
        or not isinstance(failing_sentence_offset, int)
        or isinstance(failing_sentence_offset, bool)
        or not isinstance(failing_sentence_length, int)
        or isinstance(failing_sentence_length, bool)
        or failing_sentence_offset < 0
        or failing_sentence_length < 0
        or failing_sentence_offset + failing_sentence_length > len(norm_resp)
    ):
        return None, False
    sliced = norm_resp[failing_sentence_offset : failing_sentence_offset + failing_sentence_length]
    actual_sha = _sha256_bytes(sliced.encode("utf-8"))
    if actual_sha != expected_sha:
        return sliced, False
    return sliced, True


def sanitize_render_check_error_for_stderr(
    exc: RenderCheckError,
    prose: str,
    *,
    world: World | None = None,
) -> RenderCheckError:
    """Return a `RenderCheckError` whose message (`str(exc)`) carries only check_id, event number/kind, and sealed sentence sha/offset/length, with no sentence text."""
    resolved_sent = _resolve_failing_sentence_in_raw_response(
        prose, exc.failing_sentence, world=world
    )
    fail_sha, fail_off, fail_len = locate_failing_sentence_in_response(
        prose, resolved_sent
    )
    return RenderCheckError(
        exc.reason,
        check_id=exc.check_id,
        failing_sentence=resolved_sent,
        event_index=exc.event_index,
        event_kind=exc.event_kind,
        failing_sentence_sha256=fail_sha,
        failing_sentence_offset=fail_off,
        failing_sentence_length=fail_len,
        failure_kind=exc.failure_kind,
        event_variant=getattr(exc, "event_variant", None),
        goal_mode=getattr(exc, "goal_mode", DEFAULT_GOAL_MODE),
    )


def format_non_sealed_refusal_reason(
    *,
    check_id: str,
    event_index: int | None = None,
    event_kind: str | None = None,
    failing_sentence_sha256: str = "",
    failing_sentence_offset: int | None = None,
    failing_sentence_length: int | None = None,
) -> str:
    """Format a non-sealed refusal summary string containing only check_id, event number/kind, and sealed sentence sha/offset/length."""
    parts = [
        f"event_index={event_index}",
        f"event_kind={event_kind}",
        f"failing_sentence_sha256={failing_sentence_sha256}",
        f"failing_sentence_offset={failing_sentence_offset}",
        f"failing_sentence_length={failing_sentence_length}",
    ]
    return f"{check_id}: " + " ".join(parts)


def parse_generation_refusal_metadata(gen_row: Mapping[str, Any]) -> dict[str, Any]:
    """Parse refusal metadata from a `generations.jsonl` row, supporting both `sealed_offset_v1` and `legacy_inline_v0`."""
    checks_passed = bool(gen_row.get("checks_passed", True))
    if checks_passed:
        return {
            "format": "sealed_offset_v1",
            "check_id": None,
            "event_index": None,
            "event_kind": None,
            "failing_sentence_sha256": "",
            "failing_sentence_offset": None,
            "failing_sentence_length": None,
        }
    has_new_fields = (
        "failing_sentence_sha256" in gen_row
        or "failing_sentence_offset" in gen_row
        or "failing_sentence_length" in gen_row
        or "check_id" in gen_row
    )
    raw_reasons = gen_row.get("refusal_reasons") or ()
    first_reason = str(raw_reasons[0]) if isinstance(raw_reasons, (list, tuple)) and raw_reasons else ""
    has_inline_candidate = "candidate sentence:" in first_reason
    if has_new_fields and not has_inline_candidate:
        raw_cid = gen_row.get("check_id")
        cid = (
            str(raw_cid).strip()
            if raw_cid is not None and str(raw_cid).strip()
            else (first_reason.split(":", 1)[0].strip() if ":" in first_reason else first_reason.strip() or None)
        )
        raw_ev_idx = gen_row.get("event_index")
        ev_idx = (
            int(raw_ev_idx)
            if isinstance(raw_ev_idx, int) and not isinstance(raw_ev_idx, bool)
            else None
        )
        raw_ev_kind = gen_row.get("event_kind")
        ev_kind = str(raw_ev_kind) if raw_ev_kind is not None and str(raw_ev_kind).strip() else None
        raw_sha = str(gen_row.get("failing_sentence_sha256") or "")
        raw_off = gen_row.get("failing_sentence_offset")
        off = (
            int(raw_off)
            if isinstance(raw_off, int) and not isinstance(raw_off, bool)
            else None
        )
        raw_len = gen_row.get("failing_sentence_length")
        length = (
            int(raw_len)
            if isinstance(raw_len, int) and not isinstance(raw_len, bool)
            else None
        )
        return {
            "format": "sealed_offset_v1",
            "check_id": cid,
            "event_index": ev_idx,
            "event_kind": ev_kind,
            "failing_sentence_sha256": raw_sha,
            "failing_sentence_offset": off,
            "failing_sentence_length": length,
        }

    cid_legacy = (
        first_reason.split(":", 1)[0].strip()
        if ":" in first_reason
        else (first_reason.strip() or None)
    )
    m_ev = re.search(r"event\s+#(\d+)", first_reason)
    ev_idx_legacy = int(m_ev.group(1)) if m_ev else None
    m_kind = re.search(r"\bkind=([a-z_]+)\b", first_reason)
    ev_kind_legacy = m_kind.group(1) if m_kind else None
    return {
        "format": "legacy_inline_v0",
        "check_id": cid_legacy,
        "event_index": ev_idx_legacy,
        "event_kind": ev_kind_legacy,
        "failing_sentence_sha256": "",
        "failing_sentence_offset": None,
        "failing_sentence_length": None,
    }


def _sanitize_non_sealed_logprobs(raw_logprobs: Any) -> tuple[dict[str, object], ...]:
    """Strip any model token strings from `logprobs` before storing in non-sealed `GenerationCallRecord`."""
    if not isinstance(raw_logprobs, (list, tuple)):
        return ()
    sanitized: list[dict[str, object]] = []
    for item in raw_logprobs[:5]:
        if not isinstance(item, dict):
            continue
        clean_item: dict[str, object] = {}
        for k, v in item.items():
            if k in ("token", "bytes", "text", "piece") and isinstance(v, str):
                clean_item["token_sha256"] = _sha256_bytes(v.encode("utf-8"))
            elif isinstance(v, (int, float, bool)) or v is None:
                clean_item[str(k)] = v
        sanitized.append(clean_item)
    return tuple(sanitized)


def append_sealed_response(
    sealed_responses_path: Path,
    entry: SealedResponseEntry,
) -> None:
    """Append a `SealedResponseEntry` row to `sealed_store/responses.sealed.jsonl`."""
    sealed_responses_path.parent.mkdir(parents=True, exist_ok=True)
    with sealed_responses_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(_canonical_json_line(entry.to_dict()) + "\n")


@dataclass(frozen=True)
class GenerationCallRecord:
    """Single line record in `generations.jsonl` per design §6.8."""

    call_id: str
    call_index: int
    scenario_id: str
    rendering_index: int
    focal_agent: str
    operation: str
    model: str
    manifest_digest: str
    model_layer_digest: str
    licence_id: str
    prompt_sha256: str
    prompt_tokens_estimate: int
    prompt_eval_count: int
    eval_count: int
    thinking_words: int
    num_predict: int
    num_ctx: int
    max_num_ctx: int
    think: bool
    temperature: float
    done_reason: str
    seconds: float
    vram_peak_mib: int
    vram_halt_mib: int
    grant_id: str
    top5_logprobs: tuple[dict[str, object], ...] = ()
    checks_passed: bool = True
    refusal_reasons: tuple[str, ...] = ()
    check_id: str | None = None
    event_index: int | None = None
    event_kind: str | None = None
    failing_sentence_sha256: str = ""
    failing_sentence_offset: int | None = None
    failing_sentence_length: int | None = None
    attempt: int = 0
    seed: int = 0
    min_p: float | None = None
    response_sha256: str = ""
    thinking_sha256: str = ""
    repair_line: str = ""
    repair_line_sha256: str = ""
    retry_form: str = ""
    retry_fallback_reason: str = ""
    retry_unchanged_sentences: int | None = None
    retry_attempt0_sentences: int | None = None
    # Card ul: the exact prompt-token count that decided `num_ctx` (None when no tokenizer was configured, and
    # on multi-turn retries, which are sized from the measured attempt-0 counts).
    prompt_tokens_exact: int | None = None
    # Card sp: ordered vector of all prose check_ids that fired on this call (no text).
    fault_check_ids: tuple[str, ...] = ()
    goal_mode: str = DEFAULT_GOAL_MODE
    presence_penalty: float | None = None
    constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT

    def __post_init__(self) -> None:
        if self.goal_mode not in VALID_GOAL_MODES:
            raise ValueError(
                f"GenerationCallRecord.goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {self.goal_mode!r}."
            )
        if self.constraint_layout not in VALID_CONSTRAINT_LAYOUTS:
            raise ValueError(
                f"GenerationCallRecord.constraint_layout must be one of {sorted(VALID_CONSTRAINT_LAYOUTS)}, got {self.constraint_layout!r}."
            )
        for cid in self.fault_check_ids:
            if not isinstance(cid, str) or cid not in VALID_FAULT_CHECK_IDS:
                raise ValueError(
                    f"GenerationCallRecord.fault_check_ids must contain only known check_ids, got {cid!r}."
                )

    def to_dict(self) -> dict[str, object]:
        return {
            "call_id": self.call_id,
            "call_index": self.call_index,
            "scenario_id": self.scenario_id,
            "rendering_index": self.rendering_index,
            "focal_agent": self.focal_agent,
            "attempt": self.attempt,
            "seed": self.seed,
            "goal_mode": self.goal_mode,
            "constraint_layout": self.constraint_layout,
            "operation": self.operation,
            "model": self.model,
            "manifest_digest": self.manifest_digest,
            "model_layer_digest": self.model_layer_digest,
            "licence_id": self.licence_id,
            "pins": {
                "model": self.model,
                "manifest_digest": self.manifest_digest,
                "model_layer_digest": self.model_layer_digest,
                "licence_id": self.licence_id,
            },
            "prompt_sha256": self.prompt_sha256,
            "response_sha256": self.response_sha256,
            "thinking_sha256": self.thinking_sha256,
            "repair_line": self.repair_line,
            "repair_line_sha256": self.repair_line_sha256,
            "retry_form": self.retry_form,
            "retry_fallback_reason": self.retry_fallback_reason,
            "retry_unchanged_sentences": self.retry_unchanged_sentences,
            "retry_attempt0_sentences": self.retry_attempt0_sentences,
            "tokens": {
                "prompt_tokens_estimate": self.prompt_tokens_estimate,
                "prompt_tokens_exact": self.prompt_tokens_exact,
                "prompt_eval_count": self.prompt_eval_count,
                "eval_count": self.eval_count,
                "thinking_words": self.thinking_words,
            },
            "prompt_tokens_estimate": self.prompt_tokens_estimate,
            "prompt_tokens_exact": self.prompt_tokens_exact,
            "prompt_eval_count": self.prompt_eval_count,
            "eval_count": self.eval_count,
            "thinking_words": self.thinking_words,
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
            "max_num_ctx": self.max_num_ctx,
            "think": self.think,
            "temperature": self.temperature,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "done_reason": self.done_reason,
            "seconds": round(self.seconds, 6),
            "vram_peak_mib": self.vram_peak_mib,
            "vram_halt_mib": self.vram_halt_mib,
            "grant_id": self.grant_id,
            "top5_logprobs": list(self.top5_logprobs),
            "checks_passed": self.checks_passed,
            "check_id": self.check_id,
            "event_index": self.event_index,
            "event_kind": self.event_kind,
            "failing_sentence_sha256": self.failing_sentence_sha256,
            "failing_sentence_offset": self.failing_sentence_offset,
            "failing_sentence_length": self.failing_sentence_length,
            "refusal_reasons": list(self.refusal_reasons),
            "fault_check_ids": list(self.fault_check_ids),
        }


@dataclass(frozen=True)
class OllamaUnloadRecord:
    """Record of an Ollama `keep_alive: 0` model unload request."""

    model: str
    manifest_digest: str
    keep_alive: int
    wall_time_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "manifest_digest": self.manifest_digest,
            "keep_alive": self.keep_alive,
            "wall_time_s": round(self.wall_time_s, 6),
        }


class VramHaltError(UdlabError, RuntimeError):
    """Raised when GPU VRAM usage exceeds `vram_halt_mib` and the owned server PID tree is killed."""

    default_code = "VRAM_HALT_EXCEEDED"
    default_hint = (
        "Free GPU VRAM, lower `--max-num-ctx` or `--num-predict`, or adjust `--vram-halt-mib` within hardware limits."
    )


class LengthStopRefusalError(RenderCheckError):
    """Raised when an Ollama `/api/chat` call terminates with `done_reason == 'length'`."""

    default_code = "LENGTH_STOP"
    default_hint = (
        "Increase `--num-predict` or disable `--think` so the writer finishes with `done_reason='stop'`."
    )

    def __init__(self, message: str) -> None:
        super().__init__(message, check_id="length_stop", code=self.default_code, hint=self.default_hint)


class MaxNumCtxRefusalError(RenderCheckError):
    """Raised when a writer call requires `num_ctx > max_num_ctx`."""

    default_code = "MAX_NUM_CTX_CAP"
    default_hint = (
        f"Keep `--max-num-ctx` at or below {DEFAULT_WRITER_MAX_NUM_CTX} (the hard VRAM ceiling)."
    )

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            check_id="max_num_ctx_exceeded",
            code=self.default_code,
            hint=self.default_hint,
        )


class CtxOverCapRefusalError(MaxNumCtxRefusalError):
    """Card ul: a rendering whose exact prompt tokens + num_predict + margin exceed `max_num_ctx`. The build loop
    never raises it: the rendering is recorded as `c_ctx_over_cap` and the run continues. It is raised only when a
    caller forbids refusal (`allow_refusal=False`)."""

    default_code = "CTX_OVER_CAP"
    default_hint = (
        "Reduce `--num-predict`, disable `--think`, or use `--constraint-layout table` so prompt + output fit inside `--max-num-ctx`."
    )

    def __init__(self, message: str) -> None:
        RenderCheckError.__init__(
            self,
            message,
            check_id=CTX_OVER_CAP_CHECK_ID,
            code=self.default_code,
            hint=self.default_hint,
        )


class GpuGuardMonitor:
    """Monitors per-call timing, token counts, and VRAM peak, halting by PID-tree kill above `vram_halt_mib`."""

    def __init__(
        self,
        *,
        grant_id: str = "cpu-mock",
        vram_halt_mib: int = DEFAULT_VRAM_HALT_MIB,
        vram_probe: Callable[[], int] = query_gpu_vram_peak_mib,
        halt_pid: int | None = None,
        pid_killer: Callable[[int], None] = kill_pid_tree,
    ) -> None:
        if vram_halt_mib <= 0:
            raise ValueError(f"vram_halt_mib must be positive, got {vram_halt_mib}.")
        self.grant_id = grant_id
        self.vram_halt_mib = vram_halt_mib
        self._vram_probe = vram_probe
        self._halt_pid = halt_pid
        self._pid_killer = pid_killer
        self._peak_vram_mib: int = 0
        self._halted: bool = False

    @property
    def peak_vram_mib(self) -> int:
        return self._peak_vram_mib

    @property
    def halted(self) -> bool:
        return self._halted

    @property
    def halt_pid(self) -> int | None:
        return self._halt_pid

    def set_halt_pid(self, pid: int | None) -> None:
        self._halt_pid = pid

    def _trigger_halt(self, current_mib: int) -> None:
        if not self._halted:
            self._halted = True
            if self._halt_pid is not None:
                self._pid_killer(self._halt_pid)
        raise VramHaltError(
            f"REFUSED (VRAM_HALT_EXCEEDED): VRAM usage {current_mib} MiB exceeded halt ceiling "
            f"{self.vram_halt_mib} MiB (killed PID tree {self._halt_pid})."
        )

    def check_vram(self) -> int:
        if self._halted:
            self._trigger_halt(self._peak_vram_mib)
        current_mib = int(self._vram_probe())
        if current_mib > self._peak_vram_mib:
            self._peak_vram_mib = current_mib
        if current_mib > self.vram_halt_mib:
            self._trigger_halt(current_mib)
        return current_mib

    def wrap_transport(self, inner: OllamaHttpTransport) -> OllamaHttpTransport:
        """Wrap an `OllamaHttpTransport` so every `/api/chat` call checks VRAM before and after."""

        def _guarded(
            method: str,
            url: str,
            payload: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            is_unload = (
                method.upper() == "POST"
                and url.endswith("/api/chat")
                and payload is not None
                and payload.get("keep_alive") == 0
                and not payload.get("messages")
            )
            if self._halted and not is_unload:
                self._trigger_halt(self._peak_vram_mib)
            require_loopback_ollama_url(url)
            if _is_pull_api_path(url):
                raise PullForbiddenRefusalError(
                    f"REFUSED (PULL_FORBIDDEN): Auto-pull is forbidden ({method} {url}); refuse when the pinned writer digest is missing."
                )
            if method.upper() == "POST" and url.endswith("/api/chat") and not is_unload:
                self.check_vram()
            resp = inner(method, url, payload)
            if method.upper() == "POST" and url.endswith("/api/chat") and payload is not None and not is_unload:
                if payload.get("keep_alive") != 0 and payload.get("messages"):
                    self.check_vram()
            return resp

        return _guarded


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to `path` via temp file + flush + `os.fsync` + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp_path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _canonical_json_line(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _canonical_json_doc(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class WriterCheckpointManager:
    """Per-scenario atomic sealed checkpoint with SHA-256 hash chain and `--resume` verification."""

    def __init__(
        self,
        *,
        output_dir: Path,
        count: int,
        base_seed: int,
        private_seed_hex: str,
        writer_kind: str,
        writer_pin: PinnedWriterModelSpec = DEFAULT_WRITER_MODEL_PIN,
        short_circuit_dead_scenarios: bool = False,
        retry_form: str = DEFAULT_RETRY_FORM,
        goal_mode: str = DEFAULT_GOAL_MODE,
        constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT,
        checker_profile: str = DEFAULT_CHECKER_PROFILE,
        accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
        shape_plan: str = DEFAULT_SHAPE_PLAN,
        shape_plan_seed: int | None = None,
        presence_penalty: float | None = None,
        modelfile_parameters: Mapping[str, object] | None = None,
    ) -> None:
        if goal_mode not in VALID_GOAL_MODES:
            raise ValueError(f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {goal_mode!r}")
        if constraint_layout not in VALID_CONSTRAINT_LAYOUTS:
            raise ValueError(
                f"constraint_layout must be one of {sorted(VALID_CONSTRAINT_LAYOUTS)}, got {constraint_layout!r}"
            )
        if checker_profile not in VALID_CHECKER_PROFILES:
            raise ValueError(
                f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
            )
        if accepted_forms_line not in VALID_ACCEPTED_FORMS_LINES:
            raise ValueError(
                f"accepted_forms_line must be one of {sorted(VALID_ACCEPTED_FORMS_LINES)}, got {accepted_forms_line!r}"
            )
        if shape_plan not in VALID_SHAPE_PLANS:
            raise ValueError(
                f"shape_plan must be one of {sorted(VALID_SHAPE_PLANS)}, got {shape_plan!r}"
            )
        self.output_dir = output_dir
        self.public_path = output_dir / CHECKPOINT_FILENAME
        self.sealed_path = output_dir / "sealed_store" / SEALED_CHECKPOINT_FILENAME
        self.count = count
        self.base_seed = base_seed
        self.private_seed_hex = private_seed_hex
        self.writer_kind = writer_kind
        self.writer_pin = writer_pin
        self.short_circuit_dead_scenarios = bool(short_circuit_dead_scenarios)
        self.retry_form = str(retry_form)
        self.goal_mode = str(goal_mode)
        self.constraint_layout = str(constraint_layout)
        self.checker_profile = str(checker_profile)
        self.accepted_forms_line = str(accepted_forms_line)
        self.shape_plan = str(shape_plan)
        self.shape_plan_seed = int(shape_plan_seed) if shape_plan_seed is not None else None
        self.hard_constraints_sha256 = compute_hard_constraints_sha256(
            goal_mode=self.goal_mode,
            constraint_layout=self.constraint_layout,
            accepted_forms_line=self.accepted_forms_line,
            shape_plan=self.shape_plan,
        )
        self.presence_penalty = float(presence_penalty) if presence_penalty is not None else None
        self.modelfile_parameters: dict[str, object] = (
            dict(modelfile_parameters) if modelfile_parameters is not None else {}
        )

        self._pub_entries: list[dict[str, Any]] = []
        self._sealed_entries: list[dict[str, Any]] = []
        self._chain_head: str = CHECKPOINT_GENESIS_HASH

    def set_modelfile_parameters(self, params: Mapping[str, object] | None) -> None:
        self.modelfile_parameters = dict(params) if params is not None else {}

    @property
    def completed_count(self) -> int:
        return len(self._sealed_entries)

    @property
    def chain_head_sha256(self) -> str:
        return self._chain_head

    def _public_header(self) -> dict[str, object]:
        return {
            "schema_version": "udlab.checkpoint.v1",
            "count": self.count,
            "base_seed": self.base_seed,
            "writer_kind": self.writer_kind,
            "writer_model": self.writer_pin.ollama_tag,
            "writer_manifest_digest": self.writer_pin.manifest_digest,
            "short_circuit_dead_scenarios": self.short_circuit_dead_scenarios,
            "dead_scenario_mode": (
                "short_circuit"
                if self.short_circuit_dead_scenarios
                else "continue_other_rendering"
            ),
            "retry_form": self.retry_form,
            "goal_mode": self.goal_mode,
            "constraint_layout": self.constraint_layout,
            "accepted_forms_line": self.accepted_forms_line,
            "shape_plan": self.shape_plan,
            "shape_plan_seed": self.shape_plan_seed,
            "checker_profile": self.checker_profile,
            "hard_constraints_sha256": self.hard_constraints_sha256,
            "presence_penalty": self.presence_penalty,
            "modelfile_parameters": dict(self.modelfile_parameters),
        }

    def _sealed_header(self) -> dict[str, object]:
        return {
            **self._public_header(),
            "private_seed_hex": self.private_seed_hex,
            "writer_pin": self.writer_pin.to_dict(),
        }

    def _write_both_atomically(self) -> None:
        sealed_doc = {
            "header": self._sealed_header(),
            "scenarios_completed": len(self._sealed_entries),
            "chain_head_sha256": self._chain_head,
            "scenarios": self._sealed_entries,
        }
        pub_doc = {
            "header": self._public_header(),
            "scenarios_completed": len(self._pub_entries),
            "chain_head_sha256": self._chain_head,
            "scenarios": self._pub_entries,
        }
        _atomic_write_bytes(self.sealed_path, _canonical_json_doc(sealed_doc))
        _atomic_write_bytes(self.public_path, _canonical_json_doc(pub_doc))

    def initialize_fresh(self) -> None:
        """Write an initial empty checkpoint atomically at the start of a fresh build."""
        self._pub_entries = []
        self._sealed_entries = []
        self._chain_head = CHECKPOINT_GENESIS_HASH
        self._write_both_atomically()

    def append_scenario(
        self,
        *,
        scenario_index: int,
        pair: tuple[RenderedScenario, RenderedScenario] | None,
        call_records: Sequence[GenerationCallRecord],
        world: World | None = None,
    ) -> None:
        """Append a finished scenario (kept pair or refused scenario) and its generation call records to the checkpoint atomically."""
        if pair is not None:
            r0, r1 = pair
            w_obj = world or r0.world or r1.world
            if w_obj is not None:
                try:
                    check_rendered_prose(
                        r0.prose,
                        w_obj,
                        focal_agent=r0.focal_agent,
                        checker_profile=self.checker_profile,
                    )
                except RenderCheckError as exc:
                    raise sanitize_render_check_error_for_stderr(exc, r0.prose) from None
                try:
                    check_rendered_prose(
                        r1.prose,
                        w_obj,
                        focal_agent=r1.focal_agent,
                        checker_profile=self.checker_profile,
                    )
                except RenderCheckError as exc:
                    raise sanitize_render_check_error_for_stderr(exc, r1.prose) from None
            scen_id = r0.scenario_id
            focal_agents = [r0.focal_agent, r1.focal_agent]
            prose_sha256 = [
                _sha256_bytes(r0.prose.encode("utf-8")),
                _sha256_bytes(r1.prose.encode("utf-8")),
            ]
            r0_goal_source = (
                dict(r0.goal_source)
                if r0.goal_source is not None
                else ({ag: "model_text" for ag in w_obj.agents} if w_obj is not None else {})
            )
            r1_goal_source = (
                dict(r1.goal_source)
                if r1.goal_source is not None
                else ({ag: "model_text" for ag in w_obj.agents} if w_obj is not None else {})
            )
            rendering_0_dict: dict[str, Any] | None = {
                "rendering_index": r0.rendering_index,
                "focal_agent": r0.focal_agent,
                "prose": r0.prose,
                "attempt": r0.attempt,
                "temperature": r0.temperature,
                "min_p": r0.min_p,
                "presence_penalty": r0.presence_penalty,
                "seed": r0.seed,
                "goal_mode": r0.goal_mode,
                "constraint_layout": r0.constraint_layout,
                "goal_source": r0_goal_source,
                "sampling": {
                    "attempt": r0.attempt,
                    "temperature": r0.temperature,
                    "min_p": r0.min_p,
                    "seed": r0.seed,
                },
            }
            rendering_1_dict: dict[str, Any] | None = {
                "rendering_index": r1.rendering_index,
                "focal_agent": r1.focal_agent,
                "prose": r1.prose,
                "attempt": r1.attempt,
                "temperature": r1.temperature,
                "min_p": r1.min_p,
                "presence_penalty": r1.presence_penalty,
                "seed": r1.seed,
                "goal_mode": r1.goal_mode,
                "constraint_layout": r1.constraint_layout,
                "goal_source": r1_goal_source,
                "sampling": {
                    "attempt": r1.attempt,
                    "temperature": r1.temperature,
                    "min_p": r1.min_p,
                    "seed": r1.seed,
                },
            }
            kept_renderings_pub: list[dict[str, Any]] = [
                {
                    "rendering_index": r0.rendering_index,
                    "attempt": r0.attempt,
                    "temperature": r0.temperature,
                    "min_p": r0.min_p,
                    "presence_penalty": r0.presence_penalty,
                    "seed": r0.seed,
                    "goal_mode": r0.goal_mode,
                    "constraint_layout": r0.constraint_layout,
                    "goal_source": r0_goal_source,
                },
                {
                    "rendering_index": r1.rendering_index,
                    "attempt": r1.attempt,
                    "temperature": r1.temperature,
                    "min_p": r1.min_p,
                    "presence_penalty": r1.presence_penalty,
                    "seed": r1.seed,
                    "goal_mode": r1.goal_mode,
                    "constraint_layout": r1.constraint_layout,
                    "goal_source": r1_goal_source,
                },
            ]
            kept = True
        else:
            if world is None:
                raise ValueError("world is required when appending a refused scenario to checkpoint.")
            scen_id = world.scenario_id
            focal_agents = [world.agents[0], world.agents[1]]
            prose_sha256 = []
            rendering_0_dict = None
            rendering_1_dict = None
            kept_renderings_pub = []
            kept = False

        prev_hash = self._chain_head
        sealed_payload: dict[str, Any] = {
            "scenario_index": scenario_index,
            "scenario_id": scen_id,
            "kept": kept,
            "goal_mode": self.goal_mode,
            "constraint_layout": self.constraint_layout,
            "rendering_0": rendering_0_dict,
            "rendering_1": rendering_1_dict,
            "call_records": [rec.to_dict() for rec in call_records],
            "prev_hash": prev_hash,
        }
        sealed_entry_sha256 = _sha256_bytes(_canonical_json_line(sealed_payload).encode("utf-8"))

        pub_payload: dict[str, Any] = {
            "scenario_index": scenario_index,
            "kept": kept,
            "goal_mode": self.goal_mode,
            "constraint_layout": self.constraint_layout,
            "focal_agents": focal_agents,
            "prose_sha256": prose_sha256,
            "kept_renderings": kept_renderings_pub,
            "call_records": [
                {
                    "call_id": rec.call_id,
                    "call_index": rec.call_index,
                    "rendering_index": rec.rendering_index,
                    "attempt": rec.attempt,
                    "temperature": rec.temperature,
                    "min_p": rec.min_p,
                    "presence_penalty": rec.presence_penalty,
                    "seed": rec.seed,
                    "goal_mode": rec.goal_mode,
                    "constraint_layout": rec.constraint_layout,
                    "retry_form": rec.retry_form,
                    "checks_passed": rec.checks_passed,
                    "eval_count": rec.eval_count,
                    "prompt_eval_count": rec.prompt_eval_count,
                    "seconds": round(rec.seconds, 6),
                    "vram_peak_mib": rec.vram_peak_mib,
                }
                for rec in call_records
            ],
            "prev_hash": prev_hash,
        }
        chain_hash = _sha256_bytes(
            f"{prev_hash}:{_canonical_json_line(pub_payload)}:{sealed_entry_sha256}".encode("utf-8")
        )

        self._sealed_entries.append(
            {
                **sealed_payload,
                "sealed_entry_sha256": sealed_entry_sha256,
                "chain_hash": chain_hash,
            }
        )
        self._pub_entries.append(
            {
                **pub_payload,
                "chain_hash": chain_hash,
            }
        )
        self._chain_head = chain_hash
        self._write_both_atomically()

    def load_and_verify(
        self,
        *,
        worlds: Sequence[World],
    ) -> tuple[
        list[tuple[RenderedScenario, RenderedScenario]],
        list[GenerationCallRecord],
        str,
    ]:
        """Load public and sealed checkpoints, verify hash chain and prose checks, and return restored state."""
        if not self.public_path.is_file() or not self.sealed_path.is_file():
            raise ValueError(
                f"Cannot --resume: checkpoint files not found in '{self.output_dir}'."
            )
        try:
            pub_doc = json.loads(self.public_path.read_text(encoding="utf-8"))
            sealed_doc = json.loads(self.sealed_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Cannot --resume: checkpoint JSON is corrupt ({exc}).") from exc

        pub_header = pub_doc.get("header", {})
        sealed_header = sealed_doc.get("header", {})
        if (
            pub_header.get("count") != self.count
            or sealed_header.get("count") != self.count
            or pub_header.get("base_seed") != self.base_seed
            or sealed_header.get("base_seed") != self.base_seed
            or pub_header.get("writer_kind") != self.writer_kind
            or sealed_header.get("writer_kind") != self.writer_kind
            or pub_header.get("writer_manifest_digest") != self.writer_pin.manifest_digest
            or sealed_header.get("writer_manifest_digest") != self.writer_pin.manifest_digest
            or pub_header.get("goal_mode", DEFAULT_GOAL_MODE) != self.goal_mode
            or sealed_header.get("goal_mode", DEFAULT_GOAL_MODE) != self.goal_mode
            or pub_header.get("constraint_layout", DEFAULT_CONSTRAINT_LAYOUT) != self.constraint_layout
            or sealed_header.get("constraint_layout", DEFAULT_CONSTRAINT_LAYOUT) != self.constraint_layout
            or pub_header.get("accepted_forms_line", DEFAULT_ACCEPTED_FORMS_LINE) != self.accepted_forms_line
            or sealed_header.get("accepted_forms_line", DEFAULT_ACCEPTED_FORMS_LINE) != self.accepted_forms_line
            or pub_header.get("shape_plan", DEFAULT_SHAPE_PLAN) != self.shape_plan
            or sealed_header.get("shape_plan", DEFAULT_SHAPE_PLAN) != self.shape_plan
            or pub_header.get("shape_plan_seed") != self.shape_plan_seed
            or sealed_header.get("shape_plan_seed") != self.shape_plan_seed
            or pub_header.get("checker_profile", DEFAULT_CHECKER_PROFILE) != self.checker_profile
            or sealed_header.get("checker_profile", DEFAULT_CHECKER_PROFILE) != self.checker_profile
            or pub_header.get("hard_constraints_sha256", self.hard_constraints_sha256) != self.hard_constraints_sha256
            or sealed_header.get("hard_constraints_sha256", self.hard_constraints_sha256) != self.hard_constraints_sha256
            or pub_header.get("presence_penalty") != self.presence_penalty
            or sealed_header.get("presence_penalty") != self.presence_penalty
        ):
            raise ValueError(
                "Cannot --resume: checkpoint header (count, seed, writer_kind, goal_mode, constraint_layout, accepted_forms_line, shape_plan, shape_plan_seed, checker_profile, hard_constraints_sha256, presence_penalty, or writer_manifest_digest) mismatches requested run."
            )

        restored_private_seed = str(sealed_header.get("private_seed_hex") or "")
        if len(restored_private_seed) < 32:
            raise ValueError("Cannot --resume: invalid private_seed_hex in sealed checkpoint.")
        self.private_seed_hex = restored_private_seed

        pub_scenarios = pub_doc.get("scenarios")
        sealed_scenarios = sealed_doc.get("scenarios")
        if (
            not isinstance(pub_scenarios, list)
            or not isinstance(sealed_scenarios, list)
            or len(pub_scenarios) != len(sealed_scenarios)
            or pub_doc.get("scenarios_completed") != len(pub_scenarios)
            or sealed_doc.get("scenarios_completed") != len(sealed_scenarios)
            or len(sealed_scenarios) > len(worlds)
        ):
            raise ValueError("Cannot --resume: checkpoint scenario list is truncated or inconsistent.")

        restored_pairs: list[tuple[RenderedScenario, RenderedScenario]] = []
        restored_calls: list[GenerationCallRecord] = []
        running_prev = CHECKPOINT_GENESIS_HASH

        for idx, (pub_rec, sealed_rec) in enumerate(zip(pub_scenarios, sealed_scenarios, strict=True)):
            if (
                pub_rec.get("scenario_index") != idx
                or sealed_rec.get("scenario_index") != idx
                or pub_rec.get("prev_hash") != running_prev
                or sealed_rec.get("prev_hash") != running_prev
            ):
                raise ValueError(f"Cannot --resume: checkpoint hash chain broken at scenario index {idx}.")

            sealed_payload_check = {
                k: v for k, v in sealed_rec.items() if k not in ("sealed_entry_sha256", "chain_hash")
            }
            expected_sealed_sha = _sha256_bytes(_canonical_json_line(sealed_payload_check).encode("utf-8"))
            if sealed_rec.get("sealed_entry_sha256") != expected_sealed_sha:
                raise ValueError(f"Cannot --resume: sealed checkpoint entry digest mismatch at scenario {idx}.")

            pub_payload_check = {k: v for k, v in pub_rec.items() if k != "chain_hash"}
            expected_chain_hash = _sha256_bytes(
                f"{running_prev}:{_canonical_json_line(pub_payload_check)}:{expected_sealed_sha}".encode("utf-8")
            )
            if (
                pub_rec.get("chain_hash") != expected_chain_hash
                or sealed_rec.get("chain_hash") != expected_chain_hash
            ):
                raise ValueError(f"Cannot --resume: checkpoint chain_hash mismatch at scenario {idx}.")
            running_prev = expected_chain_hash

            world = worlds[idx]
            if sealed_rec.get("scenario_id") != world.scenario_id:
                raise ValueError(
                    f"Cannot --resume: checkpoint scenario_id {sealed_rec.get('scenario_id')!r} != {world.scenario_id!r}."
                )

            r0_dict = sealed_rec.get("rendering_0")
            r1_dict = sealed_rec.get("rendering_1")
            is_kept = bool(sealed_rec.get("kept", True)) and r0_dict is not None and r1_dict is not None
            if is_kept:
                assert isinstance(r0_dict, dict) and isinstance(r1_dict, dict)
                prose_0 = str(r0_dict["prose"])
                prose_1 = str(r1_dict["prose"])
                focal_0 = str(r0_dict["focal_agent"])
                focal_1 = str(r1_dict["focal_agent"])
                r0_goal_mode = str(r0_dict.get("goal_mode", self.goal_mode))
                r1_goal_mode = str(r1_dict.get("goal_mode", self.goal_mode))
                r0_constraint_layout = str(r0_dict.get("constraint_layout", self.constraint_layout))
                r1_constraint_layout = str(r1_dict.get("constraint_layout", self.constraint_layout))
                prompt_0 = (
                    str(r0_dict["writer_prompt"])
                    if "writer_prompt" in r0_dict
                    else format_writer_prompt(
                        world,
                        focal_0,
                        goal_mode=r0_goal_mode,
                        constraint_layout=r0_constraint_layout,
                        accepted_forms_line=self.accepted_forms_line,
                        shape_plan=self.shape_plan,
                        shape_plan_seed=self.shape_plan_seed,
                    )
                )
                prompt_1 = (
                    str(r1_dict["writer_prompt"])
                    if "writer_prompt" in r1_dict
                    else format_writer_prompt(
                        world,
                        focal_1,
                        goal_mode=r1_goal_mode,
                        constraint_layout=r1_constraint_layout,
                        accepted_forms_line=self.accepted_forms_line,
                        shape_plan=self.shape_plan,
                        shape_plan_seed=self.shape_plan_seed,
                    )
                )

                try:
                    check_rendered_prose(
                        prose_0,
                        world,
                        focal_agent=focal_0,
                        checker_profile=self.checker_profile,
                    )
                except RenderCheckError as exc:
                    raise sanitize_render_check_error_for_stderr(exc, prose_0) from None
                try:
                    check_rendered_prose(
                        prose_1,
                        world,
                        focal_agent=focal_1,
                        checker_profile=self.checker_profile,
                    )
                except RenderCheckError as exc:
                    raise sanitize_render_check_error_for_stderr(exc, prose_1) from None
                keys = compute_scenario_keys(world)

                r0_attempt = int(r0_dict.get("attempt", 0))
                r0_temp = float(
                    r0_dict["temperature"]
                    if "temperature" in r0_dict
                    else (ATTEMPT_0_TEMPERATURE if r0_attempt == 0 else RETRY_TEMPERATURE)
                )
                r0_min_p = (
                    float(r0_dict["min_p"])
                    if r0_dict.get("min_p") is not None
                    else (None if r0_attempt == 0 else RETRY_MIN_P)
                )
                r0_seed = (
                    int(r0_dict["seed"])
                    if "seed" in r0_dict
                    else derive_call_seed(int(world.seed), 0, r0_attempt)
                )
                r0_g_source = (
                    {str(k): str(v) for k, v in r0_dict["goal_source"].items()}
                    if isinstance(r0_dict.get("goal_source"), Mapping)
                    else {ag: "model_text" for ag in world.agents}
                )

                r1_attempt = int(r1_dict.get("attempt", 0))
                r1_temp = float(
                    r1_dict["temperature"]
                    if "temperature" in r1_dict
                    else (ATTEMPT_0_TEMPERATURE if r1_attempt == 0 else RETRY_TEMPERATURE)
                )
                r1_min_p = (
                    float(r1_dict["min_p"])
                    if r1_dict.get("min_p") is not None
                    else (None if r1_attempt == 0 else RETRY_MIN_P)
                )
                r1_seed = (
                    int(r1_dict["seed"])
                    if "seed" in r1_dict
                    else derive_call_seed(int(world.seed), 1, r1_attempt)
                )
                r1_g_source = (
                    {str(k): str(v) for k, v in r1_dict["goal_source"].items()}
                    if isinstance(r1_dict.get("goal_source"), Mapping)
                    else {ag: "model_text" for ag in world.agents}
                )

                restored_pairs.append(
                    (
                        RenderedScenario(
                            scenario_id=world.scenario_id,
                            rendering_index=0,
                            focal_agent=focal_0,
                            prose=prose_0,
                            writer_prompt=prompt_0,
                            keys=keys,
                            world=world,
                            attempt=r0_attempt,
                            temperature=r0_temp,
                            min_p=r0_min_p,
                            seed=r0_seed,
                            goal_mode=r0_goal_mode,
                            goal_source=r0_g_source,
                            presence_penalty=(
                                float(r0_dict["presence_penalty"])
                                if r0_dict.get("presence_penalty") is not None
                                else self.presence_penalty
                            ),
                            constraint_layout=r0_constraint_layout,
                        ),
                        RenderedScenario(
                            scenario_id=world.scenario_id,
                            rendering_index=1,
                            focal_agent=focal_1,
                            prose=prose_1,
                            writer_prompt=prompt_1,
                            keys=keys,
                            world=world,
                            attempt=r1_attempt,
                            temperature=r1_temp,
                            min_p=r1_min_p,
                            seed=r1_seed,
                            goal_mode=r1_goal_mode,
                            goal_source=r1_g_source,
                            presence_penalty=(
                                float(r1_dict["presence_penalty"])
                                if r1_dict.get("presence_penalty") is not None
                                else self.presence_penalty
                            ),
                            constraint_layout=r1_constraint_layout,
                        ),
                    )
                )

            for c_dict in sealed_rec.get("call_records", ()):
                restored_calls.append(
                    GenerationCallRecord(
                        call_id=str(c_dict["call_id"]),
                        call_index=int(c_dict["call_index"]),
                        scenario_id=str(c_dict["scenario_id"]),
                        rendering_index=int(c_dict["rendering_index"]),
                        focal_agent=str(c_dict["focal_agent"]),
                        operation=str(c_dict["operation"]),
                        model=str(c_dict["model"]),
                        manifest_digest=str(c_dict["manifest_digest"]),
                        model_layer_digest=str(c_dict["model_layer_digest"]),
                        licence_id=str(c_dict["licence_id"]),
                        prompt_sha256=str(c_dict["prompt_sha256"]),
                        prompt_tokens_estimate=int(c_dict["prompt_tokens_estimate"]),
                        prompt_tokens_exact=(
                            int(c_dict["prompt_tokens_exact"])
                            if c_dict.get("prompt_tokens_exact") is not None
                            else None
                        ),
                        prompt_eval_count=int(c_dict["prompt_eval_count"]),
                        eval_count=int(c_dict["eval_count"]),
                        thinking_words=int(c_dict["thinking_words"]),
                        num_predict=int(c_dict["num_predict"]),
                        num_ctx=int(c_dict["num_ctx"]),
                        max_num_ctx=int(c_dict["max_num_ctx"]),
                        think=bool(c_dict["think"]),
                        temperature=float(c_dict["temperature"]),
                        min_p=(
                            float(c_dict["min_p"])
                            if c_dict.get("min_p") is not None
                            else None
                        ),
                        done_reason=str(c_dict["done_reason"]),
                        seconds=float(c_dict["seconds"]),
                        vram_peak_mib=int(c_dict["vram_peak_mib"]),
                        vram_halt_mib=int(c_dict["vram_halt_mib"]),
                        grant_id=str(c_dict["grant_id"]),
                        top5_logprobs=tuple(c_dict.get("top5_logprobs") or ()),
                        checks_passed=bool(c_dict.get("checks_passed", True)),
                        refusal_reasons=tuple(str(x) for x in (c_dict.get("refusal_reasons") or ())),
                        check_id=(
                            str(c_dict["check_id"])
                            if c_dict.get("check_id") is not None
                            else None
                        ),
                        event_index=(
                            int(c_dict["event_index"])
                            if c_dict.get("event_index") is not None
                            else None
                        ),
                        event_kind=(
                            str(c_dict["event_kind"])
                            if c_dict.get("event_kind") is not None
                            else None
                        ),
                        failing_sentence_sha256=str(c_dict.get("failing_sentence_sha256") or ""),
                        failing_sentence_offset=(
                            int(c_dict["failing_sentence_offset"])
                            if c_dict.get("failing_sentence_offset") is not None
                            else None
                        ),
                        failing_sentence_length=(
                            int(c_dict["failing_sentence_length"])
                            if c_dict.get("failing_sentence_length") is not None
                            else None
                        ),
                        attempt=int(c_dict.get("attempt", 0)),
                        seed=int(c_dict.get("seed", 0)),
                        response_sha256=str(c_dict.get("response_sha256") or ""),
                        thinking_sha256=str(c_dict.get("thinking_sha256") or ""),
                        repair_line=str(c_dict.get("repair_line") or ""),
                        repair_line_sha256=str(c_dict.get("repair_line_sha256") or ""),
                        retry_form=str(c_dict.get("retry_form") or ""),
                        retry_fallback_reason=str(c_dict.get("retry_fallback_reason") or ""),
                        retry_unchanged_sentences=(
                            int(c_dict["retry_unchanged_sentences"])
                            if c_dict.get("retry_unchanged_sentences") is not None
                            else None
                        ),
                        retry_attempt0_sentences=(
                            int(c_dict["retry_attempt0_sentences"])
                            if c_dict.get("retry_attempt0_sentences") is not None
                            else None
                        ),
                        fault_check_ids=tuple(
                            str(x) for x in (c_dict.get("fault_check_ids") or ())
                        ),
                        goal_mode=str(c_dict.get("goal_mode", self.goal_mode)),
                        presence_penalty=(
                            float(c_dict["presence_penalty"])
                            if c_dict.get("presence_penalty") is not None
                            else self.presence_penalty
                        ),
                        constraint_layout=str(c_dict.get("constraint_layout", self.constraint_layout)),
                    )
                )

        if (
            pub_doc.get("chain_head_sha256") != running_prev
            or sealed_doc.get("chain_head_sha256") != running_prev
        ):
            raise ValueError("Cannot --resume: checkpoint chain_head_sha256 does not match end of chain.")

        self._pub_entries = [dict(r) for r in pub_scenarios]
        self._sealed_entries = [dict(r) for r in sealed_scenarios]
        self._chain_head = running_prev
        return restored_pairs, restored_calls, restored_private_seed


class OllamaWriter:
    """Real loopback Ollama writer adapter (`qwen3.6:35b`) with the same interface as `MockWriter`.

    Enforces:
    - Pinned model `qwen3.6:35b` verified against `PINNED_WRITER_MANIFEST_DIGEST` via `GET /api/tags`
      before the first `/api/chat` call (never pulls).
    - Loopback-only endpoint (`http://127.0.0.1:<port>`), optionally owning its own child
      `ollama serve` process and unloading (`keep_alive: 0`) on exit.
    - VRAM ceiling (`vram_halt_mib`, default `26000` MiB) killing the owned PID tree if exceeded.
    - `length_stop` refusal (`done_reason == 'length'`) and `max_num_ctx` refusal.
    - All prose checks (a)-(d) on every rendered scenario, recording any refusal with a reason.
    - Per-call telemetry written to `generations.jsonl` per design §6.8.
    """

    def __init__(
        self,
        *,
        model_pin: PinnedWriterModelSpec = DEFAULT_WRITER_MODEL_PIN,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        num_predict: int | None = None,
        max_num_ctx: int = DEFAULT_WRITER_MAX_NUM_CTX,
        think: bool | None = None,
        vram_halt_mib: int = DEFAULT_VRAM_HALT_MIB,
        grant_id: str | None = None,
        http_transport: OllamaHttpTransport | None = None,
        vram_probe: Callable[[], int] | None = None,
        halt_pid: int | None = None,
        pid_killer: Callable[[int], None] = kill_pid_tree,
        generations_path: Path | None = None,
        sealed_responses_path: Path | None = None,
        max_retries: int = 0,
        retry_form: str = DEFAULT_RETRY_FORM,
        multi_turn_retries: bool = False,
        short_circuit_dead_scenarios: bool = False,
        goal_mode: str = DEFAULT_GOAL_MODE,
        constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT,
        checker_profile: str = DEFAULT_CHECKER_PROFILE,
        accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
        shape_plan: str = DEFAULT_SHAPE_PLAN,
        shape_plan_seed: int | None = None,
        start_owned_server: bool | None = None,
        popen_factory: Callable[..., Any] | None = None,
        server_port: int | None = None,
        ollama_models_dir: Path | str | None = None,
        prompt_token_counter: PromptTokenCounter | None = None,
        presence_penalty: float | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        if presence_penalty is not None and (
            isinstance(presence_penalty, bool) or not isinstance(presence_penalty, (int, float))
        ):
            raise TypeError(f"presence_penalty must be a float or None, got {presence_penalty!r}")
        resolved_retry_form = "multi_turn" if multi_turn_retries else str(retry_form)
        if resolved_retry_form not in VALID_RETRY_FORMS:
            raise ValueError(
                f"retry_form must be one of {sorted(VALID_RETRY_FORMS)}, got {resolved_retry_form!r}"
            )
        if goal_mode not in VALID_GOAL_MODES:
            raise ValueError(
                f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {goal_mode!r}"
            )
        if constraint_layout not in VALID_CONSTRAINT_LAYOUTS:
            raise ValueError(
                f"constraint_layout must be one of {sorted(VALID_CONSTRAINT_LAYOUTS)}, got {constraint_layout!r}"
            )
        if checker_profile not in VALID_CHECKER_PROFILES:
            raise ValueError(
                f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
            )
        if accepted_forms_line not in VALID_ACCEPTED_FORMS_LINES:
            raise ValueError(
                f"accepted_forms_line must be one of {sorted(VALID_ACCEPTED_FORMS_LINES)}, got {accepted_forms_line!r}"
            )
        if shape_plan not in VALID_SHAPE_PLANS:
            raise ValueError(
                f"shape_plan must be one of {sorted(VALID_SHAPE_PLANS)}, got {shape_plan!r}"
            )
        self._retry_form: str = resolved_retry_form
        self._short_circuit_dead_scenarios: bool = bool(short_circuit_dead_scenarios)
        self._goal_mode: str = str(goal_mode)
        self._constraint_layout: str = str(constraint_layout)
        self._checker_profile: str = str(checker_profile)
        self._accepted_forms_line: str = str(accepted_forms_line)
        self._shape_plan: str = str(shape_plan)
        self._shape_plan_seed: int | None = (
            int(shape_plan_seed) if shape_plan_seed is not None else None
        )
        self._presence_penalty: float | None = (
            float(presence_penalty) if presence_penalty is not None else None
        )
        self._modelfile_parameters: dict[str, object] = {}
        self._last_goal_source: dict[str, str] = {}
        # Card ul: the exact counter (llama-tokenize on CPU against the pinned blob). When None (CPU tests with
        # fake transports) the bytes/3 estimate stands in for the decision.
        self._prompt_token_counter: PromptTokenCounter | None = prompt_token_counter
        resolved_think = bool(model_pin.think if think is None else think)
        resolved_num_predict = (
            int(num_predict)
            if num_predict is not None
            else (DEFAULT_WRITER_THINK_NUM_PREDICT if resolved_think else DEFAULT_WRITER_NUM_PREDICT)
        )
        if resolved_num_predict < 1:
            raise ValueError(f"num_predict must be >= 1, got {resolved_num_predict}")
        if max_num_ctx < NUM_CTX_STEP_TOKENS:
            raise ValueError(f"max_num_ctx must be >= {NUM_CTX_STEP_TOKENS}, got {max_num_ctx}")
        if max_num_ctx > DEFAULT_WRITER_MAX_NUM_CTX:
            raise MaxNumCtxRefusalError(
                f"REFUSED (MAX_NUM_CTX_CAP): max_num_ctx={max_num_ctx} exceeds the hard VRAM ceiling limit "
                f"{DEFAULT_WRITER_MAX_NUM_CTX}."
            )
        self._model_pin = replace(
            model_pin,
            num_predict=resolved_num_predict,
            max_num_ctx=int(max_num_ctx),
            think=resolved_think,
        )
        self._num_predict = resolved_num_predict
        self._max_num_ctx = int(max_num_ctx)
        self._think = resolved_think
        self._prompt_template = load_writer_prompt_template(
            goal_mode=self._goal_mode,
            constraint_layout=self._constraint_layout,
            accepted_forms_line=self._accepted_forms_line,
            shape_plan=self._shape_plan,
        )

        is_real_transport = http_transport is None or http_transport is default_ollama_http_transport
        resolved_grant = (grant_id or os.environ.get("UDLAB_GPU_GRANT_ID") or "").strip()
        if is_real_transport and not resolved_grant:
            raise GpuGrantRequiredError(
                "REFUSED (GPU_GRANT_REQUIRED): Refused to run OllamaWriter with live HTTP transport "
                "without an explicit GPU grant id (--grant-id or UDLAB_GPU_GRANT_ID)."
            )
        self._grant_id = resolved_grant or "test-transport-no-gpu"
        # Card ul: a live run sizes num_ctx from the exact count, so it needs the tokenizer (--llama-tokenize and
        # --writer-gguf, or UDLAB_LLAMA_TOKENIZE and UDLAB_WRITER_GGUF). A fake transport (CPU tests) may run
        # without one, on the bytes/3 estimate.
        if is_real_transport and prompt_token_counter is None:
            raise ExactCountRequiredError(
                "REFUSED (EXACT_COUNT_REQUIRED): Refused to run OllamaWriter with live HTTP transport without "
                "the exact prompt-token counter (--llama-tokenize and --writer-gguf, or UDLAB_LLAMA_TOKENIZE "
                "and UDLAB_WRITER_GGUF)."
            )

        raw_transport = http_transport if http_transport is not None else default_ollama_http_transport
        should_own_server = (
            bool(start_owned_server)
            if start_owned_server is not None
            else (http_transport is None)
        )
        self._owned_server: OwnedOllamaServer | None = None
        if should_own_server:
            self._owned_server = start_owned_ollama_server(
                http_transport=raw_transport,
                popen_factory=popen_factory,
                port=server_port,
                ollama_models_dir=ollama_models_dir,
                pid_killer=pid_killer,
            )
            active_url = self._owned_server.base_url
            resolved_halt_pid = self._owned_server.pid if halt_pid is None else halt_pid
        else:
            active_url = require_loopback_ollama_url(base_url)
            resolved_halt_pid = halt_pid

        try:
            self._base_url = require_loopback_ollama_url(active_url)
            resolved_vram_probe = (
                vram_probe
                if vram_probe is not None
                else (query_gpu_vram_peak_mib if is_real_transport else (lambda: 0))
            )
            self._gpu_guard = GpuGuardMonitor(
                grant_id=self._grant_id,
                vram_halt_mib=vram_halt_mib,
                vram_probe=resolved_vram_probe,
                halt_pid=resolved_halt_pid,
                pid_killer=pid_killer,
            )
            self._transport: OllamaHttpTransport = self._gpu_guard.wrap_transport(raw_transport)
            self._generations_path = generations_path
            self._sealed_responses_path = sealed_responses_path
            self._max_retries = int(max_retries)
            self._verified_local_digest = False
            self._call_records: list[GenerationCallRecord] = []
            self._sealed_responses: list[SealedResponseEntry] = []
            self._unload_records: list[OllamaUnloadRecord] = []
            self._refusals: list[ProseRefusalRecord] = []
            self._pending_sealed_failing_sentence: str | None = None
            self._pending_sealed_refusal_reasons: tuple[str, ...] = ()
        except Exception:
            if self._owned_server is not None:
                self._owned_server.stop()
            raise

    @property
    def model_pin(self) -> PinnedWriterModelSpec:
        return self._model_pin

    @property
    def ollama_tag(self) -> str:
        return self._model_pin.ollama_tag

    @property
    def manifest_digest(self) -> str:
        return self._model_pin.manifest_digest

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def num_predict(self) -> int:
        return self._num_predict

    @property
    def max_num_ctx(self) -> int:
        return self._max_num_ctx

    @property
    def think(self) -> bool:
        return self._think

    @property
    def vram_halt_mib(self) -> int:
        return self._gpu_guard.vram_halt_mib

    @property
    def peak_vram_mib(self) -> int:
        return self._gpu_guard.peak_vram_mib

    @property
    def grant_id(self) -> str:
        return self._grant_id

    @property
    def owned_server(self) -> OwnedOllamaServer | None:
        return self._owned_server

    @property
    def call_records(self) -> tuple[GenerationCallRecord, ...]:
        return tuple(self._call_records)

    @property
    def sealed_responses(self) -> tuple[SealedResponseEntry, ...]:
        return tuple(self._sealed_responses)

    @property
    def max_retries(self) -> int:
        return self._max_retries

    @property
    def retry_form(self) -> str:
        return self._retry_form

    @property
    def short_circuit_dead_scenarios(self) -> bool:
        return self._short_circuit_dead_scenarios

    @property
    def goal_mode(self) -> str:
        return self._goal_mode

    @property
    def constraint_layout(self) -> str:
        return self._constraint_layout

    @property
    def checker_profile(self) -> str:
        return self._checker_profile

    @property
    def accepted_forms_line(self) -> str:
        return self._accepted_forms_line

    @property
    def shape_plan(self) -> str:
        return self._shape_plan

    @property
    def shape_plan_seed(self) -> int | None:
        return self._shape_plan_seed

    @property
    def presence_penalty(self) -> float | None:
        return self._presence_penalty

    @property
    def modelfile_parameters(self) -> dict[str, object]:
        return dict(self._modelfile_parameters)

    @property
    def prompt_token_counter(self) -> PromptTokenCounter | None:
        return self._prompt_token_counter

    def _count_prompt_tokens_exact(self, messages: Sequence[Mapping[str, str]]) -> int | None:
        """Card ul: the exact count of `messages` as Ollama evaluates them, or None without a counter."""
        if self._prompt_token_counter is None:
            return None
        return count_prompt_tokens_exact(messages, think=self._think, counter=self._prompt_token_counter)

    def _count_repair_turn_tokens(self, repair_line: str, *, retry_form: str) -> int:
        """Card ul: the tokens a repair line adds to a retry prompt on top of the measured attempt-0 counts
        (prompt_eval_count + eval_count). With a counter, the exact count of the turn framing as the renderer
        emits it. Multi-turn: the assistant-turn header (which the attempt-0 count does not cover, since that
        prompt ends in the empty think block), the closing of the assistant turn and the new user turn, less one
        for the EOS token that eval_count counts but the retry does not re-send; checked exact (residual 0) on
        the 12 recorded multi-turn retries of writer-stub-3d and -10a. Single-turn: the line appended after a
        newline. Without a counter, the bytes/3 estimate of the line."""
        if self._prompt_token_counter is None:
            return estimate_prompt_tokens(repair_line)
        if retry_form == "multi_turn":
            framed = (
                f"{OLLAMA_QWEN35_IM_START}assistant\n{OLLAMA_QWEN35_IM_END}\n"
                f"{OLLAMA_QWEN35_IM_START}user\n{repair_line.strip()}{OLLAMA_QWEN35_IM_END}\n"
            )
            return int(self._prompt_token_counter(framed)) - 1
        return int(self._prompt_token_counter(f"\n{repair_line}"))

    @property
    def unload_records(self) -> tuple[OllamaUnloadRecord, ...]:
        return tuple(self._unload_records)

    @property
    def refusals(self) -> tuple[ProseRefusalRecord, ...]:
        return tuple(self._refusals)

    def restore_call_records(self, records: Sequence[GenerationCallRecord]) -> None:
        """Restore checkpointed `GenerationCallRecord` entries on `--resume` and rewrite `generations.jsonl`."""
        self._call_records = list(records)
        if self._generations_path is not None:
            self._generations_path.parent.mkdir(parents=True, exist_ok=True)
            lines = "".join(_canonical_json_line(r.to_dict()) + "\n" for r in self._call_records)
            _atomic_write_bytes(self._generations_path, lines.encode("utf-8"))

    def _append_generation_record(
        self,
        rec: GenerationCallRecord,
        *,
        response_text: str | None = None,
        thinking_text: str = "",
    ) -> None:
        self._call_records.append(rec)
        if self._generations_path is not None:
            self._generations_path.parent.mkdir(parents=True, exist_ok=True)
            with self._generations_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(_canonical_json_line(rec.to_dict()) + "\n")
        if response_text is not None:
            sealed_entry = SealedResponseEntry(
                call_id=rec.call_id,
                call_index=rec.call_index,
                scenario_id=rec.scenario_id,
                rendering_index=rec.rendering_index,
                focal_agent=rec.focal_agent,
                attempt=rec.attempt,
                seed=rec.seed,
                temperature=rec.temperature,
                min_p=rec.min_p,
                retry_form=rec.retry_form,
                response_text=response_text,
                thinking_text=thinking_text,
                response_sha256=rec.response_sha256,
                thinking_sha256=rec.thinking_sha256,
                checks_passed=rec.checks_passed,
                check_id=rec.check_id,
                event_index=rec.event_index,
                event_kind=rec.event_kind,
                failing_sentence=self._pending_sealed_failing_sentence,
                failing_sentence_sha256=rec.failing_sentence_sha256,
                failing_sentence_offset=rec.failing_sentence_offset,
                failing_sentence_length=rec.failing_sentence_length,
                refusal_reasons=self._pending_sealed_refusal_reasons,
                goal_mode=rec.goal_mode,
                presence_penalty=rec.presence_penalty,
                constraint_layout=rec.constraint_layout,
            )
            self._pending_sealed_failing_sentence = None
            self._pending_sealed_refusal_reasons = ()
            self._sealed_responses.append(sealed_entry)
            if self._sealed_responses_path is not None:
                append_sealed_response(self._sealed_responses_path, sealed_entry)

    def _ensure_verified(self) -> None:
        if not self._verified_local_digest:
            verify_local_ollama_model_digest(
                base_url=self._base_url,
                ollama_tag=self.ollama_tag,
                expected_digest=self.manifest_digest,
                http_transport=self._transport,
            )
            self._modelfile_parameters = query_ollama_model_parameters(
                base_url=self._base_url,
                ollama_tag=self.ollama_tag,
                http_transport=self._transport,
            )
            self._verified_local_digest = True

    def _chat_render(
        self,
        *,
        world: World,
        scenario_id: str,
        rendering_index: int,
        focal_agent: str,
        prompt_text: str,
        allow_refusal: bool = False,
    ) -> str | None:
        self._ensure_verified()
        messages = [
            {
                "role": "user",
                "content": prompt_text,
            }
        ]
        prompt_sha = _sha256_bytes(_canonical_json_line(messages).encode("utf-8"))
        # Card ul: the bytes/3 estimate is a cheap pre-filter figure and is recorded as before; when a tokenizer
        # is configured, the exact count of the chat-templated prompt (as Ollama renders and llama-server
        # tokenises it) decides `num_ctx` and the cap check. Without one the estimate stands in.
        prompt_tokens_estimate = estimate_prompt_tokens(messages)
        prompt_tokens_exact = self._count_prompt_tokens_exact(messages)
        decision_tokens = prompt_tokens_exact if prompt_tokens_exact is not None else prompt_tokens_estimate
        decision_basis = "exact" if prompt_tokens_exact is not None else "estimated"
        num_ctx = decide_num_ctx(
            decision_tokens,
            self._num_predict,
            max_num_ctx=self._max_num_ctx,
            margin=NUM_CTX_MARGIN_TOKENS,
            step=NUM_CTX_STEP_TOKENS,
        )

        base_seed = int(world.seed)

        if not prompt_fits_num_ctx_cap(
            decision_tokens, self._num_predict, self._max_num_ctx, margin=NUM_CTX_MARGIN_TOKENS
        ):
            # Card ul: an over-cap rendering is refused with its own check id and the run continues; nothing
            # is raised unless the caller forbids refusal.
            needed = decision_tokens + self._num_predict + NUM_CTX_MARGIN_TOKENS
            call_index = len(self._call_records) + 1
            call_id = f"{scenario_id}:r{rendering_index}:call_{call_index:04d}"
            reason_msg = (
                f"Writer call '{call_id}' needs {needed} tokens "
                f"({decision_basis} prompt_tokens={decision_tokens} + num_predict={self._num_predict} + "
                f"margin={NUM_CTX_MARGIN_TOKENS}), which exceeds max_num_ctx={self._max_num_ctx}; "
                f"rendering refused ({CTX_OVER_CAP_CHECK_ID}), the run continues."
            )
            rec = GenerationCallRecord(
                call_id=call_id,
                call_index=call_index,
                scenario_id=scenario_id,
                rendering_index=rendering_index,
                focal_agent=focal_agent,
                operation="render_scenario",
                model=self.ollama_tag,
                manifest_digest=self.manifest_digest,
                model_layer_digest=self._model_pin.model_layer_digest,
                licence_id=self._model_pin.licence_id,
                prompt_sha256=prompt_sha,
                prompt_tokens_estimate=prompt_tokens_estimate,
                prompt_tokens_exact=prompt_tokens_exact,
                prompt_eval_count=0,
                eval_count=0,
                thinking_words=0,
                num_predict=self._num_predict,
                num_ctx=round_up_num_ctx(needed, step=NUM_CTX_STEP_TOKENS),
                max_num_ctx=self._max_num_ctx,
                think=self._think,
                temperature=ATTEMPT_0_TEMPERATURE,
                min_p=None,
                done_reason=CTX_OVER_CAP_CHECK_ID,
                seconds=0.0,
                vram_peak_mib=self._gpu_guard.peak_vram_mib,
                vram_halt_mib=self._gpu_guard.vram_halt_mib,
                grant_id=self._grant_id,
                checks_passed=False,
                refusal_reasons=(format_non_sealed_refusal_reason(check_id=CTX_OVER_CAP_CHECK_ID),),
                check_id=CTX_OVER_CAP_CHECK_ID,
                attempt=0,
                seed=derive_call_seed(base_seed, rendering_index, 0),
                fault_check_ids=(CTX_OVER_CAP_CHECK_ID,),
                goal_mode=self._goal_mode,
                presence_penalty=self._presence_penalty,
                constraint_layout=self._constraint_layout,
            )
            self._append_generation_record(rec)
            self._refusals.append(
                ProseRefusalRecord(
                    scenario_id=scenario_id,
                    rendering_index=rendering_index,
                    focal_agent=focal_agent,
                    check_id=CTX_OVER_CAP_CHECK_ID,
                    reason=reason_msg,
                )
            )
            if allow_refusal:
                return None
            raise CtxOverCapRefusalError(reason_msg)

        chat_url = f"{self._base_url}/api/chat"
        last_exc: RenderCheckError | None = None
        attempt_0_content: str | None = None
        attempt_0_response_sha256: str = ""
        attempt_0_eval_pair: tuple[int, int] = (0, 0)

        for attempt in range(self._max_retries + 1):
            call_index = len(self._call_records) + 1
            call_id = f"{scenario_id}:r{rendering_index}:call_{call_index:04d}"
            call_seed = derive_call_seed(base_seed, rendering_index, attempt)
            call_temp = ATTEMPT_0_TEMPERATURE if attempt == 0 else RETRY_TEMPERATURE
            call_min_p: float | None = None if attempt == 0 else RETRY_MIN_P
            if attempt > 0 and last_exc is not None:
                p0_tokens = (
                    attempt_0_eval_pair[0]
                    if attempt_0_eval_pair[0] > 0
                    else (prompt_tokens_exact if prompt_tokens_exact is not None else prompt_tokens_estimate)
                )
                if self._retry_form == "multi_turn":
                    mt_repair_line = format_repair_retry_line(last_exc, retry_form="multi_turn")
                    mt_repair_tokens = self._count_repair_turn_tokens(mt_repair_line, retry_form="multi_turn")
                    e0_tokens = (
                        attempt_0_eval_pair[1]
                        if attempt_0_eval_pair[0] > 0
                        else estimate_prompt_tokens(attempt_0_content or "")
                    )
                    multiturn_need = (
                        p0_tokens + e0_tokens + mt_repair_tokens + self._num_predict + NUM_CTX_MARGIN_TOKENS
                    )
                    if multiturn_need <= self._max_num_ctx:
                        if (
                            attempt_0_content is None
                            or not attempt_0_response_sha256
                            or _sha256_bytes(attempt_0_content.encode("utf-8")) != attempt_0_response_sha256
                        ):
                            raise AssertionError(
                                "Multi-turn retry assistant turn is not byte-identical to the sealed attempt-0 response."
                            )
                        if self._sealed_responses:
                            sealed_a0 = next(
                                (
                                    sr
                                    for sr in reversed(self._sealed_responses)
                                    if sr.scenario_id == scenario_id
                                    and sr.rendering_index == rendering_index
                                    and sr.attempt == 0
                                ),
                                None,
                            )
                            if (
                                sealed_a0 is None
                                or sealed_a0.response_sha256 != attempt_0_response_sha256
                                or _sha256_bytes(attempt_0_content.encode("utf-8")) != sealed_a0.response_sha256
                            ):
                                raise AssertionError(
                                    "Multi-turn retry assistant turn sha256 does not match sealed_store attempt-0 response_sha256."
                                )
                        retry_form = "multi_turn"
                        retry_fallback_reason = ""
                        repair_line = mt_repair_line
                        repair_line_sha = _sha256_bytes(repair_line.encode("utf-8"))
                        attempt_messages = [
                            {
                                "role": "user",
                                "content": prompt_text,
                            },
                            {
                                "role": "assistant",
                                "content": attempt_0_content,
                            },
                            {
                                "role": "user",
                                "content": repair_line,
                            },
                        ]
                        attempt_prompt_exact = None
                        attempt_num_ctx = decide_num_ctx(
                            p0_tokens + e0_tokens + mt_repair_tokens,
                            self._num_predict,
                            max_num_ctx=self._max_num_ctx,
                            margin=NUM_CTX_MARGIN_TOKENS,
                            step=NUM_CTX_STEP_TOKENS,
                        )
                    else:
                        retry_form = "single_turn"
                        repair_line = format_repair_retry_line(last_exc, retry_form="single_turn")
                        repair_line_sha = _sha256_bytes(repair_line.encode("utf-8"))
                        st_repair_tokens = self._count_repair_turn_tokens(repair_line, retry_form="single_turn")
                        retry_fallback_reason = (
                            f"multiturn_need_exceeds_max_num_ctx: need={multiturn_need} "
                            f"(prompt_eval_count={p0_tokens} + eval_count={e0_tokens} + "
                            f"repair_tokens={mt_repair_tokens} + num_predict={self._num_predict} + "
                            f"margin={NUM_CTX_MARGIN_TOKENS}) > max_num_ctx={self._max_num_ctx}"
                        )
                        single_turn_prompt = f"{prompt_text.rstrip('\n')}\n{repair_line}"
                        attempt_messages = [
                            {
                                "role": "user",
                                "content": single_turn_prompt,
                            }
                        ]
                        attempt_prompt_exact = self._count_prompt_tokens_exact(attempt_messages)
                        single_turn_tokens = (
                            attempt_prompt_exact
                            if attempt_prompt_exact is not None
                            else (p0_tokens + st_repair_tokens)
                        )
                        attempt_num_ctx = decide_num_ctx(
                            single_turn_tokens,
                            self._num_predict,
                            max_num_ctx=self._max_num_ctx,
                            margin=NUM_CTX_MARGIN_TOKENS,
                            step=NUM_CTX_STEP_TOKENS,
                        )
                else:
                    retry_form = "single_turn"
                    retry_fallback_reason = ""
                    repair_line = format_repair_retry_line(last_exc, retry_form="single_turn")
                    repair_line_sha = _sha256_bytes(repair_line.encode("utf-8"))
                    st_repair_tokens = self._count_repair_turn_tokens(repair_line, retry_form="single_turn")
                    single_turn_prompt = f"{prompt_text.rstrip('\n')}\n{repair_line}"
                    attempt_messages = [
                        {
                            "role": "user",
                            "content": single_turn_prompt,
                        }
                    ]
                    attempt_prompt_exact = self._count_prompt_tokens_exact(attempt_messages)
                    single_turn_tokens = (
                        attempt_prompt_exact
                        if attempt_prompt_exact is not None
                        else (p0_tokens + st_repair_tokens)
                    )
                    attempt_num_ctx = decide_num_ctx(
                        single_turn_tokens,
                        self._num_predict,
                        max_num_ctx=self._max_num_ctx,
                        margin=NUM_CTX_MARGIN_TOKENS,
                        step=NUM_CTX_STEP_TOKENS,
                    )
            else:
                repair_line = ""
                repair_line_sha = ""
                retry_form = ""
                retry_fallback_reason = ""
                attempt_messages = [
                    {
                        "role": "user",
                        "content": prompt_text,
                    }
                ]
                attempt_prompt_exact = prompt_tokens_exact
                attempt_num_ctx = num_ctx
            attempt_prompt_sha = _sha256_bytes(_canonical_json_line(attempt_messages).encode("utf-8"))
            attempt_prompt_est = estimate_prompt_tokens(attempt_messages)
            if attempt == 0:
                call_options: dict[str, Any] = {
                    "temperature": 0,
                    "seed": call_seed,
                    "num_predict": self._num_predict,
                    "num_ctx": attempt_num_ctx,
                }
            else:
                call_options = {
                    "temperature": RETRY_TEMPERATURE,
                    "min_p": RETRY_MIN_P,
                    "seed": call_seed,
                    "num_predict": self._num_predict,
                    "num_ctx": attempt_num_ctx,
                }
            if self._presence_penalty is not None:
                call_options["presence_penalty"] = self._presence_penalty
            payload: dict[str, Any] = {
                "model": self.ollama_tag,
                "messages": attempt_messages,
                "think": self._think,
                "stream": False,
                "options": call_options,
            }
            t0 = time.perf_counter()
            resp = self._transport("POST", chat_url, payload)
            wall_s = max(0.0, time.perf_counter() - t0)

            msg = resp.get("message")
            if not isinstance(msg, dict):
                msg = {}
            content = normalize_prose_line_endings(str(msg.get("content") or "").strip())
            thinking_text = normalize_prose_line_endings(str(msg.get("thinking") or ""))
            done_reason = str(resp.get("done_reason") or "stop").strip()
            resp_sha, think_sha = compute_sealed_response_digests(content, thinking_text)

            raw_eval = resp.get("eval_count")
            eval_count = (
                raw_eval
                if isinstance(raw_eval, int) and not isinstance(raw_eval, bool) and raw_eval >= 0
                else len(content.split())
            )
            raw_prompt_eval = resp.get("prompt_eval_count")
            prompt_eval_count = (
                raw_prompt_eval
                if isinstance(raw_prompt_eval, int) and not isinstance(raw_prompt_eval, bool) and raw_prompt_eval >= 0
                else 0
            )
            thinking_words = len(thinking_text.split()) if thinking_text.strip() else 0
            raw_logprobs = resp.get("logprobs")
            top5_logprobs = _sanitize_non_sealed_logprobs(raw_logprobs)
            if attempt == 0:
                attempt_0_content = content
                attempt_0_response_sha256 = resp_sha
                attempt_0_eval_pair = (prompt_eval_count, eval_count)
                retry_unchanged: int | None = None
                retry_attempt0_total: int | None = None
            else:
                retry_unchanged, retry_attempt0_total = _count_unchanged_sentences(
                    attempt_0_content or "", content
                )

            if done_reason == "length":
                reason_msg = (
                    f"Writer call '{call_id}' stopped with done_reason='length' "
                    f"(num_predict={self._num_predict}, eval_count={eval_count})."
                )
                rec = GenerationCallRecord(
                    call_id=call_id,
                    call_index=call_index,
                    scenario_id=scenario_id,
                    rendering_index=rendering_index,
                    focal_agent=focal_agent,
                    operation="render_scenario",
                    model=self.ollama_tag,
                    manifest_digest=self.manifest_digest,
                    model_layer_digest=self._model_pin.model_layer_digest,
                    licence_id=self._model_pin.licence_id,
                    prompt_sha256=attempt_prompt_sha,
                    prompt_tokens_estimate=attempt_prompt_est,
                    prompt_tokens_exact=attempt_prompt_exact,
                    prompt_eval_count=prompt_eval_count,
                    eval_count=eval_count,
                    thinking_words=thinking_words,
                    num_predict=self._num_predict,
                    num_ctx=attempt_num_ctx,
                    max_num_ctx=self._max_num_ctx,
                    think=self._think,
                    temperature=call_temp,
                    min_p=call_min_p,
                    done_reason=done_reason,
                    seconds=wall_s,
                    vram_peak_mib=self._gpu_guard.peak_vram_mib,
                    vram_halt_mib=self._gpu_guard.vram_halt_mib,
                    grant_id=self._grant_id,
                    top5_logprobs=top5_logprobs,
                    checks_passed=False,
                    refusal_reasons=(format_non_sealed_refusal_reason(check_id="length_stop"),),
                    check_id="length_stop",
                    attempt=attempt,
                    seed=call_seed,
                    response_sha256=resp_sha,
                    thinking_sha256=think_sha,
                    repair_line=repair_line,
                    repair_line_sha256=repair_line_sha,
                    retry_form=retry_form,
                    retry_fallback_reason=retry_fallback_reason,
                    retry_unchanged_sentences=retry_unchanged,
                    retry_attempt0_sentences=retry_attempt0_total,
                    fault_check_ids=("length_stop",),
                    goal_mode=self._goal_mode,
                    presence_penalty=self._presence_penalty,
                    constraint_layout=self._constraint_layout,
                )
                self._pending_sealed_failing_sentence = None
                self._pending_sealed_refusal_reasons = (f"length_stop: {reason_msg}",)
                self._append_generation_record(
                    rec,
                    response_text=content,
                    thinking_text=thinking_text,
                )
                self._refusals.append(
                    ProseRefusalRecord(
                        scenario_id=scenario_id,
                        rendering_index=rendering_index,
                        focal_agent=focal_agent,
                        check_id="length_stop",
                        reason=reason_msg,
                    )
                )
                raise LengthStopRefusalError(reason_msg)

            try:
                check_rendered_prose(
                    content,
                    world,
                    focal_agent=focal_agent,
                    goal_mode=self._goal_mode,
                    checker_profile=self._checker_profile,
                )
            except RenderCheckError as exc:
                last_exc = exc
                faults = collect_prose_faults(
                    content,
                    world,
                    focal_agent=focal_agent,
                    goal_mode=self._goal_mode,
                    checker_profile=self._checker_profile,
                )
                fault_ids = tuple(dict.fromkeys(f.check_id for f in faults)) or (
                    (exc.check_id,) if exc.check_id in VALID_FAULT_CHECK_IDS else ()
                )
                raw_fail_sent = _resolve_failing_sentence_in_raw_response(
                    content,
                    exc.failing_sentence,
                    world=world,
                )
                fail_sha, fail_off, fail_len = locate_failing_sentence_in_response(
                    content, raw_fail_sent
                )
                non_sealed_reason = format_non_sealed_refusal_reason(
                    check_id=exc.check_id,
                    event_index=exc.event_index,
                    event_kind=exc.event_kind,
                    failing_sentence_sha256=fail_sha,
                    failing_sentence_offset=fail_off,
                    failing_sentence_length=fail_len,
                )
                full_sealed_reason = f"{exc.check_id}: {exc.reason}"
                rec = GenerationCallRecord(
                    call_id=call_id,
                    call_index=call_index,
                    scenario_id=scenario_id,
                    rendering_index=rendering_index,
                    focal_agent=focal_agent,
                    operation="render_scenario",
                    model=self.ollama_tag,
                    manifest_digest=self.manifest_digest,
                    model_layer_digest=self._model_pin.model_layer_digest,
                    licence_id=self._model_pin.licence_id,
                    prompt_sha256=attempt_prompt_sha,
                    prompt_tokens_estimate=attempt_prompt_est,
                    prompt_tokens_exact=attempt_prompt_exact,
                    prompt_eval_count=prompt_eval_count,
                    eval_count=eval_count,
                    thinking_words=thinking_words,
                    num_predict=self._num_predict,
                    num_ctx=attempt_num_ctx,
                    max_num_ctx=self._max_num_ctx,
                    think=self._think,
                    temperature=call_temp,
                    min_p=call_min_p,
                    done_reason=done_reason,
                    seconds=wall_s,
                    vram_peak_mib=self._gpu_guard.peak_vram_mib,
                    vram_halt_mib=self._gpu_guard.vram_halt_mib,
                    grant_id=self._grant_id,
                    top5_logprobs=top5_logprobs,
                    checks_passed=False,
                    refusal_reasons=(non_sealed_reason,),
                    check_id=exc.check_id,
                    event_index=exc.event_index,
                    event_kind=exc.event_kind,
                    failing_sentence_sha256=fail_sha,
                    failing_sentence_offset=fail_off,
                    failing_sentence_length=fail_len,
                    attempt=attempt,
                    seed=call_seed,
                    response_sha256=resp_sha,
                    thinking_sha256=think_sha,
                    repair_line=repair_line,
                    repair_line_sha256=repair_line_sha,
                    retry_form=retry_form,
                    retry_fallback_reason=retry_fallback_reason,
                    retry_unchanged_sentences=retry_unchanged,
                    retry_attempt0_sentences=retry_attempt0_total,
                    fault_check_ids=fault_ids,
                    goal_mode=self._goal_mode,
                    presence_penalty=self._presence_penalty,
                    constraint_layout=self._constraint_layout,
                )
                self._pending_sealed_failing_sentence = raw_fail_sent
                self._pending_sealed_refusal_reasons = (full_sealed_reason,)
                self._append_generation_record(
                    rec,
                    response_text=content,
                    thinking_text=thinking_text,
                )
                self._refusals.append(
                    ProseRefusalRecord(
                        scenario_id=scenario_id,
                        rendering_index=rendering_index,
                        focal_agent=focal_agent,
                        check_id=exc.check_id,
                        reason=str(exc),
                        failing_sentence=raw_fail_sent,
                        event_index=exc.event_index,
                        event_kind=exc.event_kind,
                        failing_sentence_sha256=fail_sha,
                        failing_sentence_offset=fail_off,
                        failing_sentence_length=fail_len,
                    )
                )
                if attempt < self._max_retries:
                    continue
                if allow_refusal:
                    return None
                raise sanitize_render_check_error_for_stderr(exc, content, world=world) from None

            if self._goal_mode == "splice":
                splice_res = splice_goal_tokens(content, world)
                stored_prose = splice_res.expanded_prose
                self._last_goal_source = dict(splice_res.goal_source)
            else:
                stored_prose = content
                self._last_goal_source = {ag: "model_text" for ag in world.agents}

            rec = GenerationCallRecord(
                call_id=call_id,
                call_index=call_index,
                scenario_id=scenario_id,
                rendering_index=rendering_index,
                focal_agent=focal_agent,
                operation="render_scenario",
                model=self.ollama_tag,
                manifest_digest=self.manifest_digest,
                model_layer_digest=self._model_pin.model_layer_digest,
                licence_id=self._model_pin.licence_id,
                prompt_sha256=attempt_prompt_sha,
                prompt_tokens_estimate=attempt_prompt_est,
                prompt_tokens_exact=attempt_prompt_exact,
                prompt_eval_count=prompt_eval_count,
                eval_count=eval_count,
                thinking_words=thinking_words,
                num_predict=self._num_predict,
                num_ctx=attempt_num_ctx,
                max_num_ctx=self._max_num_ctx,
                think=self._think,
                temperature=call_temp,
                min_p=call_min_p,
                done_reason=done_reason,
                seconds=wall_s,
                vram_peak_mib=self._gpu_guard.peak_vram_mib,
                vram_halt_mib=self._gpu_guard.vram_halt_mib,
                grant_id=self._grant_id,
                top5_logprobs=top5_logprobs,
                checks_passed=True,
                refusal_reasons=(),
                attempt=attempt,
                seed=call_seed,
                response_sha256=resp_sha,
                thinking_sha256=think_sha,
                repair_line=repair_line,
                repair_line_sha256=repair_line_sha,
                retry_form=retry_form,
                retry_fallback_reason=retry_fallback_reason,
                retry_unchanged_sentences=retry_unchanged,
                retry_attempt0_sentences=retry_attempt0_total,
                goal_mode=self._goal_mode,
                presence_penalty=self._presence_penalty,
                constraint_layout=self._constraint_layout,
            )
            self._append_generation_record(rec, response_text=content, thinking_text=thinking_text)
            return stored_prose

        if allow_refusal:
            return None
        assert last_exc is not None
        raise last_exc

    def render_scenario_pair(
        self,
        world: World,
        *,
        allow_refusal: bool = False,
        short_circuit_dead_scenarios: bool | None = None,
        scenario_shape_plan: Sequence[Mapping[str, Any] | str] | None = None,
    ) -> tuple[RenderedScenario, RenderedScenario] | None:
        """Render `world` twice via `qwen3.6:35b`, run all prose checks (a)-(d), and verify key invariance."""
        should_short_circuit = (
            self._short_circuit_dead_scenarios
            if short_circuit_dead_scenarios is None
            else bool(short_circuit_dead_scenarios)
        )
        focal_0 = world.agents[0]
        focal_1 = world.agents[1]

        prompt_0 = format_writer_prompt(
            world,
            focal_0,
            self._prompt_template,
            goal_mode=self._goal_mode,
            constraint_layout=self._constraint_layout,
            accepted_forms_line=self._accepted_forms_line,
            shape_plan=self._shape_plan,
            scenario_shape_plan=scenario_shape_plan,
            shape_plan_seed=self._shape_plan_seed,
        )
        prompt_1 = format_writer_prompt(
            world,
            focal_1,
            self._prompt_template,
            goal_mode=self._goal_mode,
            constraint_layout=self._constraint_layout,
            accepted_forms_line=self._accepted_forms_line,
            shape_plan=self._shape_plan,
            scenario_shape_plan=scenario_shape_plan,
            shape_plan_seed=self._shape_plan_seed,
        )

        prose_0 = self._chat_render(
            world=world,
            scenario_id=world.scenario_id,
            rendering_index=0,
            focal_agent=focal_0,
            prompt_text=prompt_0,
            allow_refusal=allow_refusal,
        )
        goal_source_0 = dict(self._last_goal_source) if prose_0 is not None else {}
        rec_0 = self._call_records[-1] if prose_0 is not None and self._call_records else None
        if prose_0 is None and should_short_circuit:
            return None

        prose_1 = self._chat_render(
            world=world,
            scenario_id=world.scenario_id,
            rendering_index=1,
            focal_agent=focal_1,
            prompt_text=prompt_1,
            allow_refusal=allow_refusal,
        )
        goal_source_1 = dict(self._last_goal_source) if prose_1 is not None else {}
        rec_1 = self._call_records[-1] if prose_1 is not None and self._call_records else None
        if prose_0 is None or prose_1 is None:
            return None

        keys_0 = compute_scenario_keys(_reconstruct_world_from_writer_prompt(world, prompt_0))
        keys_1 = compute_scenario_keys(_reconstruct_world_from_writer_prompt(world, prompt_1))
        if keys_0 != keys_1:
            raise AssertionError("Perspective-flip invariance violated: keys differ between renderings.")

        return (
            RenderedScenario(
                scenario_id=world.scenario_id,
                rendering_index=0,
                focal_agent=focal_0,
                prose=prose_0,
                writer_prompt=prompt_0,
                keys=keys_0,
                world=world,
                attempt=rec_0.attempt if rec_0 is not None else 0,
                temperature=rec_0.temperature if rec_0 is not None else ATTEMPT_0_TEMPERATURE,
                min_p=rec_0.min_p if rec_0 is not None else None,
                seed=rec_0.seed if rec_0 is not None else derive_call_seed(int(world.seed), 0, 0),
                goal_mode=self._goal_mode,
                goal_source=goal_source_0,
                presence_penalty=self._presence_penalty,
                constraint_layout=self._constraint_layout,
            ),
            RenderedScenario(
                scenario_id=world.scenario_id,
                rendering_index=1,
                focal_agent=focal_1,
                prose=prose_1,
                writer_prompt=prompt_1,
                keys=keys_1,
                world=world,
                attempt=rec_1.attempt if rec_1 is not None else 0,
                temperature=rec_1.temperature if rec_1 is not None else ATTEMPT_0_TEMPERATURE,
                min_p=rec_1.min_p if rec_1 is not None else None,
                seed=rec_1.seed if rec_1 is not None else derive_call_seed(int(world.seed), 1, 0),
                goal_mode=self._goal_mode,
                goal_source=goal_source_1,
                presence_penalty=self._presence_penalty,
                constraint_layout=self._constraint_layout,
            ),
        )

    def unload_model(self) -> OllamaUnloadRecord:
        """Unload the writer model from VRAM using `keep_alive: 0`."""
        chat_url = f"{self._base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": self.ollama_tag,
            "messages": [],
            "keep_alive": 0,
            "stream": False,
        }
        t0 = time.perf_counter()
        self._transport("POST", chat_url, payload)
        wall_s = max(0.0, time.perf_counter() - t0)
        rec = OllamaUnloadRecord(
            model=self.ollama_tag,
            manifest_digest=self.manifest_digest,
            keep_alive=0,
            wall_time_s=wall_s,
        )
        self._unload_records.append(rec)
        if self._owned_server is not None:
            self._owned_server.unloaded = True
        return rec

    def close(self) -> None:
        """Unload model (if verified) and stop the owned child `ollama serve` process."""
        try:
            if self._verified_local_digest and not self._unload_records:
                try:
                    self.unload_model()
                except Exception:
                    pass
        finally:
            if self._owned_server is not None:
                self._owned_server.stop()


def world_from_scenario_seed(scenario_seed: int, index: int = 0) -> World:
    """Deterministically construct a `World` whose `world.seed == int(scenario_seed)` at `index`."""
    from udlab_generator.world import generate_world, make_balanced_configs

    if isinstance(scenario_seed, bool) or not isinstance(scenario_seed, int):
        raise ValueError(f"scenario_seed must be an int, got {scenario_seed!r}")
    base_cfg = make_balanced_configs(1, base_seed=int(scenario_seed))[0]
    cfg = replace(
        base_cfg,
        scenario_id=f"scen_{int(index):04d}",
        seed=int(scenario_seed),
    )
    return generate_world(cfg)


def _resolve_git_commit_sha(cwd: Path | None = None) -> str:
    """Return the exact 40-hex git commit SHA if available, or 'unknown'."""
    target_cwd = cwd if cwd is not None else Path(__file__).resolve().parent
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(target_cwd),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        cand = proc.stdout.strip() if proc.returncode == 0 and proc.stdout else ""
        if re.fullmatch(r"[0-9a-f]{40}", cand) is not None:
            return cand
    except Exception:
        pass
    return "unknown"


@dataclass(frozen=True)
class EventDiagnosticRecord:
    """Per-event diagnostic alignment record (never a gate)."""

    scenario_id: str
    rendering_index: int
    n_events: int
    event_index: int
    rel_pos: float
    event_kind: str
    actor: str
    same_actor_as_prev: bool
    route_pair_repeat_idx: int | None
    seq_checker_status: str
    actor_name_present: bool
    pronoun_before_verb: bool
    allowed_verb_present: bool
    actor_before_verb: bool
    no_intervening_party: bool
    source_room: bool
    destination_room: bool
    source_before_destination: bool
    no_third_room: bool
    exact_db: bool
    verbatim_quote: bool
    aligned_sentence_index: int | None
    failed_subrules: tuple[str, ...]
    is_copy_of_sentence_index: int | None
    diagnostic_class: str

    def __post_init__(self) -> None:
        if self.diagnostic_class not in VALID_DIAGNOSTIC_CLASSES:
            raise ValueError(
                f"diagnostic_class must be one of {sorted(VALID_DIAGNOSTIC_CLASSES)}, got {self.diagnostic_class!r}"
            )
        if self.seq_checker_status not in ("PASS", "FAIL"):
            raise ValueError(
                f"seq_checker_status must be 'PASS' or 'FAIL', got {self.seq_checker_status!r}"
            )

    def to_dict(self) -> dict[str, object]:
        subrules_map: dict[str, bool] = {
            "actor_name_present": self.actor_name_present,
            "pronoun_before_verb": self.pronoun_before_verb,
            "allowed_verb_present": self.allowed_verb_present,
            "actor_before_verb": self.actor_before_verb,
            "no_intervening_party": self.no_intervening_party,
            "source_room": self.source_room,
            "destination_room": self.destination_room,
            "source_before_destination": self.source_before_destination,
            "no_third_room": self.no_third_room,
            "exact_db": self.exact_db,
            "verbatim_quote": self.verbatim_quote,
        }
        return {
            "scenario_id": self.scenario_id,
            "rendering_index": self.rendering_index,
            "n_events": self.n_events,
            "event_index": self.event_index,
            "rel_pos": self.rel_pos,
            "event_kind": self.event_kind,
            "actor": self.actor,
            "same_actor_as_prev": self.same_actor_as_prev,
            "route_pair_repeat_idx": self.route_pair_repeat_idx,
            "seq_checker_status": self.seq_checker_status,
            **subrules_map,
            "subrules": dict(subrules_map),
            "aligned_sentence_index": self.aligned_sentence_index,
            "failed_subrules": list(self.failed_subrules),
            "is_copy_of_sentence_index": self.is_copy_of_sentence_index,
            "diagnostic_class": self.diagnostic_class,
        }


_DIAG_PRONOUN_RE = re.compile(
    r"\b(?:he|she|they|him|her|them|his|hers|their|theirs)\b",
    re.IGNORECASE,
)


def evaluate_event_subrules(
    sentence: str,
    ev: Event,
    world: World,
    *,
    prev_sentence: str | None = None,
    prev_event: Event | None = None,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> dict[str, bool]:
    """Evaluate the 11 atomic sub-rule booleans for `(ev, sentence)` without gating."""
    s_low = sentence.lower()
    s_unquoted_low = re.sub(r'"[^"]*"|“[^”]*”', '""', s_low)
    frame_low = s_unquoted_low if ev.kind in ("say", "message") else s_low
    all_parties: tuple[str, ...] = tuple(world.agents) + tuple(world.absent_parties)
    all_containers: tuple[str, ...] = tuple(
        c for pair in world.containers_by_room.values() for c in pair
    )
    is_station_move = is_station_transition_event(ev, world)
    is_folded_movement = (
        ev.kind in ("enter", "leave")
        and bool(ev.from_location and ev.to_location)
        and _sentence_has_folded_from_and_arrival(
            s_low,
            ev.from_location or "",
            ev.to_location or "",
        )
    )
    if ev.kind == "see":
        kind_verbs: tuple[str, ...] = SIGHTING_VERBS
    elif is_station_move:
        kind_verbs = STATION_CHANGE_PERSON_VERBS
    elif ev.kind in ("enter", "leave") and is_folded_movement:
        kind_verbs = tuple(
            dict.fromkeys(_ACTION_VERBS_BY_KIND.get(ev.kind, ()) + _FOLDED_LEAVE_ENTER_VERBS)
        )
    else:
        kind_verbs = _ACTION_VERBS_BY_KIND.get(ev.kind, ())

    possessive_occluded_see = _sentence_states_occluder_blocked_actor_sight(
        s_low,
        ev,
        all_parties=all_parties,
        all_containers=all_containers,
    )
    passive_move_ok = bool(
        checker_profile == "d"
        and ev.kind == "move"
        and not is_station_move
        and _sentence_matches_passive_move_by_agent(frame_low, ev, all_parties, world)
    )
    v2_hid_ok = bool(
        checker_profile == "d"
        and ev.kind == "see"
        and ev.occluded
        and ev.occluder
        and _sentence_matches_v2_occluded_see_hid(frame_low, ev, all_parties, world)
    )
    actor_esc = re.escape(ev.actor.lower())
    actor_matches = list(re.finditer(rf"\b{actor_esc}\b", frame_low))
    actor_name_present = len(actor_matches) > 0

    verb_matches: list[re.Match[str]] = []
    for v_word in kind_verbs:
        verb_matches.extend(re.finditer(rf"\b{re.escape(v_word.lower())}\b", frame_low))
    allowed_verb_present = bool(possessive_occluded_see or passive_move_ok or v2_hid_ok or verb_matches)

    subj_ok = bool(
        possessive_occluded_see
        or passive_move_ok
        or v2_hid_ok
        or _actor_precedes_verb_as_subject(
            frame_low,
            ev.actor,
            kind_verbs,
            all_parties,
            ev=ev,
            checker_profile=checker_profile,
        )
    )

    if subj_ok:
        actor_before_verb = True
        no_intervening_party = True
        pronoun_before_verb = False
    else:
        actor_before_verb = False
        if actor_name_present and verb_matches:
            for am in actor_matches:
                for vm in verb_matches:
                    if am.end() <= vm.start() and not _verb_is_scoped_by_negation(
                        frame_low, am.start(), vm.start(), vm.end(), ev
                    ):
                        actor_before_verb = True
                        break
                if actor_before_verb:
                    break
        if actor_name_present and allowed_verb_present and actor_before_verb:
            subj_without_others = _actor_precedes_verb_as_subject(
                frame_low,
                ev.actor,
                kind_verbs,
                (ev.actor,),
                ev=ev,
                checker_profile=checker_profile,
            )
            no_intervening_party = not subj_without_others
        else:
            no_intervening_party = True

        pronoun_before_verb = False
        if verb_matches and not actor_before_verb:
            for vm in verb_matches:
                prefix = frame_low[: vm.start()]
                if _DIAG_PRONOUN_RE.search(prefix) is not None:
                    pronoun_before_verb = True
                    break

    if ev.kind == "leave":
        source_room = bool(ev.from_location and ev.from_location.lower() in s_low)
        destination_room = bool(ev.to_location and ev.to_location.lower() in s_low)
        source_before_destination = bool(
            ev.from_location
            and ev.to_location
            and _ordered_from_to_positions(
                s_low,
                ev.from_location,
                ev.to_location,
                require_from_prep=False,
                allow_dest_before_source=is_folded_movement,
            )
        )
    elif ev.kind == "enter":
        has_explicit_from = bool(
            ev.from_location
            and re.search(
                rf"\b(?:from|out of|exited|left|departed)\s+{_ARTICLE_OPT_RE}{re.escape(ev.from_location.lower())}\b",
                s_low,
            )
        )
        has_prev_leave = _preceding_sentence_is_matching_leave(
            prev_sentence,
            prev_event,
            ev,
            world.noise_threshold,
            world=world,
            checker_profile=checker_profile,
        )
        source_room = bool(has_explicit_from or has_prev_leave)
        destination_room = bool(ev.to_location and ev.to_location.lower() in s_low)
        if has_explicit_from and ev.from_location and ev.to_location:
            source_before_destination = _ordered_from_to_positions(
                s_low,
                ev.from_location,
                ev.to_location,
                require_from_prep=True,
                allow_dest_before_source=True,
            )
        elif has_prev_leave and ev.to_location:
            to_esc = re.escape(ev.to_location.lower())
            source_before_destination = bool(
                re.search(
                    rf"\b(?:to|into|toward|towards|for|onto|in|at|entered|arrived\s+in)\s+{_ARTICLE_OPT_RE}{to_esc}(?!\s+(?:doorway|threshold)\b)\b",
                    s_low,
                )
            )
        else:
            source_before_destination = False
    elif ev.kind == "move":
        if is_station_move:
            source_room = ev.room.lower() in frame_low
            destination_room = bool(ev.to_location and ev.to_location.lower() in s_low)
            source_before_destination = _sentence_matches_station_move(
                s_low,
                ev,
                all_parties=all_parties,
                checker_profile=checker_profile,
            )
        else:
            source_room = bool(
                ev.room.lower() in frame_low
                and ev.from_location
                and ev.from_location.lower() in s_low
            )
            destination_room = bool(
                ev.to_location
                and ev.to_location.lower() in s_low
                and ev.target_object
                and ev.target_object.lower() in s_low
            )
            source_before_destination = bool(
                ev.from_location
                and ev.to_location
                and _ordered_from_to_positions(
                    s_low,
                    ev.from_location,
                    ev.to_location,
                    require_from_prep=True,
                )
            )
    elif ev.kind == "see":
        source_room = ev.room.lower() in frame_low
        destination_room = bool(ev.target_object and ev.target_object.lower() in s_low)
        source_before_destination = True
    elif ev.kind == "message":
        source_room = True if ev.room.lower() not in frame_low else (ev.room.lower() in frame_low)
        destination_room = bool(
            ev.recipient
            and re.search(
                rf"\b(?:to|for|messaged|texted|notified)\s+{re.escape(ev.recipient.lower())}\b",
                frame_low,
            )
        )
        source_before_destination = True
    else:
        # say
        source_room = True if ev.room.lower() not in frame_low else (ev.room.lower() in frame_low)
        destination_room = True
        source_before_destination = True

    if ev.kind in ("enter", "leave"):
        allowed_rooms = {
            ev.room.lower(),
            (ev.from_location or "").lower(),
            (ev.to_location or "").lower(),
        } - {""}
    else:
        allowed_rooms = {ev.room.lower()}
    no_third_room = not any(
        r.lower() not in allowed_rooms and r.lower() in frame_low for r in world.rooms
    )

    if ev.kind == "say":
        exact_db = f"{ev.noise_level} db" in frame_low
    else:
        exact_db = True

    if ev.kind in ("say", "message"):
        quoted_spans = _extract_quoted_spans(s_low)
        verbatim_quote = bool(
            ev.utterance
            and quoted_spans
            and _quote_matches_utterance_exactly(quoted_spans, ev.utterance)
        )
    else:
        verbatim_quote = True

    return {
        "actor_name_present": actor_name_present,
        "pronoun_before_verb": pronoun_before_verb,
        "allowed_verb_present": allowed_verb_present,
        "actor_before_verb": actor_before_verb,
        "no_intervening_party": no_intervening_party,
        "source_room": source_room,
        "destination_room": destination_room,
        "source_before_destination": source_before_destination,
        "no_third_room": no_third_room,
        "exact_db": exact_db,
        "verbatim_quote": verbatim_quote,
    }


def _normalize_sentence_for_copy_check(sentence: str) -> str:
    return re.sub(r"\s+", " ", sentence.strip()).lower()


def diagnose_rendered_prose(
    prose: str,
    world: World,
    *,
    rendering_index: int = 0,
    focal_agent: str | None = None,
    goal_mode: str = DEFAULT_GOAL_MODE,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> tuple[EventDiagnosticRecord, ...]:
    """Run the non-gating diagnostic alignment pass over `prose` for `world`.

    Never alters or replaces the authoritative checker verdict. Computes one `EventDiagnosticRecord`
    per event in `world.events`.
    """
    _ = (focal_agent, goal_mode)
    if checker_profile not in VALID_CHECKER_PROFILES:
        raise ValueError(
            f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
        )
    norm_prose = normalize_prose_line_endings(prose)
    paragraphs = [p.strip() for p in norm_prose.split("\n\n") if p.strip()]
    event_sentences: list[str] = []
    if len(paragraphs) >= 2:
        for ev_para in paragraphs[1:]:
            event_sentences.extend(_split_prose_sentences(ev_para))
    elif paragraphs:
        event_sentences.extend(_split_prose_sentences(paragraphs[0]))

    n_events = len(world.events)
    if n_events == 0:
        return ()

    # 1. Replicate the sequential checker's per-event matching pass to record seq_checker_status ("PASS" / "FAIL")
    seq_matched: list[int | None] = [None] * n_events
    seq_status: list[str] = ["FAIL"] * n_events
    matched_sentence_indices: list[int] = []
    search_start = 0
    for ev_idx, ev in enumerate(world.events):
        prev_ev = world.events[ev_idx - 1] if ev_idx > 0 else None
        next_ev = world.events[ev_idx + 1] if ev_idx + 1 < n_events else None
        found_idx: int | None = None
        if (
            ev.kind == "enter"
            and prev_ev is not None
            and matched_sentence_indices
            and search_start == matched_sentence_indices[-1] + 1
        ):
            s_prev = matched_sentence_indices[-1]
            if search_start < len(event_sentences) and _sentence_matches_event(
                event_sentences[search_start],
                ev,
                world.noise_threshold,
                world=world,
                prev_sentence=event_sentences[s_prev],
                prev_event=prev_ev,
                checker_profile=checker_profile,
            ):
                found_idx = search_start
            elif _sentence_matches_folded_leave_enter(
                event_sentences[s_prev],
                prev_ev,
                ev,
                world.noise_threshold,
                world=world,
                checker_profile=checker_profile,
            ):
                found_idx = s_prev
        if found_idx is None:
            for s_idx in range(search_start, len(event_sentences)):
                prev_sent = (
                    event_sentences[s_idx - 1]
                    if (
                        ev_idx > 0
                        and s_idx > 0
                        and matched_sentence_indices
                        and matched_sentence_indices[-1] == s_idx - 1
                    )
                    else None
                )
                next_sent = (
                    event_sentences[s_idx + 1]
                    if s_idx + 1 < len(event_sentences)
                    else None
                )
                if _sentence_matches_event(
                    event_sentences[s_idx],
                    ev,
                    world.noise_threshold,
                    world=world,
                    prev_sentence=prev_sent,
                    prev_event=prev_ev,
                    next_sentence=next_sent,
                    next_event=next_ev,
                    checker_profile=checker_profile,
                ) and not (
                    ev.kind == "leave"
                    and ev_idx + 1 < len(world.events)
                    and world.events[ev_idx + 1].kind == "enter"
                    and world.events[ev_idx + 1].actor == ev.actor
                    and (
                        (
                            s_idx > search_start
                            and s_idx - 1 not in matched_sentence_indices
                            and ev.actor.lower() in event_sentences[s_idx - 1].lower()
                            and _sentence_matches_folded_leave_enter(
                                event_sentences[s_idx],
                                ev,
                                world.events[ev_idx + 1],
                                world.noise_threshold,
                                world=world,
                                checker_profile=checker_profile,
                            )
                        )
                        or (
                            any(
                                i not in matched_sentence_indices
                                and _sentence_matches_event(
                                    event_sentences[i],
                                    ev,
                                    world.noise_threshold,
                                    world=world,
                                    checker_profile=checker_profile,
                                )
                                and not _sentence_matches_folded_leave_enter(
                                    event_sentences[i],
                                    ev,
                                    world.events[ev_idx + 1],
                                    world.noise_threshold,
                                    world=world,
                                    checker_profile=checker_profile,
                                )
                                for i in range(0, search_start)
                            )
                            and _sentence_matches_folded_leave_enter(
                                event_sentences[s_idx],
                                ev,
                                world.events[ev_idx + 1],
                                world.noise_threshold,
                                world=world,
                                checker_profile=checker_profile,
                            )
                        )
                    )
                ):
                    found_idx = s_idx
                    break
        if found_idx is None:
            earlier_idx = next(
                (
                    i
                    for i in range(0, search_start)
                    if i not in matched_sentence_indices
                    and _sentence_matches_event(
                        event_sentences[i],
                        ev,
                        world.noise_threshold,
                        world=world,
                        checker_profile=checker_profile,
                    )
                ),
                None,
            )
            if earlier_idx is not None:
                matched_sentence_indices.append(earlier_idx)
                continue
            cand_sent = (
                event_sentences[search_start]
                if search_start < len(event_sentences)
                else "no candidate sentence"
            )
            next_ev_matches_search_start = (
                search_start < len(event_sentences)
                and ev_idx + 1 < len(world.events)
                and _sentence_matches_event(
                    event_sentences[search_start],
                    world.events[ev_idx + 1],
                    world.noise_threshold,
                    world=world,
                    checker_profile=checker_profile,
                )
            )
            missing_ev_kind = (
                "absent"
                if cand_sent == "no candidate sentence" or next_ev_matches_search_start
                else "altered"
            )
            if missing_ev_kind == "altered" and search_start < len(event_sentences):
                matched_sentence_indices.append(search_start)
                search_start += 1
            continue
        seq_matched[ev_idx] = found_idx
        seq_status[ev_idx] = "PASS"
        matched_sentence_indices.append(found_idx)
        search_start = found_idx + 1

    # 2. Anchor + sequence alignment
    aligned_indices: list[int | None] = [None] * n_events
    split_events: set[int] = set()
    if all(st == "PASS" for st in seq_status):
        aligned_indices = list(seq_matched)
    else:
        anchored: dict[int, int] = {}
        split_consumed_sentences: set[int] = set()
        reserved_anchors: set[int] = set()

        for ev_idx, ev in enumerate(world.events):
            if ev.kind not in ("say", "message"):
                continue
            utt_core = (ev.utterance or "").rstrip(".!?").lower()
            # Check for split across two adjacent sentences (s_idx, s_idx + 1)
            found_split = False
            if ev.kind == "say" and utt_core:
                db_str = f"{ev.noise_level} db"
                for s_idx in range(len(event_sentences) - 1):
                    if s_idx in reserved_anchors or (s_idx + 1) in reserved_anchors:
                        continue
                    s_a = event_sentences[s_idx]
                    s_b = event_sentences[s_idx + 1]
                    s_a_low = s_a.lower()
                    s_b_low = s_b.lower()
                    a_has_db = db_str in s_a_low and utt_core not in s_a_low
                    b_has_utt = utt_core in s_b_low and db_str not in s_b_low
                    a_has_utt = utt_core in s_a_low and db_str not in s_a_low
                    b_has_db = db_str in s_b_low and utt_core not in s_b_low
                    if (a_has_db and b_has_utt) or (a_has_utt and b_has_db):
                        combined = f"{s_a} {s_b}"
                        comb_sub = evaluate_event_subrules(
                            combined,
                            ev,
                            world,
                            checker_profile=checker_profile,
                        )
                        if all(
                            (not comb_sub[k] if k == "pronoun_before_verb" else comb_sub[k])
                            for k in DIAGNOSTIC_SUBRULE_NAMES
                        ):
                            anchored[ev_idx] = s_idx
                            split_events.add(ev_idx)
                            split_consumed_sentences.add(s_idx)
                            split_consumed_sentences.add(s_idx + 1)
                            reserved_anchors.add(s_idx)
                            reserved_anchors.add(s_idx + 1)
                            found_split = True
                            break
            if found_split:
                continue

            # Single-sentence anchor by verbatim quote (+ exact_db preference for say)
            if utt_core:
                best_s: int | None = None
                for s_idx, sent in enumerate(event_sentences):
                    if s_idx in reserved_anchors:
                        continue
                    s_low = sent.lower()
                    if utt_core in s_low:
                        if ev.kind != "say" or f"{ev.noise_level} db" in s_low:
                            best_s = s_idx
                            break
                        if best_s is None:
                            best_s = s_idx
                if best_s is not None:
                    anchored[ev_idx] = best_s
                    reserved_anchors.add(best_s)

        for ev_idx, s_idx in anchored.items():
            aligned_indices[ev_idx] = s_idx

        s_cursor = 0
        consumed: set[int] = set(reserved_anchors) | set(split_consumed_sentences)
        for ev_idx, ev in enumerate(world.events):
            if ev_idx in anchored:
                if aligned_indices[ev_idx] == s_cursor:
                    while s_cursor in consumed:
                        s_cursor += 1
                continue

            while s_cursor in consumed:
                s_cursor += 1

            prev_ev = world.events[ev_idx - 1] if ev_idx > 0 else None
            next_ev = world.events[ev_idx + 1] if ev_idx + 1 < n_events else None
            s_prev = aligned_indices[ev_idx - 1] if ev_idx > 0 else None
            prev_was_split = (
                ev_idx > 0
                and (ev_idx - 1) in split_events
                and s_prev is not None
                and s_prev + 1 < len(event_sentences)
            )
            effective_prev_sent = (
                f"{event_sentences[s_prev]} {event_sentences[s_prev + 1]}"  # type: ignore[index]
                if prev_was_split
                else (event_sentences[s_prev] if s_prev is not None and 0 <= s_prev < len(event_sentences) else None)
            )

            # Check folded leave+enter or arrival-half enter
            if ev.kind == "enter" and prev_ev is not None and s_prev is not None and effective_prev_sent is not None:
                if s_cursor < len(event_sentences) and _sentence_matches_event(
                    event_sentences[s_cursor],
                    ev,
                    world.noise_threshold,
                    world=world,
                    prev_sentence=effective_prev_sent,
                    prev_event=prev_ev,
                    checker_profile=checker_profile,
                ):
                    aligned_indices[ev_idx] = s_cursor
                    consumed.add(s_cursor)
                    s_cursor += 1
                    continue
                if not prev_was_split and _sentence_matches_folded_leave_enter(
                    effective_prev_sent,
                    prev_ev,
                    ev,
                    world.noise_threshold,
                    world=world,
                    checker_profile=checker_profile,
                ):
                    aligned_indices[ev_idx] = s_prev
                    continue

            if s_cursor >= len(event_sentences):
                aligned_indices[ev_idx] = None
                continue

            next_sent = (
                event_sentences[s_cursor + 1]
                if s_cursor + 1 < len(event_sentences)
                else None
            )
            prev_sent_for_enter = (
                effective_prev_sent
                if (
                    ev.kind == "enter"
                    and s_prev is not None
                    and (s_prev == s_cursor - 1 or (prev_was_split and s_prev == s_cursor - 2))
                )
                else None
            )
            if _sentence_matches_event(
                event_sentences[s_cursor],
                ev,
                world.noise_threshold,
                world=world,
                prev_sentence=prev_sent_for_enter,
                prev_event=prev_ev if prev_sent_for_enter is not None else None,
                next_sentence=next_sent if ev.kind == "leave" else None,
                next_event=next_ev if ev.kind == "leave" else None,
                checker_profile=checker_profile,
            ):
                aligned_indices[ev_idx] = s_cursor
                consumed.add(s_cursor)
                s_cursor += 1
                continue

            # Check if a leave or enter event is split across two consecutive sentences (s_cursor, s_cursor + 1):
            # required parts (actor + verb, source room, destination room) satisfied across the pair but not within one.
            if (
                ev.kind in ("leave", "enter")
                and s_cursor + 1 < len(event_sentences)
                and (s_cursor + 1) not in consumed
            ):
                s_a = event_sentences[s_cursor]
                s_b = event_sentences[s_cursor + 1]
                sub_a = evaluate_event_subrules(
                    s_a,
                    ev,
                    world,
                    prev_sentence=prev_sent_for_enter,
                    prev_event=prev_ev if prev_sent_for_enter is not None else None,
                    checker_profile=checker_profile,
                )
                sub_b = evaluate_event_subrules(
                    s_b,
                    ev,
                    world,
                    prev_sentence=prev_sent_for_enter,
                    prev_event=prev_ev if prev_sent_for_enter is not None else None,
                    checker_profile=checker_profile,
                )
                a_passes_alone = all(
                    (not sub_a[k] if k == "pronoun_before_verb" else sub_a[k])
                    for k in DIAGNOSTIC_SUBRULE_NAMES
                )
                b_passes_alone = all(
                    (not sub_b[k] if k == "pronoun_before_verb" else sub_b[k])
                    for k in DIAGNOSTIC_SUBRULE_NAMES
                )
                if not a_passes_alone and not b_passes_alone:
                    comb_sub = evaluate_event_subrules(
                        f"{s_a} {s_b}",
                        ev,
                        world,
                        prev_sentence=prev_sent_for_enter,
                        prev_event=prev_ev if prev_sent_for_enter is not None else None,
                        checker_profile=checker_profile,
                    )
                    comb_passes = all(
                        (not comb_sub[k] if k == "pronoun_before_verb" else comb_sub[k])
                        for k in DIAGNOSTIC_SUBRULE_NAMES
                    )
                    b_is_arrival_only_for_leave = bool(
                        ev.kind == "leave"
                        and re.search(r"\b(?:entered|arrived\s+in)\b", s_b.lower())
                        and not sub_b["allowed_verb_present"]
                    )
                    b_needed_for_next = b_is_arrival_only_for_leave
                    if (
                        not b_needed_for_next
                        and next_ev is not None
                        and (len(event_sentences) - (s_cursor + 2)) < (n_events - (ev_idx + 1))
                    ):
                        sub_b_next = evaluate_event_subrules(
                            s_b,
                            next_ev,
                            world,
                            prev_sentence=s_a,
                            prev_event=ev,
                            checker_profile=checker_profile,
                        )
                        if (
                            _sentence_matches_event(
                                s_b,
                                next_ev,
                                world.noise_threshold,
                                world=world,
                                prev_sentence=s_a,
                                prev_event=ev,
                                checker_profile=checker_profile,
                            )
                            or (sub_b_next["allowed_verb_present"] and sub_b_next["destination_room"])
                        ):
                            b_needed_for_next = True
                    if comb_passes and not b_needed_for_next:
                        aligned_indices[ev_idx] = s_cursor
                        split_events.add(ev_idx)
                        consumed.add(s_cursor)
                        consumed.add(s_cursor + 1)
                        s_cursor += 2
                        continue

            # If current sentence does not match `ev`, check whether `ev` was omitted and `s_cursor` matches a subsequent event
            if ev.kind in ("say", "message"):
                # Unanchored say/message where neither quote nor dB appeared in s_cursor and s_cursor matches next_ev
                if next_ev is not None and _sentence_matches_event(
                    event_sentences[s_cursor],
                    next_ev,
                    world.noise_threshold,
                    world=world,
                    checker_profile=checker_profile,
                ):
                    aligned_indices[ev_idx] = None
                    continue

            if (
                next_ev is not None
                and (len(event_sentences) - s_cursor) < (n_events - ev_idx)
                and _sentence_matches_event(
                    event_sentences[s_cursor],
                    next_ev,
                    world.noise_threshold,
                    world=world,
                    checker_profile=checker_profile,
                )
            ):
                aligned_indices[ev_idx] = None
                continue

            aligned_indices[ev_idx] = s_cursor
            consumed.add(s_cursor)
            s_cursor += 1

    # 3. Compute route_pair_repeat_idx, subrules, copy detection, and diagnostic_class per event
    route_counts_by_kind: Counter[tuple[str, frozenset[str]]] = Counter()
    norm_sents = [_normalize_sentence_for_copy_check(s) for s in event_sentences]
    records: list[EventDiagnosticRecord] = []

    for ev_idx, ev in enumerate(world.events):
        rel_pos = round(ev_idx / (n_events - 1), 6) if n_events > 1 else 0.0
        same_actor_as_prev = bool(ev_idx > 0 and world.events[ev_idx - 1].actor == ev.actor)
        if ev.kind in ("leave", "enter") and ev.from_location and ev.to_location:
            pair_key = (ev.kind, frozenset({ev.from_location.lower(), ev.to_location.lower()}))
            route_pair_repeat_idx: int | None = route_counts_by_kind[pair_key]
            route_counts_by_kind[pair_key] += 1
        else:
            route_pair_repeat_idx = None

        s_idx = aligned_indices[ev_idx]
        prev_ev = world.events[ev_idx - 1] if ev_idx > 0 else None
        s_prev = aligned_indices[ev_idx - 1] if ev_idx > 0 else None
        if (
            ev_idx > 0
            and (ev_idx - 1) in split_events
            and s_prev is not None
            and 0 <= s_prev < len(event_sentences) - 1
        ):
            prev_sent: str | None = f"{event_sentences[s_prev]} {event_sentences[s_prev + 1]}"
        else:
            prev_sent = (
                event_sentences[s_prev]
                if (s_prev is not None and 0 <= s_prev < len(event_sentences))
                else None
            )

        if s_idx is None or s_idx < 0 or s_idx >= len(event_sentences):
            subrules = {name: False for name in DIAGNOSTIC_SUBRULE_NAMES}
            failed_subrules = tuple(
                name for name in DIAGNOSTIC_SUBRULE_NAMES if name != "pronoun_before_verb"
            )
            is_copy_of: int | None = None
            diag_class = "TRUE_OMISSION"
        else:
            cand_sent = event_sentences[s_idx]
            subrules = evaluate_event_subrules(
                cand_sent,
                ev,
                world,
                prev_sentence=prev_sent if ev.kind == "enter" else None,
                prev_event=prev_ev if ev.kind == "enter" else None,
                checker_profile=checker_profile,
            )
            failed_subrules = tuple(
                name
                for name in DIAGNOSTIC_SUBRULE_NAMES
                if (subrules[name] if name == "pronoun_before_verb" else not subrules[name])
            )

            # Check if cand_sent is byte-identical or normalized-identical to an earlier sentence that rendered a different event
            is_copy_of = None
            cand_norm = norm_sents[s_idx]
            for earlier_ev_idx in range(ev_idx):
                earlier_s_idx = aligned_indices[earlier_ev_idx]
                if (
                    earlier_s_idx is not None
                    and earlier_s_idx != s_idx
                    and 0 <= earlier_s_idx < len(event_sentences)
                    and norm_sents[earlier_s_idx] == cand_norm
                ):
                    is_copy_of = earlier_s_idx
                    break

            if ev_idx in split_events:
                diag_class = "SPLIT_ACROSS_SENTENCES"
            elif is_copy_of is not None and (failed_subrules or seq_status[ev_idx] == "FAIL"):
                diag_class = "EXACT_COPY_LOOP"
            elif failed_subrules:
                diag_class = "MALFORMED_SINGLE_SENTENCE"
            else:
                # Sentence satisfies all subrules for `ev`
                reordered_ahead = any(
                    aligned_indices[later_idx] is not None
                    and aligned_indices[later_idx] < s_idx  # type: ignore[operator]
                    for later_idx in range(ev_idx + 1, n_events)
                )
                if reordered_ahead:
                    diag_class = "TRUE_REORDERING"
                elif seq_status[ev_idx] == "FAIL":
                    diag_class = "CASCADE_VICTIM"
                else:
                    diag_class = "VALID"

        records.append(
            EventDiagnosticRecord(
                scenario_id=world.scenario_id,
                rendering_index=rendering_index,
                n_events=n_events,
                event_index=ev_idx,
                rel_pos=rel_pos,
                event_kind=ev.kind,
                actor=ev.actor,
                same_actor_as_prev=same_actor_as_prev,
                route_pair_repeat_idx=route_pair_repeat_idx,
                seq_checker_status=seq_status[ev_idx],
                actor_name_present=subrules["actor_name_present"],
                pronoun_before_verb=subrules["pronoun_before_verb"],
                allowed_verb_present=subrules["allowed_verb_present"],
                actor_before_verb=subrules["actor_before_verb"],
                no_intervening_party=subrules["no_intervening_party"],
                source_room=subrules["source_room"],
                destination_room=subrules["destination_room"],
                source_before_destination=subrules["source_before_destination"],
                no_third_room=subrules["no_third_room"],
                exact_db=subrules["exact_db"],
                verbatim_quote=subrules["verbatim_quote"],
                aligned_sentence_index=s_idx,
                failed_subrules=failed_subrules,
                is_copy_of_sentence_index=is_copy_of,
                diagnostic_class=diag_class,
            )
        )

    return tuple(records)


def write_sealed_diagnostics(
    sealed_diagnostics_path: Path,
    records: Sequence[EventDiagnosticRecord],
) -> None:
    """Write per-event `EventDiagnosticRecord` rows to `sealed_store/diagnostics.sealed.jsonl`."""
    sealed_diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    lines = "".join(_canonical_json_line(r.to_dict()) + "\n" for r in records)
    _atomic_write_bytes(sealed_diagnostics_path, lines.encode("utf-8"))


def summarize_diagnostics_public(
    records: Sequence[EventDiagnosticRecord | Mapping[str, Any]],
) -> dict[str, object]:
    """Build a public counts-only summary (per `class x kind` and per `sub-rule x kind`), with no text or hashes."""
    by_class_and_kind: dict[str, Counter[str]] = {
        cls_name: Counter() for cls_name in DIAGNOSTIC_CLASS_ORDER
    }
    by_subrule_and_kind: dict[str, Counter[str]] = {
        sub_name: Counter() for sub_name in DIAGNOSTIC_SUBRULE_NAMES
    }
    class_totals: Counter[str] = Counter()
    subrule_totals: Counter[str] = Counter()
    rendering_keys: set[tuple[str, int]] = set()

    for item in records:
        d = item.to_dict() if isinstance(item, EventDiagnosticRecord) else dict(item)
        scen_id = str(d.get("scenario_id") or "")
        r_idx = int(d.get("rendering_index") or 0)
        rendering_keys.add((scen_id, r_idx))
        ev_kind = str(d.get("event_kind") or "")
        diag_cls = str(d.get("diagnostic_class") or "VALID")
        by_class_and_kind.setdefault(diag_cls, Counter())[ev_kind] += 1
        class_totals[diag_cls] += 1
        for sub_name in d.get("failed_subrules") or ():
            sub_str = str(sub_name)
            by_subrule_and_kind.setdefault(sub_str, Counter())[ev_kind] += 1
            subrule_totals[sub_str] += 1

    return {
        "schema_version": "udlab.diagnostics_summary.v1",
        "total_renderings": len(rendering_keys),
        "total_events": len(records),
        "class_totals": {
            cls_name: int(class_totals.get(cls_name, 0))
            for cls_name in DIAGNOSTIC_CLASS_ORDER
            if class_totals.get(cls_name, 0) > 0
        },
        "subrule_failure_totals": {
            sub_name: int(subrule_totals.get(sub_name, 0))
            for sub_name in DIAGNOSTIC_SUBRULE_NAMES
            if subrule_totals.get(sub_name, 0) > 0
        },
        "by_class_and_kind": {
            cls_name: dict(sorted(by_class_and_kind[cls_name].items()))
            for cls_name in DIAGNOSTIC_CLASS_ORDER
        },
        "by_subrule_and_kind": {
            sub_name: dict(sorted(by_subrule_and_kind[sub_name].items()))
            for sub_name in DIAGNOSTIC_SUBRULE_NAMES
        },
    }


def diagnose_paired_run(
    paired_run: Path | Mapping[str, Any],
    *,
    sealed_responses_path: Path | None = None,
    sealed_diagnostics_path: Path | None = None,
    public_summary_out: Path | None = None,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
) -> dict[str, object]:
    """Run the diagnostic alignment pass offline (CPU only, no model) over a sealed paired run."""
    if checker_profile not in VALID_CHECKER_PROFILES:
        raise ValueError(
            f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
        )
    if isinstance(paired_run, Path):
        if paired_run.is_dir():
            run_dir = paired_run
            candidates = sorted(run_dir.glob("*.json"))
            paired_json_path = next(
                (p for p in candidates if p.name not in (CHECKPOINT_FILENAME,)),
                None,
            )
            if paired_json_path is None:
                raise ValueError(f"No paired run JSON file found in directory '{run_dir}'.")
            run_doc: Mapping[str, Any] = json.loads(paired_json_path.read_text(encoding="utf-8"))
        else:
            run_dir = paired_run.parent
            run_doc = json.loads(paired_run.read_text(encoding="utf-8"))
    else:
        run_dir = Path(".")
        run_doc = paired_run

    resolved_sealed_resp = (
        sealed_responses_path
        if sealed_responses_path is not None
        else (run_dir / "sealed_store" / SEALED_RESPONSES_FILENAME)
    )
    if not resolved_sealed_resp.is_file():
        raise ValueError(
            f"Sealed responses file not found at '{resolved_sealed_resp}'; cannot diagnose paired run offline."
        )
    resolved_sealed_diag = (
        sealed_diagnostics_path
        if sealed_diagnostics_path is not None
        else (resolved_sealed_resp.parent / SEALED_DIAGNOSTICS_FILENAME)
    )

    sealed_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for raw_line in resolved_sealed_resp.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        key = (str(row.get("scenario_id") or ""), int(row.get("rendering_index") or 0))
        sealed_by_key[key] = row

    renderings = run_doc.get("renderings")
    if not isinstance(renderings, list):
        raise ValueError("Paired run document is missing 'renderings' list.")

    all_records: list[EventDiagnosticRecord] = []
    for r_row in renderings:
        if not isinstance(r_row, Mapping):
            continue
        scen_idx = int(r_row["scenario_index"])
        scen_seed = int(r_row["scenario_seed"])
        scen_id = str(r_row["scenario_id"])
        r_idx = int(r_row["rendering_index"])
        focal_ag = str(r_row.get("focal_agent") or "")
        world = world_from_scenario_seed(scen_seed, index=scen_idx)
        sealed_entry = sealed_by_key.get((scen_id, r_idx))
        if sealed_entry is None:
            raise ValueError(
                f"Missing sealed response for scenario_id={scen_id!r}, rendering_index={r_idx}."
            )
        raw_text = str(sealed_entry.get("response_text") or "")
        recs = diagnose_rendered_prose(
            raw_text,
            world,
            rendering_index=r_idx,
            focal_agent=focal_ag,
            checker_profile=checker_profile,
        )
        all_records.extend(recs)

    write_sealed_diagnostics(resolved_sealed_diag, all_records)
    summary = summarize_diagnostics_public(all_records)
    if public_summary_out is not None:
        public_summary_out.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(public_summary_out, _canonical_json_doc(summary))
    return summary


def mcnemar_exact_p_value(b: int, c: int) -> float:
    """Compute the two-sided exact binomial McNemar p-value for discordant counts `(b, c)`.

    Under H0, discordant pairs follow `Binomial(n = b + c, p = 0.5)`.
    The two-sided exact p-value is `min(1.0, 2 * sum_{i=0..min(b, c)} C(n, i) * 0.5^n)`.
    When `b + c == 0`, returns `1.0`.
    """
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative, got b={b}, c={c}")
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, float(2.0 * tail))


def _load_seed_bank_seeds(seed_bank: Path | Sequence[int]) -> list[int]:
    """Load a list of integer scenario seeds from a JSON file path or sequence."""
    if isinstance(seed_bank, Path):
        try:
            raw = json.loads(seed_bank.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"seed_bank file '{seed_bank}' is not valid UTF-8 JSON: {exc}") from exc
    else:
        raw = list(seed_bank)
    if not isinstance(raw, list) or not raw:
        raise ValueError("seed_bank must be a non-empty JSON list of integer scenario seeds.")
    seeds: list[int] = []
    for idx, item in enumerate(raw):
        if isinstance(item, dict) and "scenario_seed" in item:
            val = item["scenario_seed"]
        elif isinstance(item, dict) and "seed" in item:
            val = item["seed"]
        else:
            val = item
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"seed_bank[{idx}] must be an integer scenario seed, got {item!r}")
        seeds.append(int(val))
    return seeds


def run_paired_seed_bank(
    *,
    seed_bank: Path | Sequence[int],
    goal_mode: str = DEFAULT_GOAL_MODE,
    constraint_layout: str = DEFAULT_CONSTRAINT_LAYOUT,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
    accepted_forms_line: str = DEFAULT_ACCEPTED_FORMS_LINE,
    shape_plan: str = DEFAULT_SHAPE_PLAN,
    shape_plan_seed: int | None = None,
    output_path: Path | None = None,
    sealed_responses_path: Path | None = None,
    sealed_diagnostics_path: Path | None = None,
    model_pin: PinnedWriterModelSpec = DEFAULT_WRITER_MODEL_PIN,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    num_predict: int | None = None,
    max_num_ctx: int = DEFAULT_WRITER_MAX_NUM_CTX,
    think: bool | None = None,
    vram_halt_mib: int = DEFAULT_VRAM_HALT_MIB,
    grant_id: str | None = None,
    http_transport: OllamaHttpTransport | None = None,
    vram_probe: Callable[[], int] | None = None,
    prompt_token_counter: PromptTokenCounter | None = None,
    commit_sha: str | None = None,
    server_port: int | None = None,
    popen_factory: Callable[..., Any] | None = None,
    presence_penalty: float | None = None,
) -> dict[str, object]:
    """Run attempt 0 only (`max_retries=0`) on a fixed seed bank in `goal_mode` (`copy` or `splice`).

    Writes per-rendering collect-all fault vectors plus mode, commit, model digest, and per-call seed.
    Raw model drafts are never written to `output_path`; raw drafts are sealed inside `sealed_store`.
    """
    if goal_mode not in VALID_GOAL_MODES:
        raise ValueError(f"goal_mode must be one of {sorted(VALID_GOAL_MODES)}, got {goal_mode!r}")
    if constraint_layout not in VALID_CONSTRAINT_LAYOUTS:
        raise ValueError(
            f"constraint_layout must be one of {sorted(VALID_CONSTRAINT_LAYOUTS)}, got {constraint_layout!r}"
        )
    if checker_profile not in VALID_CHECKER_PROFILES:
        raise ValueError(
            f"checker_profile must be one of {sorted(VALID_CHECKER_PROFILES)}, got {checker_profile!r}"
        )
    if accepted_forms_line not in VALID_ACCEPTED_FORMS_LINES:
        raise ValueError(
            f"accepted_forms_line must be one of {sorted(VALID_ACCEPTED_FORMS_LINES)}, got {accepted_forms_line!r}"
        )
    if shape_plan not in VALID_SHAPE_PLANS:
        raise ValueError(
            f"shape_plan must be one of {sorted(VALID_SHAPE_PLANS)}, got {shape_plan!r}"
        )
    seeds = _load_seed_bank_seeds(seed_bank)
    resolved_commit = commit_sha if commit_sha is not None else _resolve_git_commit_sha()
    worlds = [world_from_scenario_seed(scen_seed, index=idx) for idx, scen_seed in enumerate(seeds)]
    resolved_plan_seed = (
        int(shape_plan_seed)
        if shape_plan_seed is not None
        else (int(seeds[0]) if seeds else 20261103)
    )
    plan_bundle = generate_shape_plan(
        worlds,
        seed=resolved_plan_seed,
        block_size=SHAPE_PLAN_BLOCK_SIZE,
    )
    plan_by_sid: Mapping[str, Sequence[Mapping[str, Any]]] = plan_bundle["plan_by_scenario_id"]  # type: ignore[assignment]

    resolved_sealed_responses_path = (
        sealed_responses_path
        if sealed_responses_path is not None
        else (
            output_path.parent / "sealed_store" / SEALED_RESPONSES_FILENAME
            if output_path is not None
            else None
        )
    )
    if resolved_sealed_responses_path is not None and resolved_sealed_responses_path.exists():
        resolved_sealed_responses_path.unlink()

    resolved_sealed_diagnostics_path = (
        sealed_diagnostics_path
        if sealed_diagnostics_path is not None
        else (
            resolved_sealed_responses_path.parent / SEALED_DIAGNOSTICS_FILENAME
            if resolved_sealed_responses_path is not None
            else None
        )
    )

    writer = OllamaWriter(
        model_pin=model_pin,
        base_url=base_url,
        num_predict=num_predict,
        max_num_ctx=max_num_ctx,
        think=think,
        vram_halt_mib=vram_halt_mib,
        grant_id=grant_id,
        http_transport=http_transport,
        vram_probe=vram_probe,
        sealed_responses_path=resolved_sealed_responses_path,
        max_retries=0,
        short_circuit_dead_scenarios=False,
        goal_mode=goal_mode,
        constraint_layout=constraint_layout,
        checker_profile=checker_profile,
        accepted_forms_line=accepted_forms_line,
        shape_plan=shape_plan,
        shape_plan_seed=resolved_plan_seed,
        start_owned_server=False if (http_transport is not None and popen_factory is None) else True if popen_factory is not None else None,
        popen_factory=popen_factory,
        server_port=server_port,
        prompt_token_counter=prompt_token_counter,
        presence_penalty=presence_penalty,
    )
    renderings_out: list[dict[str, object]] = []
    all_diag_records: list[EventDiagnosticRecord] = []
    diagnostics_error: str | None = None
    attempt0_prose_by_rendering: dict[tuple[str, int], str] = {}
    attempt0_passed_by_rendering: dict[tuple[str, int], bool] = {}
    try:
        for idx, world in enumerate(worlds):
            scen_plan = plan_by_sid.get(world.scenario_id)
            for r_idx in (0, 1):
                focal_agent = world.agents[r_idx]
                prompt_text = format_writer_prompt(
                    world,
                    focal_agent,
                    writer._prompt_template,
                    goal_mode=goal_mode,
                    constraint_layout=constraint_layout,
                    accepted_forms_line=accepted_forms_line,
                    shape_plan=shape_plan,
                    scenario_shape_plan=scen_plan,
                    shape_plan_seed=resolved_plan_seed,
                )
                prev_len = len(writer.call_records)
                prev_sealed_len = len(writer.sealed_responses)
                prose_out = writer._chat_render(
                    world=world,
                    scenario_id=world.scenario_id,
                    rendering_index=r_idx,
                    focal_agent=focal_agent,
                    prompt_text=prompt_text,
                    allow_refusal=True,
                )
                rec = writer.call_records[-1] if len(writer.call_records) > prev_len else None
                sealed_rec = (
                    writer.sealed_responses[-1]
                    if len(writer.sealed_responses) > prev_sealed_len
                    else None
                )
                raw_draft = (
                    sealed_rec.response_text
                    if sealed_rec is not None
                    else (prose_out or "")
                )
                attempt0_prose_by_rendering[(world.scenario_id, r_idx)] = raw_draft
                if diagnostics_error is None:
                    try:
                        all_diag_records.extend(
                            diagnose_rendered_prose(
                                raw_draft,
                                world,
                                rendering_index=r_idx,
                                focal_agent=focal_agent,
                                checker_profile=checker_profile,
                            )
                        )
                    except Exception as diag_exc:
                        diagnostics_error = type(diag_exc).__name__
                call_seed = (
                    rec.seed
                    if rec is not None
                    else derive_call_seed(int(world.seed), r_idx, 0)
                )
                checks_passed = bool(prose_out is not None and (rec is None or rec.checks_passed))
                attempt0_passed_by_rendering[(world.scenario_id, r_idx)] = checks_passed
                fault_check_ids = list(rec.fault_check_ids) if rec is not None else []
                goal_source = (
                    dict(writer._last_goal_source)
                    if prose_out is not None
                    else {}
                )
                renderings_out.append(
                    {
                        "scenario_index": idx,
                        "scenario_id": world.scenario_id,
                        "scenario_seed": int(world.seed),
                        "rendering_index": r_idx,
                        "focal_agent": focal_agent,
                        "goal_mode": goal_mode,
                        "constraint_layout": constraint_layout,
                        "shape_plan": shape_plan,
                        "commit": resolved_commit,
                        "model": writer.ollama_tag,
                        "manifest_digest": writer.manifest_digest,
                        "model_layer_digest": writer.model_pin.model_layer_digest,
                        "attempt": 0,
                        "call_seed": int(call_seed),
                        "presence_penalty": writer.presence_penalty,
                        "checks_passed": checks_passed,
                        "primary_check_id": rec.check_id if rec is not None else None,
                        "fault_check_ids": fault_check_ids,
                        "goal_source": goal_source,
                        "prompt_sha256": rec.prompt_sha256 if rec is not None else "",
                        "response_sha256": rec.response_sha256 if rec is not None else "",
                    }
                )
    finally:
        writer.close()

    diag_summary: dict[str, object] | None = None
    diagnostics_sealed_sha256: str | None = None
    if diagnostics_error is None:
        try:
            if resolved_sealed_diagnostics_path is not None:
                write_sealed_diagnostics(resolved_sealed_diagnostics_path, all_diag_records)
                diag_bytes = (
                    resolved_sealed_diagnostics_path.read_bytes()
                    if resolved_sealed_diagnostics_path.is_file()
                    else b""
                )
                diagnostics_sealed_sha256 = _sha256_bytes(diag_bytes)
            diag_summary = summarize_diagnostics_public(all_diag_records)
        except Exception as diag_exc:
            diagnostics_error = type(diag_exc).__name__
            diag_summary = None
            diagnostics_sealed_sha256 = None

    total_renderings = len(renderings_out)
    passed_renderings = sum(1 for r in renderings_out if r["checks_passed"])
    scenario_pass_map: dict[int, list[bool]] = {}
    for r in renderings_out:
        s_seed = int(r["scenario_seed"])  # type: ignore[arg-type]
        scenario_pass_map.setdefault(s_seed, []).append(bool(r["checks_passed"]))
    total_scenarios = len(scenario_pass_map)
    passed_scenarios = sum(1 for flags in scenario_pass_map.values() if len(flags) == 2 and all(flags))

    fault_counts: Counter[str] = Counter()
    for r in renderings_out:
        for cid in r["fault_check_ids"]:  # type: ignore[union-attr]
            fault_counts[str(cid)] += 1

    hard_constraints_sha256 = compute_hard_constraints_sha256(
        goal_mode=goal_mode,
        constraint_layout=constraint_layout,
        accepted_forms_line=accepted_forms_line,
        shape_plan=shape_plan,
    )
    shape_plan_telemetry = compute_shape_plan_run_telemetry(
        worlds,
        shape_plan=shape_plan,
        shape_plan_seed=resolved_plan_seed,
        plan_bundle=plan_bundle,
        attempt0_prose_by_rendering=attempt0_prose_by_rendering,
        final_prose_by_rendering=attempt0_prose_by_rendering,
        attempt0_passed_by_rendering=attempt0_passed_by_rendering,
        final_passed_by_rendering=attempt0_passed_by_rendering,
        goal_mode=goal_mode,
        checker_profile=checker_profile,
    )

    report: dict[str, object] = {
        "schema_version": PAIRED_SEED_BANK_SCHEMA_VERSION,
        "goal_mode": goal_mode,
        "constraint_layout": constraint_layout,
        "accepted_forms_line": accepted_forms_line,
        "shape_plan": shape_plan,
        "shape_plan_seed": resolved_plan_seed,
        "shape_plan_telemetry": shape_plan_telemetry,
        "hard_constraints_sha256": hard_constraints_sha256,
        "commit": resolved_commit,
        "model": writer.ollama_tag,
        "manifest_digest": writer.manifest_digest,
        "model_layer_digest": writer.model_pin.model_layer_digest,
        "presence_penalty": writer.presence_penalty,
        "modelfile_parameters": writer.modelfile_parameters,
        "max_retries": 0,
        "num_scenarios": total_scenarios,
        "num_renderings": total_renderings,
        "passed_renderings": passed_renderings,
        "rendering_pass_rate": round(passed_renderings / total_renderings, 6) if total_renderings > 0 else 0.0,
        "passed_scenarios": passed_scenarios,
        "scenario_pass_rate": round(passed_scenarios / total_scenarios, 6) if total_scenarios > 0 else 0.0,
        "fault_counts": dict(sorted(fault_counts.items())),
        "diagnostics_sealed_file": (
            SEALED_DIAGNOSTICS_FILENAME if resolved_sealed_diagnostics_path is not None else None
        ),
        "diagnostics_sealed_sha256": diagnostics_sealed_sha256,
        "diagnostics_error": diagnostics_error,
        "diagnostics_summary": diag_summary,
        "renderings": renderings_out,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(
            output_path,
            (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
    return report


def compare_paired_runs(
    run_a: Path | Mapping[str, Any],
    run_b: Path | Mapping[str, Any],
    *,
    output_path: Path | None = None,
) -> dict[str, object]:
    """Pair two `run_paired_seed_bank` outputs by `(scenario_seed, rendering_index)` and compute McNemar stats.

    Verifies that every paired `(scenario_seed, rendering_index)` has identical `call_seed` across both runs.
    Reports per-fault counts by mode, rendering pass rate and scenario pass rate by mode, and a table of
    discordant pairs (pass in one mode, fail in the other) with McNemar's exact two-sided test.
    """
    data_a: Mapping[str, Any] = (
        json.loads(run_a.read_text(encoding="utf-8")) if isinstance(run_a, Path) else run_a
    )
    data_b: Mapping[str, Any] = (
        json.loads(run_b.read_text(encoding="utf-8")) if isinstance(run_b, Path) else run_b
    )
    ver_a = str(data_a.get("schema_version") or PAIRED_SEED_BANK_SCHEMA_V1)
    ver_b = str(data_b.get("schema_version") or PAIRED_SEED_BANK_SCHEMA_V1)
    if (
        ver_a not in VALID_PAIRED_SEED_BANK_SCHEMA_VERSIONS
        or ver_b not in VALID_PAIRED_SEED_BANK_SCHEMA_VERSIONS
    ):
        raise ValueError(
            f"Unsupported paired run schema_version: run_a={ver_a!r}, run_b={ver_b!r}; "
            f"expected one of {sorted(VALID_PAIRED_SEED_BANK_SCHEMA_VERSIONS)}."
        )
    if ver_a != ver_b:
        raise ValueError(
            f"Paired run schema_version mismatch: cannot pair {ver_a!r} with {ver_b!r}."
        )
    commit_a = str(data_a.get("commit") or "unknown")
    commit_b = str(data_b.get("commit") or "unknown")
    if commit_a != commit_b:
        raise ValueError(
            f"Paired run commit mismatch: cannot pair commit {commit_a!r} with {commit_b!r}."
        )
    digest_a = str(data_a.get("manifest_digest") or "")
    digest_b = str(data_b.get("manifest_digest") or "")
    if digest_a != digest_b:
        raise ValueError(
            f"Paired run manifest_digest mismatch: cannot pair {digest_a!r} with {digest_b!r}."
        )
    pp_a = data_a.get("presence_penalty")
    pp_b = data_b.get("presence_penalty")
    if pp_a != pp_b:
        raise ValueError(
            f"Paired run presence_penalty mismatch: cannot pair {pp_a!r} with {pp_b!r}."
        )
    mode_a = str(data_a.get("goal_mode") or "mode_a")
    mode_b = str(data_b.get("goal_mode") or "mode_b")
    layout_a = str(data_a.get("constraint_layout") or DEFAULT_CONSTRAINT_LAYOUT)
    layout_b = str(data_b.get("constraint_layout") or DEFAULT_CONSTRAINT_LAYOUT)
    if mode_a != mode_b and layout_a != layout_b:
        raise ValueError(
            f"Paired runs cannot differ in both goal_mode ({mode_a!r} vs {mode_b!r}) "
            f"and constraint_layout ({layout_a!r} vs {layout_b!r})."
        )
    if mode_a == mode_b:
        if layout_a != layout_b:
            label_a = layout_a
            label_b = layout_b
        else:
            label_a = f"{mode_a}_a"
            label_b = f"{mode_b}_b"
    else:
        label_a = mode_a
        label_b = mode_b

    hc_sha_a = str(
        data_a.get("hard_constraints_sha256")
        or compute_hard_constraints_sha256(
            goal_mode=mode_a if mode_a in VALID_GOAL_MODES else DEFAULT_GOAL_MODE,
            constraint_layout=layout_a if layout_a in VALID_CONSTRAINT_LAYOUTS else DEFAULT_CONSTRAINT_LAYOUT,
        )
    )
    hc_sha_b = str(
        data_b.get("hard_constraints_sha256")
        or compute_hard_constraints_sha256(
            goal_mode=mode_b if mode_b in VALID_GOAL_MODES else DEFAULT_GOAL_MODE,
            constraint_layout=layout_b if layout_b in VALID_CONSTRAINT_LAYOUTS else DEFAULT_CONSTRAINT_LAYOUT,
        )
    )

    rows_a = data_a.get("renderings")
    rows_b = data_b.get("renderings")
    if not isinstance(rows_a, list) or not isinstance(rows_b, list):
        raise ValueError("Both paired run inputs must contain a 'renderings' list.")

    map_a: dict[tuple[int, int], Mapping[str, Any]] = {}
    for row in rows_a:
        if not isinstance(row, Mapping):
            continue
        key = (int(row["scenario_seed"]), int(row["rendering_index"]))
        if key in map_a:
            raise ValueError(f"Duplicate (scenario_seed, rendering_index) in first run: {key}")
        map_a[key] = row

    map_b: dict[tuple[int, int], Mapping[str, Any]] = {}
    for row in rows_b:
        if not isinstance(row, Mapping):
            continue
        key = (int(row["scenario_seed"]), int(row["rendering_index"]))
        if key in map_b:
            raise ValueError(f"Duplicate (scenario_seed, rendering_index) in second run: {key}")
        map_b[key] = row

    if set(map_a.keys()) != set(map_b.keys()):
        missing_in_b = sorted(set(map_a.keys()) - set(map_b.keys()))
        missing_in_a = sorted(set(map_b.keys()) - set(map_a.keys()))
        raise ValueError(
            f"Paired runs do not have identical (scenario_seed, rendering_index) keys: "
            f"missing_in_b={missing_in_b}, missing_in_a={missing_in_a}"
        )

    ordered_keys = sorted(map_a.keys())
    fault_counts_a: Counter[str] = Counter()
    fault_counts_b: Counter[str] = Counter()
    pass_a_count = 0
    pass_b_count = 0
    both_pass = 0
    both_fail = 0
    a_pass_b_fail = 0
    a_fail_b_pass = 0
    discordant_pairs: list[dict[str, object]] = []

    scen_pass_a: dict[int, list[bool]] = {}
    scen_pass_b: dict[int, list[bool]] = {}

    for key in ordered_keys:
        ra = map_a[key]
        rb = map_b[key]
        seed_a = int(ra["call_seed"])
        seed_b = int(rb["call_seed"])
        if seed_a != seed_b:
            raise ValueError(
                f"Per-call seed mismatch for {key}: {label_a} call_seed={seed_a} != {label_b} call_seed={seed_b}"
            )
        pa = bool(ra["checks_passed"])
        pb = bool(rb["checks_passed"])
        faults_a = [str(x) for x in (ra.get("fault_check_ids") or [])]
        faults_b = [str(x) for x in (rb.get("fault_check_ids") or [])]
        for cid in faults_a:
            fault_counts_a[cid] += 1
        for cid in faults_b:
            fault_counts_b[cid] += 1

        if pa:
            pass_a_count += 1
        if pb:
            pass_b_count += 1

        scen_seed, rend_idx = key
        scen_pass_a.setdefault(scen_seed, []).append(pa)
        scen_pass_b.setdefault(scen_seed, []).append(pb)

        if pa and pb:
            both_pass += 1
        elif not pa and not pb:
            both_fail += 1
        elif pa and not pb:
            a_pass_b_fail += 1
            discordant_pairs.append(
                {
                    "scenario_seed": scen_seed,
                    "rendering_index": rend_idx,
                    "scenario_id": str(ra.get("scenario_id") or rb.get("scenario_id") or ""),
                    "focal_agent": str(ra.get("focal_agent") or rb.get("focal_agent") or ""),
                    "call_seed": seed_a,
                    "direction": f"{label_a}_only",
                    f"{label_a}_passed": True,
                    f"{label_b}_passed": False,
                    f"{label_a}_faults": faults_a,
                    f"{label_b}_faults": faults_b,
                }
            )
        else:
            a_fail_b_pass += 1
            discordant_pairs.append(
                {
                    "scenario_seed": scen_seed,
                    "rendering_index": rend_idx,
                    "scenario_id": str(ra.get("scenario_id") or rb.get("scenario_id") or ""),
                    "focal_agent": str(ra.get("focal_agent") or rb.get("focal_agent") or ""),
                    "call_seed": seed_a,
                    "direction": f"{label_b}_only",
                    f"{label_a}_passed": False,
                    f"{label_b}_passed": True,
                    f"{label_a}_faults": faults_a,
                    f"{label_b}_faults": faults_b,
                }
            )

    total_renderings = len(ordered_keys)
    total_scenarios = len(scen_pass_a)
    scen_passed_a = sum(1 for flags in scen_pass_a.values() if len(flags) == 2 and all(flags))
    scen_passed_b = sum(1 for flags in scen_pass_b.values() if len(flags) == 2 and all(flags))
    p_value = mcnemar_exact_p_value(a_pass_b_fail, a_fail_b_pass)

    comparison: dict[str, object] = {
        "schema_version": "paired_seed_bank_comparison_v1",
        "paired_run_schema_version": ver_a,
        "modes": {
            "a": label_a,
            "b": label_b,
        },
        "constraint_layout": {
            label_a: layout_a,
            label_b: layout_b,
        },
        "hard_constraints_sha256": {
            label_a: hc_sha_a,
            label_b: hc_sha_b,
        },
        "commits": {
            label_a: str(data_a.get("commit") or "unknown"),
            label_b: str(data_b.get("commit") or "unknown"),
        },
        "manifest_digests": {
            label_a: str(data_a.get("manifest_digest") or ""),
            label_b: str(data_b.get("manifest_digest") or ""),
        },
        "num_scenarios": total_scenarios,
        "num_renderings": total_renderings,
        "per_fault_counts_by_mode": {
            label_a: dict(sorted(fault_counts_a.items())),
            label_b: dict(sorted(fault_counts_b.items())),
        },
        "rendering_pass_rate_by_mode": {
            label_a: {
                "passed": pass_a_count,
                "total": total_renderings,
                "rate": round(pass_a_count / total_renderings, 6) if total_renderings > 0 else 0.0,
            },
            label_b: {
                "passed": pass_b_count,
                "total": total_renderings,
                "rate": round(pass_b_count / total_renderings, 6) if total_renderings > 0 else 0.0,
            },
        },
        "scenario_pass_rate_by_mode": {
            label_a: {
                "passed": scen_passed_a,
                "total": total_scenarios,
                "rate": round(scen_passed_a / total_scenarios, 6) if total_scenarios > 0 else 0.0,
            },
            label_b: {
                "passed": scen_passed_b,
                "total": total_scenarios,
                "rate": round(scen_passed_b / total_scenarios, 6) if total_scenarios > 0 else 0.0,
            },
        },
        "contingency": {
            "both_pass": both_pass,
            f"{label_a}_pass_{label_b}_fail": a_pass_b_fail,
            f"{label_a}_fail_{label_b}_pass": a_fail_b_pass,
            "both_fail": both_fail,
        },
        "mcnemar_exact": {
            "b": a_pass_b_fail,
            "c": a_fail_b_pass,
            "n_discordant": a_pass_b_fail + a_fail_b_pass,
            "p_value_two_sided": round(p_value, 12),
        },
        "discordant_pairs": discordant_pairs,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(
            output_path,
            (json.dumps(comparison, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
    return comparison


_FORBIDDEN_RESCORE_OPTIONS: frozenset[str] = frozenset(
    {
        "verbose",
        "debug",
        "print_prose",
        "echo_prose",
        "echo",
        "include_prose",
        "include_sentences",
        "include_text",
        "return_prose",
        "output_path",
        "prose_output_path",
        "write_prose_path",
        "dump_prose",
        "stream",
    }
)


def rescore_prose_records(
    records: Sequence[Mapping[str, Any] | RenderedScenario],
    *,
    checker_version: str,
    checker_profile: str = DEFAULT_CHECKER_PROFILE,
    **kwargs: Any,
) -> list[dict[str, object]]:
    """Re-score already-generated rendering records (world + prose) and return pass/fail and reason codes only.

    Refuses any option, flag, or output path that would print, echo, or write prose.
    """
    if not isinstance(checker_version, str) or not checker_version.strip():
        raise ValueError("checker_version must be a non-empty string.")
    if checker_profile not in VALID_CHECKER_PROFILES:
        raise ValueError(f"Invalid checker_profile {checker_profile!r}; expected one of {sorted(VALID_CHECKER_PROFILES)}")
    if kwargs:
        bad_keys = sorted(kwargs.keys())
        raise ValueError(
            f"rescore_prose_records refuses options or output paths that could print or write prose: {bad_keys}"
        )
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ValueError("records must be a sequence of rendering record mappings or RenderedScenario objects.")

    results: list[dict[str, object]] = []
    for idx, rec in enumerate(records):
        if isinstance(rec, RenderedScenario):
            world: World | None = rec.world
            prose = rec.prose
            focal_agent: str | None = rec.focal_agent
            goal_mode = rec.goal_mode
            scenario_id = rec.world.scenario_id
            rendering_index = (
                rec.world.agents.index(rec.focal_agent)
                if rec.focal_agent in rec.world.agents
                else 0
            )
        elif isinstance(rec, Mapping):
            for bad_k in _FORBIDDEN_RESCORE_OPTIONS:
                if rec.get(bad_k):
                    raise ValueError(
                        f"rescore_prose_records refuses record[{idx}] option {bad_k!r} that would print or write prose."
                    )
            raw_prose = (
                rec.get("prose")
                if "prose" in rec
                else rec.get("response_text")
                if "response_text" in rec
                else rec.get("raw_prose")
                if "raw_prose" in rec
                else rec.get("text")
            )
            if not isinstance(raw_prose, str):
                raise ValueError(f"record[{idx}] is missing a string 'prose' or 'response_text' field.")
            prose = raw_prose
            raw_world = rec.get("world")
            if isinstance(raw_world, World):
                world = raw_world
            elif "scenario_seed" in rec or "seed" in rec:
                seed_val = int(rec.get("scenario_seed", rec.get("seed")))
                scen_idx = int(rec.get("scenario_index", idx))
                world = world_from_scenario_seed(seed_val, index=scen_idx)
            else:
                raise ValueError(
                    f"record[{idx}] must provide a World instance in 'world' or an integer 'scenario_seed'/'seed'."
                )
            rendering_index = int(rec.get("rendering_index", 0))
            scenario_id = str(rec.get("scenario_id") or world.scenario_id)
            raw_focal = rec.get("focal_agent")
            if isinstance(raw_focal, str) and raw_focal:
                focal_agent = raw_focal
            elif 0 <= rendering_index < len(world.agents):
                focal_agent = world.agents[rendering_index]
            else:
                focal_agent = None
            goal_mode = str(rec.get("goal_mode") or DEFAULT_GOAL_MODE)
        else:
            raise ValueError(
                f"record[{idx}] must be a Mapping or RenderedScenario, got {type(rec).__name__}."
            )

        faults = collect_prose_faults(
            prose,
            world,
            focal_agent=focal_agent,
            goal_mode=goal_mode,
            checker_profile=checker_profile,
        )
        passed = len(faults) == 0
        fault_check_ids = [f.check_id for f in faults]
        fault_rule_ids = [f.rule_id for f in faults]
        primary_check_id = faults[0].check_id if faults else None
        primary_rule_id = faults[0].rule_id if faults else None
        reason_code = primary_check_id if primary_check_id is not None else "PASS"
        failure_kind = faults[0].failure_kind if faults else None
        rule_id_counts = dict(sorted(Counter(fault_rule_ids).items()))

        checked_prose = (
            splice_goal_tokens(prose, world).expanded_prose
            if (goal_mode == "splice" and world is not None and not any(f.check_id == "c_fidelity_goal" for f in faults))
            else prose
        )
        diag_records = (
            diagnose_rendered_prose(
                checked_prose,
                world,
                rendering_index=rendering_index,
                focal_agent=focal_agent,
                goal_mode=goal_mode,
                checker_profile=checker_profile,
            )
            if world is not None
            else ()
        )
        failed_event_indices_from_faults = {
            f.event_index
            for f in faults
            if f.event_index is not None
        }
        by_event_kind: dict[str, dict[str, int | bool]] = {}
        event_kind_passed: dict[str, bool] = {}
        if world is not None:
            for ev_idx, ev in enumerate(world.events):
                k = ev.kind
                entry = by_event_kind.setdefault(
                    k,
                    {"total": 0, "passed": 0, "failed": 0, "all_passed": True},
                )
                entry["total"] = int(entry["total"]) + 1
                diag_ok = (
                    ev_idx < len(diag_records)
                    and diag_records[ev_idx].seq_checker_status == "PASS"
                    and (ev_idx + 1) not in failed_event_indices_from_faults
                )
                if diag_ok:
                    entry["passed"] = int(entry["passed"]) + 1
                else:
                    entry["failed"] = int(entry["failed"]) + 1
                    entry["all_passed"] = False
            for k, entry in by_event_kind.items():
                event_kind_passed[k] = bool(entry["all_passed"])

        results.append(
            {
                "scenario_id": str(scenario_id),
                "rendering_index": int(rendering_index),
                "checker_version": str(checker_version),
                "checker_profile": str(checker_profile),
                "passed": bool(passed),
                "checks_passed": bool(passed),
                "reason_code": str(reason_code),
                "primary_check_id": primary_check_id,
                "primary_rule_id": primary_rule_id,
                "failure_kind": failure_kind,
                "fault_check_ids": list(fault_check_ids),
                "fault_rule_ids": list(fault_rule_ids),
                "rule_id_counts": dict(rule_id_counts),
                "event_kind_passed": dict(event_kind_passed),
                "by_event_kind": dict(by_event_kind),
            }
        )
    return results


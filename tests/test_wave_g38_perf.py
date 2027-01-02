"""Wave G38 performance & sealing regression tests (zero certification touches)."""

from __future__ import annotations

import json
from pathlib import Path

from udlab_generator.render import (
    MockWriter,
    _actor_precedes_verb_as_subject,
    _occluder_is_direct_object_of_move_verb,
    _ordered_from_to_positions,
    _sentence_has_folded_from_and_arrival,
    _sentence_states_non_arrival_action,
    _word_boundary_re,
)
from udlab_generator.sealing import verify_sealed_part, write_sealed_dataset
from udlab_generator.stage5_pipeline import (
    _load_sealed_b_prose_index,
    _read_sealed_b_prose_for_rendering,
)
from udlab_generator.world import generate_world, make_balanced_configs


def test_cached_regex_helpers_preserve_exact_semantics() -> None:
    world = generate_world(make_balanced_configs(1, base_seed=101)[0])
    actor = world.agents[0]
    other = world.agents[1]

    # Repeated calls reuse the compiled pattern from lru_cache.
    p1 = _word_boundary_re(actor.lower())
    p2 = _word_boundary_re(actor.lower())
    assert p1 is p2

    assert _actor_precedes_verb_as_subject(
        f"{actor.lower()} walked into the room.",
        actor,
        ("walked", "stepped"),
        world.agents,
    )
    assert not _actor_precedes_verb_as_subject(
        f"{actor.lower()} did not notice before {other.lower()} walked into the room.",
        actor,
        ("walked",),
        world.agents,
    )
    assert _ordered_from_to_positions("she moved from the hall into the study.", "hall", "study")
    assert _sentence_has_folded_from_and_arrival(
        "she walked from the hall into the study.", "hall", "study"
    )
    assert not _sentence_has_folded_from_and_arrival(
        "she walked from the hall heading to the study.", "hall", "study"
    )
    assert _sentence_states_non_arrival_action("she spoke at 60 db.", world, world.agents)
    occ = next(iter(world.occluders_by_room.values()))
    assert _occluder_is_direct_object_of_move_verb(f"she pushed the {occ.lower()}.", occ)
    assert _occluder_is_direct_object_of_move_verb(f"the {occ.lower()} was pushed aside.", occ)
    assert not _occluder_is_direct_object_of_move_verb(f"she stepped past the {occ.lower()}.", occ)


def test_stage5_sealed_b_prose_index_single_pass_load(tmp_path: Path) -> None:
    sealed_path = tmp_path / "responses.sealed.jsonl"
    rows = [
        {"scenario_id": "s1", "rendering_index": 0, "retry_form": "off", "response_text": "older B"},
        {"scenario_id": "s1", "rendering_index": 0, "retry_form": "off", "response_text": "latest B"},
        {"scenario_id": "s1", "rendering_index": 0, "retry_form": "stage5_s", "response_text": "ignore S"},
        {"scenario_id": "s1", "rendering_index": 0, "retry_form": "stage5_rung", "response_text": "ignore rung"},
        {"scenario_id": "s1", "rendering_index": 0, "retry_form": "stage5_rewrite", "response_text": "ignore rw"},
        {"scenario_id": "s2", "rendering_index": 1, "retry_form": "off", "response_text": "second rendering"},
    ]
    sealed_path.write_text(
        "\n".join(
            [
                "",
                "123",
                json.dumps(
                    {
                        "scenario_id": "s3",
                        "rendering_index": 0,
                        "retry_form": "off",
                        "response_text": "",
                    }
                ),
                *(json.dumps(r) for r in rows),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert _load_sealed_b_prose_index(tmp_path / "missing.jsonl") == {}
    idx = _load_sealed_b_prose_index(sealed_path)
    assert idx == {("s1", 0): "latest B", ("s2", 1): "second rendering"}
    assert (
        _read_sealed_b_prose_for_rendering(sealed_path, "s1", 0, preloaded_index=idx)
        == "latest B"
    )
    assert (
        _read_sealed_b_prose_for_rendering(sealed_path, "s1", 0, preloaded_index=None)
        == "latest B"
    )
    assert (
        _read_sealed_b_prose_for_rendering(sealed_path, "s2", 1, preloaded_index=idx)
        == "second rendering"
    )
    assert _read_sealed_b_prose_for_rendering(sealed_path, "s9", 0, preloaded_index=idx) is None


def test_write_and_verify_sealed_dataset_clean_and_external_verify(tmp_path: Path) -> None:
    worlds = [generate_world(cfg) for cfg in make_balanced_configs(4, base_seed=500)]
    writer = MockWriter()
    pairs = [writer.render_scenario_pair(w) for w in worlds]
    pub = tmp_path / "public"
    sealed = tmp_path / "sealed"
    receipt = write_sealed_dataset(pairs, pub, sealed, private_seed_hex="ab" * 32)
    assert receipt.num_scenarios == 4
    assert receipt.num_items == 8
    # External canonical verification runs unconditionally and passes.
    verify_sealed_part(pub, sealed)

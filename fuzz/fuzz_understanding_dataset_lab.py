"""Atheris fuzzing harness for understanding-dataset-lab CPU-only parsers and validators."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

try:
    import atheris  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    atheris = None

if atheris is not None:
    with atheris.instrument_imports():
        from udlab_generator import (
            RenderCheckError,
            SealingError,
            check_not_in_key_order,
            check_rendered_prose,
            generate_world,
            make_balanced_configs,
            parse_generation_refusal_metadata,
            parse_ollama_modelfile_parameters,
            parse_writer_prompt_requirements,
            render_world_template,
            resolve_sealed_failing_sentence,
            run_shortcut_probe,
            verify_sealed_part,
        )
        from udlab_generator.cli import run_probe_only
        from udlab_generator.render import _load_seed_bank_seeds
        from udlab_generator.sealing import _deserialize_world
else:
    from udlab_generator import (
        RenderCheckError,
        SealingError,
        check_not_in_key_order,
        check_rendered_prose,
        generate_world,
        make_balanced_configs,
        parse_generation_refusal_metadata,
        parse_ollama_modelfile_parameters,
        parse_writer_prompt_requirements,
        render_world_template,
        resolve_sealed_failing_sentence,
        run_shortcut_probe,
        verify_sealed_part,
    )
    from udlab_generator.cli import run_probe_only
    from udlab_generator.render import _load_seed_bank_seeds
    from udlab_generator.sealing import _deserialize_world


_BASE_WORLD = generate_world(make_balanced_configs(1, base_seed=20261030)[0])
_BASE_PROSE = render_world_template(_BASE_WORLD, _BASE_WORLD.agents[0])


def _consume_text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def TestOneInput(data: bytes) -> None:
    """Fuzz CPU-only config, prompt, prose, JSONL, and sealing parsers/validators."""
    if not data:
        return

    text = _consume_text(data)
    selector = data[0] % 8

    if selector == 0:
        parse_ollama_modelfile_parameters(text)
        return

    if selector == 1:
        try:
            parse_writer_prompt_requirements(text)
        except ValueError:
            pass
        return

    if selector == 2:
        try:
            check_rendered_prose(text, _BASE_WORLD, focal_agent=_BASE_WORLD.agents[0])
        except (RenderCheckError, ValueError):
            pass
        check_rendered_prose(text, _BASE_WORLD, focal_agent=_BASE_WORLD.agents[0], collect_all=True)
        # Also fuzz prose spliced against a valid baseline template.
        try:
            check_rendered_prose(
                _BASE_PROSE[:80] + text,
                _BASE_WORLD,
                focal_agent=_BASE_WORLD.agents[0],
            )
        except (RenderCheckError, ValueError):
            pass
        return

    if selector == 3:
        offset = int.from_bytes(data[1:3], "little", signed=False) - 10 if len(data) >= 3 else 0
        length = int.from_bytes(data[3:5], "little", signed=False) - 5 if len(data) >= 5 else 0
        resolve_sealed_failing_sentence(
            text,
            failing_sentence_sha256=text[:64],
            failing_sentence_offset=offset,
            failing_sentence_length=length,
        )
        return

    if selector == 4:
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            parse_generation_refusal_metadata(decoded)
            try:
                _deserialize_world(decoded)
            except SealingError:
                pass
        return

    if selector == 5:
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "keys.sealed.jsonl"
            jsonl_path.write_bytes(data[1:])
            try:
                run_probe_only(jsonl_path)
            except SealingError:
                pass

            seed_path = Path(tmp) / "seeds.json"
            seed_path.write_bytes(data[1:])
            try:
                _load_seed_bank_seeds(seed_path)
            except ValueError:
                pass
        return

    if selector == 6:
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            decoded = None
        rows = decoded if isinstance(decoded, list) else ([decoded] if decoded is not None else [])
        try:
            run_shortcut_probe(rows)
        except ValueError:
            pass
        try:
            check_not_in_key_order(rows, rows, decoded if isinstance(decoded, dict) else {})
        except SealingError:
            pass
        return

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pub_dir = root / "part_public"
        seal_dir = root / "sealed_store"
        pub_dir.mkdir()
        seal_dir.mkdir()
        (seal_dir / "keys.sealed.jsonl").write_bytes(data[1:])
        (seal_dir / "sealing.sealed.json").write_bytes(data[1:])
        (pub_dir / "items.jsonl").write_bytes(data[1:])
        (pub_dir / "part.json").write_bytes(data[1:])
        try:
            verify_sealed_part(pub_dir, seal_dir)
        except SealingError:
            pass


def main() -> None:
    if atheris is None:
        raise RuntimeError("atheris is required to run the fuzzer")
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()

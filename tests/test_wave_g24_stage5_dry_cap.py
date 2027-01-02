"""Wave G24 [cac4ea0d] — Stage 5 dry-run hard VRAM context cap enforcement tests."""

from __future__ import annotations

import pytest

from udlab_generator.cli import main
from udlab_generator.render import DEFAULT_WRITER_MAX_NUM_CTX, MaxNumCtxRefusalError
from udlab_generator.stage5_pipeline import run_stage5_dry


def test_run_stage5_dry_refuses_max_num_ctx_above_vram_ceiling() -> None:
    over_cap = DEFAULT_WRITER_MAX_NUM_CTX + 1
    with pytest.raises(MaxNumCtxRefusalError) as exc_info:
        run_stage5_dry(count=2, base_seed=20261030, stage5_plan_seed=1, max_num_ctx=over_cap)
    assert "MAX_NUM_CTX_CAP" in str(exc_info.value)


def test_cli_stage5_dry_exits_1_when_max_num_ctx_exceeds_vram_ceiling(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--stage5", "--dry", "--count", "2", "--max-num-ctx", str(DEFAULT_WRITER_MAX_NUM_CTX + 1024)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "MAX_NUM_CTX_CAP" in err


def test_run_stage5_dry_allows_max_num_ctx_at_ceiling() -> None:
    out = run_stage5_dry(
        count=2,
        base_seed=20261030,
        stage5_plan_seed=1,
        max_num_ctx=DEFAULT_WRITER_MAX_NUM_CTX,
    )
    assert out["scenarios"] == 2
    assert out["dry"] is True

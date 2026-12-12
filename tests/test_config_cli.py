import json
import subprocess
import sys
from pathlib import Path

import pytest
from halluhunter import PipelineConfig, HalluHunter, HalluHunterMH
from halluhunter.cli import main

ROOT = Path(__file__).resolve().parents[1]


def config(**kwargs):
    return PipelineConfig(out_file_name="test", topics_path=str(ROOT / "data/stem.json"), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(top_k=0),
        dict(batch_size=0),
        dict(hops=0),
        dict(number_of_loops=-1),
        dict(explore_constant=2),
        dict(low_accuracy_constant=-1),
        dict(question_type="invalid"),
        dict(mode="multi-hop", question_type="wh"),
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        config(**kwargs).validate()


def test_artifacts_checked_before_model_loading():
    with pytest.raises(ValueError, match="Required input file"):
        config(embedding_training=False).validate()


def test_dry_run_no_api_key_no_model_imports(capsys):
    assert (
        main(
            [
                "--out-file-name",
                "demo",
                "--topics-path",
                str(ROOT / "data/stem.json"),
                "--dry-run",
                "--neo4j-password",
                "dummy-secret",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "dummy-secret" not in output
    assert json.loads(output)["neo4j_password"] == "***"


def test_modes_and_legacy_import_alias():
    from algorithm.main import HalluHunter as LegacySingle
    from algorithm_mh.main import HalluHunterMH as LegacyMulti

    assert LegacySingle is HalluHunter
    assert LegacyMulti is HalluHunterMH
    assert HalluHunter(config=config()).mode == "single-hop"
    assert HalluHunterMH(config=config(mode="multi-hop", question_type="MC")).mode == "multi-hop"
    with pytest.raises(ValueError, match="requires mode"):
        HalluHunterMH(config=config())


def test_entrypoint_works_outside_checkout(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "halluhunter", "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--no-embedding-training" in proc.stdout
    assert "--batch_size" in proc.stdout


def test_constructor_does_not_resolve_llm_credentials():
    pipeline = HalluHunter(config=config())
    assert pipeline._llm is None
    assert pipeline.temperature == 0

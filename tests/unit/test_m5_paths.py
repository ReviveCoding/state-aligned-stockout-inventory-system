import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from inventory_ai import pipeline
from inventory_ai.config import DataConfig, PipelineConfig


@pytest.mark.parametrize("source", ["m5", "auto"])
@pytest.mark.parametrize("absolute", [False, True])
def test_loading_and_hashing_use_the_selected_root(tmp_path, monkeypatch, source, absolute):
    root = tmp_path / "project"
    archive = (tmp_path / "external.zip") if absolute else root / DataConfig().m5_zip_path
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_bytes(b"fixture")
    configured = str(archive) if absolute else DataConfig().m5_zip_path
    cfg = PipelineConfig(
        data=DataConfig(source=source, m5_zip_path=configured, allow_fallback=True)
    )
    monkeypatch.chdir(tmp_path)
    load = Mock(return_value=object())
    digest = Mock(wraps=pipeline.sha256_file)
    monkeypatch.setattr(pipeline, "load_m5_sample", load)
    monkeypatch.setattr(pipeline, "sha256_file", digest)
    monkeypatch.setattr(
        pipeline, "_prepare_panel", Mock(side_effect=RuntimeError("stop before fitting"))
    )

    with pytest.raises(RuntimeError, match="stop before fitting"):
        pipeline.run_pipeline(cfg, root)
    assert Path(load.call_args.args[0]) == archive
    digest.assert_called_once_with(archive)
    assert cfg.data.m5_zip_path == configured


def test_package_and_manifest_exclude_local_raw_data(tmp_path):
    root = tmp_path / "project"
    for name in (
        "pyproject.toml",
        "src/inventory_ai/pipeline.py",
        "configs/smoke.yaml",
        "scripts/run_pipeline.py",
        "scripts/run_sql_marts.py",
        "tests/integration/test_pipeline.py",
        "data/raw/.gitkeep",
        DataConfig().m5_zip_path,
        "data/raw/extracted/sales.csv",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    script = Path(__file__).resolve().parents[2] / "scripts/package_release.py"
    subprocess.run([sys.executable, str(script), "--root", str(root)], cwd=tmp_path, check=True)

    with ZipFile(tmp_path / "project.zip") as archive:
        names = {name.removeprefix("project/") for name in archive.namelist()}
        manifest = json.loads(archive.read("project/artifacts/package_manifest.json"))
    for files in (names, {item["path"] for item in manifest["files"]}):
        assert {name for name in files if name.startswith("data/raw/")} == {"data/raw/.gitkeep"}

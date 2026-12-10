"""The results reproduction script: its configs are valid and its pipeline runs."""
import importlib.util
import os
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("reproduce", ROOT / "experiments" / "reproduce.py")
reproduce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduce)

EXPERIMENTS = sorted(p.stem for p in (ROOT / "experiments" / "results").glob("*.yaml"))


def test_every_config_has_a_figure_and_a_result_table():
    assert EXPERIMENTS == sorted(reproduce.FIGURES)
    for name in EXPERIMENTS:
        assert (ROOT / "docs" / "results" / f"{name}.png").exists(), name
        assert (ROOT / "docs" / "results" / f"{name}.csv").exists(), name


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_configs_are_valid(name, tmp_path):
    spec = reproduce.load_experiment(name)
    trace = (spec.get("base") or {}).get("trace")
    if trace:
        # A stand-in for the trace, so the rest of the config is still checked
        path = tmp_path / "trace.csv"
        path.write_text("arrival_time,duration,gpus_required\n"
                        + "".join(f"{i * 60},{120 + i},{1 + i % 8}\n" for i in range(100)))
        spec["base"]["trace"] = {**trace, "path": str(path)}
    assert reproduce.configs(spec, workers=1)


def test_results_page_shows_every_figure():
    page = (ROOT / "docs" / "results.md").read_text()
    for name in EXPERIMENTS:
        assert f"(results/{name}.png)" in page, name
        assert f"experiments/results/{name}.yaml" in page, name


@pytest.mark.parametrize("name", ["tiers", "fragmentation", "baseline", "mig"])
def test_pipeline_writes_table_and_figure(name, tmp_path, monkeypatch):
    # The real config, shrunk so it runs in a second, writing to a temp dir
    spec = reproduce.load_experiment(name)
    spec["base"].update(n_jobs=150, seeds=[1, 2])
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / f"{name}.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(reproduce, "CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(reproduce, "OUT_DIR", str(tmp_path / "out"))

    reproduce.main([name, "--workers", "1"])

    table = pd.read_csv(tmp_path / "out" / f"{name}.csv")
    assert set(table["seeds"]) == {2}
    assert {"run", "scheduler", "avg_wait", "avg_wait_ci95"} <= set(table.columns)
    if name == "mig":
        assert {"partial_gpu_avg_wait", "whole_gpu_avg_wait_ci95"} <= set(table.columns)
    assert os.path.getsize(tmp_path / "out" / f"{name}.png") > 10_000


def test_missing_trace_skips_the_experiment(tmp_path, monkeypatch, capsys):
    spec = reproduce.load_experiment("pai")
    spec["base"]["trace"]["path"] = "no/such/trace.csv"
    (tmp_path / "pai.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(reproduce, "CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(reproduce, "OUT_DIR", str(tmp_path / "out"))
    reproduce.main(["pai"])
    assert "skipped" in capsys.readouterr().out
    assert not (tmp_path / "out" / "pai.csv").exists()


def test_bad_experiment_file_raises(tmp_path, monkeypatch):
    (tmp_path / "bad.yaml").write_text("base: {}\n")
    monkeypatch.setattr(reproduce, "CONFIG_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="expected title, base and runs"):
        reproduce.load_experiment("bad")

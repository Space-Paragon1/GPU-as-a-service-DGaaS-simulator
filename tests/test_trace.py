"""Trace replay: the CSV loader, windows, rescaling, the PAI converter, and configs."""
import math

import pandas as pd
import pytest

from gdaas_sim.config import ExperimentConfig
from gdaas_sim.runner import run_one
from gdaas_sim.workloads.pai import convert_pai
from gdaas_sim.workloads.pai import main as pai_main
from gdaas_sim.workloads.trace import TraceWorkload, load_trace


def write_csv(path, text):
    path.write_text(text.strip() + "\n")
    return str(path)


@pytest.fixture
def trace(tmp_path):
    # Out of order, with one bad row of each kind
    return write_csv(tmp_path / "trace.csv", """
id,submit,runtime,num_gpus,user,wait_sla
a,100,50,1,alice,
b,40,20,0.5,bob,5
c,160,30,2,alice,
d,220,10,1.2,carol,
e,250,,1,bob,
f,260,0,1,bob,
g,270,10,0,bob,
h,280,10,abc,bob,
""")


COLUMNS = {"job_id": "id", "arrival_time": "submit", "duration": "runtime",
           "gpus_required": "num_gpus", "tenant_id": "user", "max_wait": "wait_sla"}


def test_load_trace_maps_columns_cleans_and_sorts(trace):
    table = load_trace(trace, COLUMNS)
    assert table.rows == 8
    assert list(table.data["job_id"]) == ["b", "a", "c", "d"]  # sorted by arrival
    assert list(table.data["gpus_required"]) == [1, 1, 2, 2]   # fractions rounded up
    assert table.skipped == {"missing or non-numeric value": 2, "duration <= 0": 1,
                             "no GPUs": 1}


def test_generate_shifts_to_zero_and_keeps_fields(trace):
    jobs = TraceWorkload(trace, columns=COLUMNS).generate()
    assert [j.job_id for j in jobs] == ["b", "a", "c", "d"]
    assert [j.arrival_time for j in jobs] == [0.0, 60.0, 120.0, 180.0]
    assert jobs[0].tenant_id == "bob" and jobs[0].max_wait == 5.0
    assert jobs[1].max_wait is None and jobs[1].duration == 50.0


def test_time_scale_scales_every_time(trace):
    jobs = TraceWorkload(trace, columns=COLUMNS, time_scale=0.1).generate()
    assert [j.arrival_time for j in jobs] == pytest.approx([0, 6, 12, 18])
    assert jobs[0].duration == pytest.approx(2.0) and jobs[0].max_wait == pytest.approx(0.5)


def test_max_gpus_skips_wide_jobs(trace):
    table = load_trace(trace, COLUMNS, max_gpus=1)
    assert list(table.data["job_id"]) == ["b", "a"]
    assert table.skipped["more than 1 GPUs"] == 2


def test_windows_follow_the_seed(trace):
    wl = TraceWorkload(trace, columns=COLUMNS, n_jobs=2)
    assert wl.n_windows == 2
    assert [j.job_id for j in TraceWorkload(trace, COLUMNS, n_jobs=2, seed=0).generate()] \
        == ["b", "a"]
    assert [j.job_id for j in TraceWorkload(trace, COLUMNS, n_jobs=2, seed=1).generate()] \
        == ["c", "d"]
    assert [j.job_id for j in TraceWorkload(trace, COLUMNS, n_jobs=2, seed=3).generate()] \
        == ["c", "d"]
    # The second window starts at 0 too
    assert TraceWorkload(trace, COLUMNS, n_jobs=2, seed=1).generate()[0].arrival_time == 0.0
    # A window larger than the trace is the whole trace
    assert len(TraceWorkload(trace, COLUMNS, n_jobs=100).generate()) == 4


def test_offered_load_and_with_load(trace):
    wl = TraceWorkload(trace, columns=COLUMNS)
    # 4 jobs over 180 time units; GPU-time 20*1 + 50*1 + 30*2 + 10*2 = 150
    assert wl.recorded_rate == pytest.approx(4 / 180)
    assert wl.mean_gpu_demand == pytest.approx(150 / 4)
    assert wl.offered_load(2) == pytest.approx(150 / 180 / 2)

    busier = wl.with_load(0.9, 2)
    assert busier.offered_load(2) == pytest.approx(0.9)
    jobs = busier.generate()
    # Gaps are scaled by one factor, so their pattern is kept
    span = jobs[-1].arrival_time
    assert span == pytest.approx(150 / (0.9 * 2))
    assert [j.arrival_time / span for j in jobs] == pytest.approx([0, 1 / 3, 2 / 3, 1])
    assert [j.duration for j in jobs] == [20, 50, 30, 10]  # durations unchanged


def test_optional_fields(tmp_path):
    path = write_csv(tmp_path / "t.csv", """
arrival_time,duration,gpus_required,priority,deadline,estimated_duration,gpu_types,tier
0,10,1,3,50,30,H100|A100,
5,10,1,,25,,,spot
""")
    jobs = TraceWorkload(path, arrival_rate=0.8).generate()
    assert [j.job_id for j in jobs] == ["job_0000000", "job_0000001"]
    first, second = jobs
    assert first.tenant_id == "unknown"
    assert first.priority == 3 and first.deadline == 50.0
    assert first.estimated_duration == 30.0
    assert first.allowed_gpu_types == ("H100", "A100")
    assert second.tier == "spot" and second.preemptible and second.priority == 0
    assert second.estimated_duration is None and second.allowed_gpu_types is None
    # Arrivals compressed 2x (recorded rate 0.4 -> 0.8); the deadline moves with the job
    assert second.arrival_time == pytest.approx(2.5)
    assert second.deadline == pytest.approx(2.5 + 20)
    wl = TraceWorkload(path)
    assert wl.requirements() == {(1, ("H100", "A100")), (1, ())}


@pytest.mark.parametrize("text, columns, match", [
    ("a,b\n1,2", None, "no column 'arrival_time'"),
    ("arrival_time,duration,gpus_required\n0,1,1", {"tenant_id": "user"}, "no column 'user'"),
    ("arrival_time,duration,gpus_required\n0,1,1", {"bogus": "x"}, "Unknown trace field"),
    ("job_id,arrival_time,duration,gpus_required\nx,0,1,1\nx,1,1,1", None, "repeats job id"),
    ("arrival_time,duration,gpus_required,tier\n0,1,1,platinum", None, "unknown tier"),
    ("", None, "header row"),
])
def test_bad_traces_raise(tmp_path, text, columns, match):
    path = str(tmp_path / "bad.csv")
    with open(path, "w") as f:
        f.write(text)
    with pytest.raises(ValueError, match=match):
        load_trace(path, columns)


def test_missing_file_raises(tmp_path):
    with pytest.raises(ValueError, match="Can't read trace"):
        load_trace(str(tmp_path / "nope.csv"))


def test_no_usable_jobs_raises(tmp_path):
    path = write_csv(tmp_path / "t.csv", "arrival_time,duration,gpus_required\n0,0,1")
    with pytest.raises(ValueError, match="no usable jobs"):
        TraceWorkload(path).generate()


def test_rescaling_simultaneous_arrivals_raises(tmp_path):
    path = write_csv(tmp_path / "t.csv", "arrival_time,duration,gpus_required\n0,1,1\n0,2,1")
    wl = TraceWorkload(path)
    assert math.isinf(wl.recorded_rate)
    assert len(wl.generate()) == 2  # fine as recorded
    with pytest.raises(ValueError, match="same time"):
        wl.with_load(0.5, 4).generate()


@pytest.mark.parametrize("kwargs", [
    {"time_scale": 0}, {"n_jobs": 0}, {"arrival_rate": -1}, {"max_gpus": 0},
])
def test_bad_settings_raise(kwargs):
    with pytest.raises(ValueError):
        TraceWorkload("x.csv", **kwargs)


def test_with_load_rejects_non_positive(trace):
    with pytest.raises(ValueError, match="load must be > 0"):
        TraceWorkload(trace, COLUMNS).with_load(0, 4)


def test_cache_sees_edits(tmp_path):
    path = tmp_path / "t.csv"
    write_csv(path, "arrival_time,duration,gpus_required\n0,1,1")
    assert len(load_trace(str(path))) == 1
    write_csv(path, "arrival_time,duration,gpus_required\n0,1,1\n1,1,1")
    assert len(load_trace(str(path))) == 2


def test_run_one_replays_a_trace(trace):
    wl = TraceWorkload(trace, columns=COLUMNS).with_load(0.8, 4)
    result = run_one("fifo", total_gpus=4, workload=wl)
    assert result.summary["jobs_finished"] == 4
    assert result.summary["n_jobs"] == 4
    assert result.summary["load"] == pytest.approx(0.8)
    assert result.summary["arrival_rate"] == pytest.approx(wl.arrival_rate)
    assert "trace.csv: 4 jobs (4 rows skipped)" in wl.describe()


# --- Configs --------------------------------------------------------------------


def test_config_with_a_trace_sweeps_windows_and_loads(trace):
    cfg = ExperimentConfig(total_gpus=4, n_jobs=2, seeds=[0, 1], loads=[0.5, 0.9],
                           schedulers=["fifo"], trace={"path": trace, "columns": COLUMNS})
    wls = cfg.build_workloads()
    assert [w.seed for w in wls] == [0, 1, 0, 1]
    assert [w.offered_load(4) for w in wls] == pytest.approx([0.5, 0.5, 0.9, 0.9])
    assert cfg.n_points == 2


def test_config_trace_without_loads_replays_as_recorded(trace):
    cfg = ExperimentConfig(total_gpus=4, n_jobs=None, seeds=[1], schedulers=["fifo"],
                           trace={"path": trace, "columns": COLUMNS})
    assert cfg.loads is None and cfg.arrival_rates is None and cfg.n_points == 1
    (wl,) = cfg.build_workloads()
    assert wl.arrival_rate is None
    assert len(wl.generate()) == 4


def test_config_trace_with_arrival_rates(trace):
    cfg = ExperimentConfig(total_gpus=4, n_jobs=None, seeds=[1], schedulers=["fifo"],
                           arrival_rates=[0.1], trace={"path": trace, "columns": COLUMNS})
    (wl,) = cfg.build_workloads()
    assert wl.mean_rate == 0.1


@pytest.mark.parametrize("kwargs, match", [
    ({"trace": {"columns": {}}}, "at least a 'path'"),
    ({"trace": {"path": "PATH"}, "workload": {"n_tenants": 2}}, "not both"),
    ({"trace": {"path": "PATH", "seed": 3}}, "Unknown trace setting"),
    ({"trace": {"path": "PATH"}, "total_gpus": 1}, "the trace has jobs needing 2"),
    ({"trace": {"path": "PATH"}, "cluster": {"quotas": {"x": 1}}}, "smaller than the largest"),
    ({"n_jobs": None}, "n_jobs must be set"),
])
def test_bad_trace_configs_raise(trace, kwargs, match):
    if kwargs.get("trace", {}).get("path") == "PATH":
        kwargs["trace"] = {**kwargs["trace"], "path": trace, "columns": COLUMNS}
    kwargs.setdefault("total_gpus", 4)
    with pytest.raises(ValueError, match=match):
        ExperimentConfig(schedulers=["fifo"], **kwargs)


def test_config_trace_unknown_gpu_type_raises(tmp_path):
    path = write_csv(tmp_path / "t.csv", "arrival_time,duration,gpus_required,gpu_types\n"
                                         "0,1,1,V100")
    with pytest.raises(ValueError, match="the trace names"):
        ExperimentConfig(total_gpus=4, schedulers=["fifo"], trace={"path": path})


def test_config_max_gpus_lets_a_wide_trace_run(trace):
    cfg = ExperimentConfig(total_gpus=1, n_jobs=None, seeds=[1], schedulers=["fifo"],
                           trace={"path": trace, "columns": COLUMNS, "max_gpus": 1})
    (wl,) = cfg.build_workloads()
    assert run_one("fifo", 1, wl).summary["jobs_finished"] == 2


# --- PAI converter ---------------------------------------------------------------


@pytest.fixture
def pai_tables(tmp_path):
    # Made-up rows in the PAI table layout (no header)
    job = write_csv(tmp_path / "job.csv", """
j1,i1,u1,Terminated,100.0,300.0
j2,i2,u2,Terminated,50.0,90.0
j3,i3,u1,Failed,60.0,70.0
j4,i4,u3,Terminated,80.0,200.0
j5,i5,u3,Running,90.0,
""")
    task = write_csv(tmp_path / "task.csv", """
j1,worker,2,Terminated,110.0,300.0,600.0,29.3,50.0,T4
j1,ps,1,Terminated,105.0,290.0,600.0,29.3,100.0,V100
j2,tensorflow,1,Terminated,50.0,90.0,600.0,29.3,25.0,MISC
j3,tensorflow,1,Failed,60.0,70.0,600.0,29.3,100.0,MISC
j4,tensorflow,1,Terminated,80.0,200.0,600.0,29.3,,
j5,tensorflow,1,Running,90.0,,600.0,29.3,100.0,MISC
""")
    return job, task


def test_convert_pai_joins_and_filters(pai_tables):
    df = convert_pai(*pai_tables)
    assert list(df.columns) == ["job_id", "arrival_time", "duration", "gpus_required",
                                "tenant_id", "trace_gpu_type"]
    # j3 failed, j4 used no GPU, j5 is still running
    assert list(df["job_id"]) == ["j2", "j1"]
    j1 = df.set_index("job_id").loc["j1"]
    assert j1["arrival_time"] == 100.0          # submission
    assert j1["duration"] == 300.0 - 105.0      # first launch to last completion
    assert j1["gpus_required"] == 2 * 0.5 + 1.0
    assert j1["trace_gpu_type"] == "T4|V100"
    assert list(convert_pai(*pai_tables, statuses=["Terminated", "Failed"])["job_id"]) \
        == ["j2", "j3", "j1"]


def test_pai_cli_output_loads_as_a_trace(pai_tables, tmp_path, capsys):
    out = str(tmp_path / "pai.csv")
    pai_main([*pai_tables, out])
    assert "Wrote 2 jobs" in capsys.readouterr().out
    jobs = TraceWorkload(out, columns={"tenant_id": "tenant_id"}).generate()
    assert [(j.job_id, j.gpus_required, j.tenant_id) for j in jobs] == [
        ("j2", 1, "u2"), ("j1", 2, "u1")]
    assert pd.read_csv(out)["gpus_required"].tolist() == [0.25, 2.0]


def test_example_pai_config_is_valid(tmp_path):
    import yaml

    repo = __import__("pathlib").Path(__file__).resolve().parent.parent
    data = yaml.safe_load((repo / "experiments" / "config_pai.yaml").read_text())
    # A small stand-in for the converted trace, in the converter's output format
    data["trace"]["path"] = write_csv(tmp_path / "pai.csv", "\n".join(
        ["job_id,arrival_time,duration,gpus_required,tenant_id,trace_gpu_type"]
        + [f"j{i},{i * 60},{300 + i},{(i % 9) + 0.5},u{i % 4},T4" for i in range(50)]))
    data["n_jobs"] = 10
    cfg = ExperimentConfig(**data)
    assert cfg.n_points == 3 and len(cfg.build_workloads()) == 15
    assert cfg.base_workload().table.skipped == {"more than 8 GPUs": 5}  # 8.5 rounds up

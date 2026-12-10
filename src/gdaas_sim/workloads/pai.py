"""
Convert the Alibaba PAI GPU trace (``cluster-trace-gpu-v2020``) to a trace CSV.

The trace records two months of a production cluster with over 6,500 GPUs on
about 1,800 machines (https://github.com/alibaba/clusterdata, "MLaaS in the
Wild", NSDI '22). It may be used for research or study; it isn't bundled
here. Download and unpack the job and task tables:

    curl -O https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/pai_job_table.tar.gz
    curl -O https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/pai_task_table.tar.gz
    tar -xzf pai_job_table.tar.gz && tar -xzf pai_task_table.tar.gz
    python -m gdaas_sim.workloads.pai pai_job_table.csv pai_task_table.csv pai_trace.csv

One output row per job:
  job_id         the job's name
  arrival_time   job submission time, in seconds
  duration       first task launch to last task completion, in seconds
  gpus_required  sum over the job's tasks of instances x GPUs per instance.
                 PAI shares GPUs, so this is often fractional; the loader
                 rounds it up to whole GPUs
  tenant_id      the (hashed) user
  trace_gpu_type the GPU models the job ran on (MISC, T4, P100, V100, V100M32),
                 kept for reference; map it to ``gpu_types`` only on a cluster
                 that defines those types

Jobs that used no GPU, have no completion time, or (by default) didn't finish
successfully ("Terminated") are left out.
"""
from __future__ import annotations

import argparse
from typing import Iterable, List, Optional

import pandas as pd

# The tables ship without a header row
JOB_COLUMNS = ["job_name", "inst_id", "user", "status", "start_time", "end_time"]
TASK_COLUMNS = ["job_name", "task_name", "inst_num", "status", "start_time", "end_time",
                "plan_cpu", "plan_mem", "plan_gpu", "gpu_type"]
OUTPUT_COLUMNS = ["job_id", "arrival_time", "duration", "gpus_required", "tenant_id",
                  "trace_gpu_type"]


def convert_pai(job_csv: str, task_csv: str,
                statuses: Iterable[str] = ("Terminated",)) -> pd.DataFrame:
    """Join the PAI job and task tables into one row per job (see the module docstring)."""
    jobs = pd.read_csv(job_csv, header=None, names=JOB_COLUMNS,
                       usecols=["job_name", "user", "status", "start_time"])
    tasks = pd.read_csv(task_csv, header=None, names=TASK_COLUMNS,
                        usecols=["job_name", "inst_num", "start_time", "end_time",
                                 "plan_gpu", "gpu_type"])
    # plan_gpu is a percentage of one GPU per instance (50 = half a GPU)
    tasks["gpus"] = tasks["inst_num"].fillna(0) * tasks["plan_gpu"].fillna(0) / 100.0
    per_job = tasks.groupby("job_name").agg(
        launch=("start_time", "min"),
        complete=("end_time", "max"),
        gpus=("gpus", "sum"),
        trace_gpu_type=("gpu_type", _types),
    )
    out = jobs[jobs["status"].isin(list(statuses))].merge(
        per_job, left_on="job_name", right_index=True, how="inner")
    out = out[(out["gpus"] > 0) & out["complete"].notna() & out["start_time"].notna()]
    out = out.assign(duration=out["complete"] - out["launch"])
    out = out[out["duration"] > 0]
    out = out.rename(columns={"job_name": "job_id", "start_time": "arrival_time",
                              "user": "tenant_id", "gpus": "gpus_required"})
    out["gpus_required"] = out["gpus_required"].round(4)
    return out.sort_values("arrival_time", kind="stable")[OUTPUT_COLUMNS].reset_index(drop=True)


def _types(values: pd.Series) -> str:
    return "|".join(sorted({str(v) for v in values.dropna()}))


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Convert the Alibaba PAI 2020 GPU trace to a "
                                             "gdaas-sim trace CSV")
    ap.add_argument("job_table", help="pai_job_table.csv")
    ap.add_argument("task_table", help="pai_task_table.csv")
    ap.add_argument("output", help="trace CSV to write")
    ap.add_argument("--statuses", nargs="+", default=["Terminated"],
                    help="job statuses to keep (default: Terminated; the trace also has "
                         "Failed, Running and Waiting)")
    args = ap.parse_args(argv)
    df = convert_pai(args.job_table, args.task_table, args.statuses)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df):,} jobs to {args.output}")


if __name__ == "__main__":  # pragma: no cover
    main()

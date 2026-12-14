"""Collect fixed rank and worker events from an isolated B300 acceptance run."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time


INPUTS = {"profile": "driver", "model": "hgx-b300", "nccl-ranks": "8"}
RANK = re.compile(r"\brank ([0-7])\b", re.IGNORECASE)
INFO = re.compile(r":\d+:(\d+)\s+\[\d+\]\s+NCCL INFO\s+(.*)")
TIMINGS = re.compile(
    r"\btotal (\d+\.\d+) \(kernels (\d+\.\d+), alloc (\d+\.\d+), "
    r"bootstrap (\d+\.\d+), allgathers (\d+\.\d+), topo (\d+\.\d+), "
    r"graphs (\d+\.\d+), connections (\d+\.\d+), rest (\d+\.\d+)"
)
TIMING_KEYS = ("total", "kernels", "allocation", "bootstrap", "allgathers",
               "topology", "graphs", "connections", "rest")


def read_event(line, ranks_by_thread):
    if info := INFO.search(line):
        thread_id, message = info.groups()
        if rank_match := RANK.search(message):
            ranks_by_thread[thread_id] = int(rank_match[1])
        rank = ranks_by_thread.get(thread_id)
        if message.endswith("- Init START"):
            return {"event": "nccl_rank_init_start", "rank": rank}
        if message.startswith("Bootstrap timings total "):
            seconds = re.match(r"Bootstrap timings total (\d+\.\d+)", message)
            if seconds:
                return {"event": "nccl_bootstrap_complete", "rank": rank, "seconds": float(seconds[1])}
        if " Net devices" in message and rank_match:
            return {"event": "nccl_rank_peer_discovery", "rank": rank}
        if message.endswith("- Init COMPLETE"):
            return {"event": "nccl_rank_init_complete", "rank": rank}
        if message.startswith("Init timings") and (timings := TIMINGS.search(message)):
            return {"event": "nccl_rank_timings", "rank": rank,
                    "seconds": dict(zip(TIMING_KEYS, map(float, timings.groups())))}
        return None
    if match := re.search(r"\bNCCL_RANK_([0-7])_CUDA_CONTEXT_READY\b", line):
        return {"event": "cuda_rank_context_ready", "rank": int(match[1])}
    if re.search(r"\bNCCL_COMM_INIT_START\b", line):
        return {"event": "nccl_init_all_start"}
    if match := re.search(r"\bNCCL_PHASE_COMM_INIT_SECONDS=(\d+\.\d+)\b", line):
        return {"event": "nccl_init_all_complete", "seconds": float(match[1])}
    if match := re.search(r"\bNCCL_ALLREDUCE_RANK_([0-7])_ELEMENTS=(\d+)\b", line):
        return {"event": "nccl_rank_allreduce_readback", "rank": int(match[1]), "elements": int(match[2])}
    if match := re.search(r"\bGPU_VFIO_TEST_RESULT=(\d{1,3})\b", line):
        return {"event": "guest_exit", "code": int(match[1])}
    if match := re.search(r"HGX B300 8-rank NCCL AllReduce recorded (\d+) NVLink write bytes", line):
        return {"event": "modeled_nvlink_write_bytes", "bytes": int(match[1])}
    return None


def acceptance_processes(parent, binary):
    pending = [parent]
    processes = {}
    while pending:
        pid = pending.pop()
        proc = Path("/proc") / str(pid)
        try:
            executable = (proc / "exe").readlink()
            if executable == binary:
                processes["gpu"] = proc
            elif executable.name == "qemu-system-x86_64":
                processes["qemu"] = proc
            else:
                pending.extend(map(int, (proc / "task" / str(pid) / "children").read_text().split()))
        except OSError:
            continue
    return processes


def thread_stats(proc, pattern):
    threads = []
    for task in (proc / "task").glob("[0-9]*"):
        try:
            name = (task / "comm").read_text().strip()
            match = pattern.fullmatch(name)
            if not match:
                continue
            state = (task / "stat").read_text().rsplit(")", 1)[1].split()[0]
            cpu_ns, wait_ns, slices = map(int, (task / "schedstat").read_text().split())
        except (OSError, IndexError, ValueError):
            continue
        item = {"tid": int(task.name), "state": state, "cpu_ns": cpu_ns,
                "runqueue_wait_ns": wait_ns, "timeslices": slices}
        if match.lastindex:
            item["vcpu"] = int(match[1])
        threads.append(item)
    return threads


def cgroup_cpu_stats(processes):
    root = Path("/sys/fs/cgroup")
    groups = {}
    for role, proc in processes.items():
        try:
            membership = (proc / "cgroup").read_text().splitlines()
        except OSError:
            continue
        relative = next((line[3:].lstrip("/") for line in membership if line.startswith("0::")), None)
        if relative is None:
            continue
        path = root / relative
        for depth, group in enumerate((path, *path.parents)):
            groups.setdefault(group, {})[role] = depth
            if group == root:
                break
    stats = []
    for group, scopes in groups.items():
        record = {"ancestor_depth": scopes}
        for filename, keys in (
            ("cpu.stat", {"usage_usec", "nr_periods", "nr_throttled", "throttled_usec"}),
            ("cpu.stat.local", {"throttled_usec"}),
        ):
            if (group / filename).is_file():
                raw = (group / filename).read_text().splitlines()
                record[filename] = {key: int(value) for key, value in map(str.split, raw) if key in keys}
        if (group / "cpu.max").is_file():
            quota, period = (group / "cpu.max").read_text().split()
            record["cpu.max"] = {"quota_usec": None if quota == "max" else int(quota),
                                 "period_usec": int(period)}
        if "cpu.stat" in record:
            stats.append(record)
    return stats


def sample_host(probe, binary, started, destination, complete):
    worker_pattern = re.compile(r"gpu-work")
    vcpu_pattern = re.compile(r"CPU (\d+)/KVM")
    schedstats = int(Path("/proc/sys/kernel/sched_schedstats").read_text())
    clock_ticks = os.sysconf("SC_CLK_TCK")
    with destination.open("w") as output:
        while probe.poll() is None:
            processes = acceptance_processes(probe.pid, binary)
            if processes:
                workers = thread_stats(processes["gpu"], worker_pattern) if "gpu" in processes else []
                vcpus = thread_stats(processes["qemu"], vcpu_pattern) if "qemu" in processes else []
                with Path("/proc/stat").open() as proc_stat:
                    cpu_fields = proc_stat.readline().split()
                cgroups = cgroup_cpu_stats(processes)
                output.write(json.dumps({
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                    "workers": workers, "vcpus": vcpus, "cgroups": cgroups,
                    "schedstats_enabled": schedstats, "runner_logical_cpus": len(os.sched_getaffinity(0)),
                    "runner_steal_ticks": int(cpu_fields[8]), "clock_ticks_per_second": clock_ticks,
                }) + "\n")
                output.flush()
                if len(workers) == 8 and len(vcpus) == 4 and cgroups:
                    complete.set()
            try:
                probe.wait(timeout=5)
            except subprocess.TimeoutExpired:
                continue


def main(directory):
    os.umask(0o077)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    env = {**os.environ, "VIRTUAL_GPU_ACTION_INPUTS": json.dumps(INPUTS)}
    binary = Path("build/virtual-gpu").resolve(strict=True)
    ready = set()
    sampled_host = threading.Event()
    ranks_by_thread = {}
    # Raw guest lines remain on the disposable runner. Artifacts contain only
    # fixed event labels and numeric fields, including on acceptance failures.
    with (directory / "guest.raw.log").open("w") as raw, (directory / "communicator.jsonl").open("w") as events:
        with subprocess.Popen([sys.executable, "scripts/action-test.py"], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as probe:
            host = directory / "host-scheduling.jsonl"
            sampler = threading.Thread(target=sample_host, args=(probe, binary, started, host, sampled_host))
            sampler.start()
            for line in probe.stdout:
                raw.write(line)
                if event := read_event(line, ranks_by_thread):
                    event["elapsed_seconds"] = round(time.monotonic() - started, 3)
                    events.write(json.dumps(event) + "\n")
                    events.flush()
                    if event["event"] == "nccl_rank_init_complete":
                        ready.add(event["rank"])
            result = probe.wait()
            sampler.join()
        events.write(json.dumps({"event": "acceptance_exit", "code": result}) + "\n")
    print(f"Acceptance exit {result}. Captured communicator completion for {len(ready)}/8 ranks.")
    if result == 0 and (ready != set(range(8)) or not sampled_host.is_set()):
        raise SystemExit("The passing run is missing rank completions or complete host scheduling samples.")
    raise SystemExit(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

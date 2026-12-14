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


def model_process(parent, binary):
    pending = [parent]
    while pending:
        pid = pending.pop()
        proc = Path("/proc") / str(pid)
        try:
            if (proc / "exe").readlink() == binary:
                return proc
            pending.extend(map(int, (proc / "task" / str(pid) / "children").read_text().split()))
        except OSError:
            continue
    return None


def sample_workers(probe, binary, started, destination):
    clock_ticks = os.sysconf("SC_CLK_TCK")
    with destination.open("w") as output:
        while probe.poll() is None:
            proc = model_process(probe.pid, binary)
            workers = []
            if proc is not None:
                for task in (proc / "task").glob("[0-9]*"):
                    try:
                        if (task / "comm").read_text().strip() != "gpu-work":
                            continue
                        fields = (task / "stat").read_text().rsplit(")", 1)[1].split()
                        ticks = int(fields[11]) + int(fields[12])
                        workers.append({"tid": int(task.name), "state": fields[0],
                                        "cpu_seconds": round(ticks / clock_ticks, 3)})
                    except (OSError, IndexError):
                        continue
            if workers:
                output.write(json.dumps({"elapsed_seconds": round(time.monotonic() - started, 3),
                                         "workers": workers}) + "\n")
                output.flush()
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
    ranks_by_thread = {}
    # Raw guest lines remain on the disposable runner. Artifacts contain only
    # fixed event labels and numeric fields, including on acceptance failures.
    with (directory / "guest.raw.log").open("w") as raw, (directory / "communicator.jsonl").open("w") as events:
        with subprocess.Popen([sys.executable, "scripts/action-test.py"], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as probe:
            workers = directory / "workers.jsonl"
            sampler = threading.Thread(target=sample_workers, args=(probe, binary, started, workers))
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
    if result == 0 and (ready != set(range(8)) or workers.stat().st_size == 0):
        raise SystemExit("The passing run did not capture all rank completions and worker samples.")
    raise SystemExit(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

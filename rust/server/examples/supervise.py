#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run `vllm-riva-rs frontend` as `vllm serve` runs it, with a stand-in engine.

Binds the HTTP listener and the two ZMQ listeners, starts the frontend on
them, starts `standin_engine`, waits for `/ready`, runs `grpc_load`, stops
the frontend with SIGTERM and prints the CPU time of the frontend during the
load and of the stand-in. Standard
library only. It measures the frontend's own CPU; the stand-in computes
nothing, so latency and throughput here say nothing about a real engine.

    supervise.py --frontend vllm-riva-rs --engine standin_engine \
        --load grpc_load --model <checkpoint dir> --streams 64 --seconds 60
"""

import argparse
import json
import os
import resource
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


def listener(port: int = 0) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen(1024)
    os.set_inheritable(sock.fileno(), True)
    return sock


def cpu(usage: resource.struct_rusage) -> float:
    return usage.ru_utime + usage.ru_stime


def process_cpu(pid: int) -> float:
    """The CPU seconds a running process has used, user and system."""
    try:
        with open(f"/proc/{pid}/stat") as file:
            # The fields after the command, which may hold spaces.
            fields = file.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except FileNotFoundError:
        pass
    # Elsewhere `ps` prints [[dd-]hh:]mm:ss.cc.
    text = subprocess.run(
        ["ps", "-o", "cputime=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    if not text:
        sys.exit(f"process {pid} is gone")
    days, _, clock = text.rpartition("-")
    seconds = 0.0
    for part in clock.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds + 86400 * int(days or 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("frontend", "engine", "load", "model"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--streams", type=int, default=64)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--chunk-ms", type=int, default=160)
    parser.add_argument("--clip-seconds", type=int, default=15)
    parser.add_argument("--step-ms", type=int, default=20)
    parser.add_argument("--vocabulary", type=int, default=8)
    parser.add_argument("--lookahead", type=int, default=1)
    parser.add_argument(
        "--narrow-rows",
        action="store_true",
        help="set experimental_narrow_rows; the stand-in logs the row width it reads",
    )
    args = parser.parse_args()

    http, zmq_in, zmq_out, grpc = listener(), listener(), listener(), listener()
    grpc_port = grpc.getsockname()[1]
    grpc.close()
    http_port = http.getsockname()[1]
    work = tempfile.mkdtemp(prefix="riva-standin-")
    config = os.path.join(work, "riva.json")
    with open(config, "w") as file:
        json.dump(
            {
                "grpc_bind": f"127.0.0.1:{grpc_port}",
                "load_shed_max_sessions": 2 * args.streams + 16,
            },
            file,
        )
    args_json = {
        "model_tag": args.model,
        "served_model_name": ["nemotron-asr"],
        "host": "127.0.0.1",
        "port": http_port,
        "config_format": "nemotron_asr_streaming",
        "tokenizer_mode": "nemotron_asr_streaming",
        "max_num_seqs": 2 * args.streams,
        "hf_overrides": {
            "num_lookahead_tokens": args.lookahead,
            "experimental_narrow_rows": args.narrow_rows,
        },
        "shutdown_timeout": 60,
        "model_capabilities": ["transcription", "persistent_state"],
    }
    fds = [http.fileno(), zmq_in.fileno(), zmq_out.fileno()]
    frontend = subprocess.Popen(
        [
            args.frontend, "frontend",
            "--listen-fd", str(fds[0]),
            "--input-listener-fd", str(fds[1]),
            "--output-listener-fd", str(fds[2]),
            "--engine-start-index", "0", "--engine-count", "1",
            "--data-parallel-size", "1",
            "--args-json", json.dumps(args_json),
        ],
        pass_fds=fds,
        env={**os.environ, "VLLM_RIVA_CONFIG": config},
        stdout=open(os.path.join(work, "frontend.log"), "w"),
        stderr=subprocess.STDOUT,
    )
    address = lambda sock: "tcp://127.0.0.1:%d" % sock.getsockname()[1]
    engine = subprocess.Popen(
        [args.engine, address(zmq_in), address(zmq_out), str(args.step_ms),
         str(args.vocabulary)],
        stderr=open(os.path.join(work, "engine.log"), "w"),
    )
    try:
        out = ""
        for _ in range(150):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{http_port}/ready", timeout=1):
                    break
            except OSError:
                time.sleep(0.2)
        else:
            sys.exit(f"the frontend did not become ready; see {work}/frontend.log")
        # The frontend's CPU is read at the start and the end of the load,
        # so startup and shutdown are left out.
        before = process_cpu(frontend.pid)
        engine_before = process_cpu(engine.pid)
        started = time.monotonic()
        load = subprocess.Popen(
            [args.load, f"http://127.0.0.1:{grpc_port}", str(args.streams),
             str(args.seconds), str(args.chunk_ms), str(args.clip_seconds)],
            stdout=subprocess.PIPE, text=True,
        )
        out, _ = load.communicate()
        wall = time.monotonic() - started
        seconds = process_cpu(frontend.pid) - before
        engine_seconds = process_cpu(engine.pid) - engine_before
    finally:
        frontend.send_signal(signal.SIGTERM)
        _, status, frontend_usage = os.wait4(frontend.pid, 0)
        engine.kill()
        engine.wait()
    if not out.strip():
        sys.exit(f"the load printed no result; see {work}/frontend.log")
    result = json.loads(out)
    result.update(
        load_exit=load.returncode,
        frontend_exit=os.waitstatus_to_exitcode(status),
        wall_seconds=round(wall, 1),
        frontend_cpu_seconds=round(seconds, 2),
        frontend_cpu_whole_run_seconds=round(cpu(frontend_usage), 2),
        frontend_cores=round(seconds / wall, 3),
        frontend_cpu_us_per_message=round(1e6 * seconds / max(result["messages"], 1), 1),
        engine_cpu_seconds=round(engine_seconds, 2),
        engine_log=open(os.path.join(work, "engine.log")).read().splitlines(),
        logs=work,
    )
    print(json.dumps(result))
    if load.returncode != 0 or result["frontend_exit"] != 0 or not result["clips"]:
        sys.exit("the run failed: its figures are not a measurement")


if __name__ == "__main__":
    main()

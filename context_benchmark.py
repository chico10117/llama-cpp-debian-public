#!/usr/bin/env python3
"""Compare near-limit 4K and 8K llama-server contexts on the Debian laptop."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.error
import urllib.request


SERVER = Path("~/llama.cpp/build/bin/llama-server").expanduser()
MODEL = Path("~/Downloads/Qwen3.8-27B-OBLITERATED-IQ4_XS.gguf").expanduser()
RESULTS = Path("~/llama.cpp/run-logs/context-comparison-before-cleaning").expanduser()
URL = "http://127.0.0.1:11434"

CASES = (
    {"name": "ctx4096", "ctx": 4096, "repetitions": 3500},
    {"name": "ctx8192", "ctx": 8192, "repetitions": 7000},
)


def find_coretemp() -> Path | None:
    for entry in Path("/sys/class/hwmon").iterdir():
        try:
            if (entry / "name").read_text().strip() == "coretemp":
                return entry / "temp1_input"
        except OSError:
            continue
    return None


CORETEMP = find_coretemp()


def cpu_temp_c() -> float:
    try:
        return int(CORETEMP.read_text().strip()) / 1000 if CORETEMP else 0.0
    except OSError:
        return 0.0


def gpu_stats() -> dict[str, float | int]:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used,memory.free,power.draw,clocks.current.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        values = [value.strip() for value in output.splitlines()[0].split(",")]
        return {
            "temp_c": float(values[0]),
            "used_mib": int(values[1]),
            "free_mib": int(values[2]),
            "power_w": float(values[3]),
            "sm_mhz": int(values[4]),
        }
    except Exception:
        return {"temp_c": 0.0, "used_mib": 0, "free_mib": 0, "power_w": 0.0, "sm_mhz": 0}


def process_rss_kib(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def mem_available_kib() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    return 0


def wait_for_cool(target_c: float = 70.0, timeout_seconds: int = 300) -> None:
    started = time.monotonic()
    last_report = 0.0
    while time.monotonic() - started < timeout_seconds:
        gpu = gpu_stats()
        cpu = cpu_temp_c()
        elapsed = time.monotonic() - started
        if elapsed - last_report >= 30 or last_report == 0:
            print(f"[cooling] elapsed={elapsed:.0f}s gpu={gpu['temp_c']}C cpu={cpu}C", flush=True)
            last_report = elapsed
        if gpu["temp_c"] <= target_c and cpu <= target_c:
            return
        time.sleep(5)


def wait_until_ready(process: subprocess.Popen[bytes], timeout_seconds: int = 180) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {process.returncode}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2):
                return
        except (OSError, urllib.error.URLError):
            time.sleep(1)
    raise TimeoutError("llama-server did not become ready")


def stop_server(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def run_case(case: dict[str, int | str]) -> dict[str, object]:
    wait_for_cool()
    name = str(case["name"])
    context = int(case["ctx"])
    log_path = RESULTS / f"{name}-server.log"
    response_path = RESULTS / f"{name}-response.json"
    command = [
        str(SERVER),
        "--model", str(MODEL),
        "--ctx-size", str(context),
        "--threads", "6",
        "--threads-batch", "6",
        "--n-gpu-layers", "20",
        "--host", "127.0.0.1",
        "--port", "11434",
        "--parallel", "1",
        "--batch-size", "512",
        "--ubatch-size", "256",
        "--flash-attn", "on",
        "--fit", "off",
        "-lv", "4",
    ]

    with log_path.open("wb") as log_file:
        process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            wait_until_ready(process)
            prompt = (
                "Read the following repeated marker sequence as a context-load benchmark. "
                + (" alpha" * int(case["repetitions"]))
                + "\nReply with exactly DONE."
            )
            payload = {
                "model": "Qwen3.8-27B-OBLITERATED-IQ4_XS.gguf",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 32,
                "temperature": 0,
                "reasoning_budget_tokens": 0,
            }
            request = urllib.request.Request(
                f"{URL}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            start_gpu = gpu_stats()
            start_cpu = cpu_temp_c()
            samples: dict[str, float | int] = {
                "peak_gpu_c": 0.0,
                "peak_cpu_c": 0.0,
                "peak_gpu_mib": 0,
                "min_gpu_free_mib": 999999,
                "peak_gpu_power_w": 0.0,
                "min_sm_mhz": 999999,
                "max_sm_mhz": 0,
                "peak_rss_kib": 0,
                "min_mem_available_kib": 2**63 - 1,
            }
            stop = threading.Event()
            sample_started = time.monotonic()
            last_report = [sample_started]

            def monitor() -> None:
                while not stop.is_set():
                    gpu = gpu_stats()
                    cpu = cpu_temp_c()
                    samples["peak_gpu_c"] = max(samples["peak_gpu_c"], gpu["temp_c"])
                    samples["peak_cpu_c"] = max(samples["peak_cpu_c"], cpu)
                    samples["peak_gpu_mib"] = max(samples["peak_gpu_mib"], gpu["used_mib"])
                    samples["min_gpu_free_mib"] = min(samples["min_gpu_free_mib"], gpu["free_mib"])
                    samples["peak_gpu_power_w"] = max(samples["peak_gpu_power_w"], gpu["power_w"])
                    if gpu["sm_mhz"]:
                        samples["min_sm_mhz"] = min(samples["min_sm_mhz"], gpu["sm_mhz"])
                    samples["max_sm_mhz"] = max(samples["max_sm_mhz"], gpu["sm_mhz"])
                    samples["peak_rss_kib"] = max(samples["peak_rss_kib"], process_rss_kib(process.pid))
                    samples["min_mem_available_kib"] = min(
                        samples["min_mem_available_kib"], mem_available_kib()
                    )
                    now = time.monotonic()
                    if now - last_report[0] >= 30:
                        print(
                            f"[progress] {name} elapsed={now-sample_started:.0f}s "
                            f"gpu={gpu['temp_c']}C cpu={cpu}C vram={gpu['used_mib']}MiB "
                            f"sm={gpu['sm_mhz']}MHz",
                            flush=True,
                        )
                        last_report[0] = now
                    stop.wait(1)

            print(
                f"[start] {name} requested_ctx={context} gpu={start_gpu['temp_c']}C cpu={start_cpu}C",
                flush=True,
            )
            thread = threading.Thread(target=monitor, daemon=True)
            thread.start()
            started = time.monotonic()
            with urllib.request.urlopen(request, timeout=2400) as response:
                data = json.load(response)
            wall_seconds = time.monotonic() - started
            stop.set()
            thread.join(timeout=5)
            response_path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
            usage = data.get("usage") or {}
            timings = data.get("timings") or {}
            choice = (data.get("choices") or [{}])[0]
            result = {
                "name": name,
                "configured_context": context,
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "prompt_tok_s": timings.get("prompt_per_second"),
                "generation_tok_s": timings.get("predicted_per_second"),
                "prompt_seconds": (timings.get("prompt_ms") or 0) / 1000,
                "generation_seconds": (timings.get("predicted_ms") or 0) / 1000,
                "wall_seconds": wall_seconds,
                "start_gpu_c": start_gpu["temp_c"],
                "start_cpu_c": start_cpu,
                "peak_gpu_c": samples["peak_gpu_c"],
                "peak_cpu_c": samples["peak_cpu_c"],
                "peak_gpu_mib": samples["peak_gpu_mib"],
                "min_gpu_free_mib": samples["min_gpu_free_mib"],
                "peak_gpu_power_w": samples["peak_gpu_power_w"],
                "min_sm_mhz": None if samples["min_sm_mhz"] == 999999 else samples["min_sm_mhz"],
                "max_sm_mhz": samples["max_sm_mhz"],
                "peak_process_rss_mib": samples["peak_rss_kib"] / 1024,
                "min_system_mem_available_mib": samples["min_mem_available_kib"] / 1024,
            }
            print("[done] " + json.dumps(result), flush=True)
            return result
        finally:
            stop_server(process)


def main() -> None:
    if not SERVER.is_file() or not MODEL.is_file():
        raise SystemExit("llama-server or model is missing")
    RESULTS.mkdir(parents=True, exist_ok=True)
    results = [run_case(case) for case in CASES]
    (RESULTS / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

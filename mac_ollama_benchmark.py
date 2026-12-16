#!/usr/bin/env python3
"""Benchmark the Mac's local Ollama model against the recorded Debian suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import threading
import time
import urllib.request


URL = "http://127.0.0.1:11434"
MODEL = "qwen3.8-9b-mega:latest"
DEFAULT_RESULTS = Path("results/mac-ollama-qwen3.8-9b-mega-final")

CODING_CASES = (
    {
        "name": "test1_code",
        "num_ctx": 4096,
        "num_predict": 768,
        "prompt": (
            "Write a Python function that receives a list of transactions with "
            "amount and currency, groups them by currency, sums each group, and "
            "returns a dict. Include pytest tests."
        ),
    },
    {
        "name": "test2_debugging",
        "num_ctx": 4096,
        "num_predict": 768,
        "prompt": (
            "Find the bug or bugs in this Python function, explain them, and "
            "provide a corrected implementation with pytest tests:\n\n"
            "def unique_sorted(values):\n"
            "    result = []\n"
            "    for value in values:\n"
            "        if value not in result:\n"
            "            result.append(value)\n"
            "    return result.sort()"
        ),
    },
    {
        "name": "test3_fastapi",
        "num_ctx": 4096,
        "num_predict": 2048,
        "prompt": (
            "Design a FastAPI endpoint for receiving webhook events idempotently. "
            "Use SQLite, explain the data model, race-condition handling and "
            "provide production-quality Python code."
        ),
    },
)

CONTEXT_CASES = (
    {"name": "ctx4096", "num_ctx": 4096, "repetitions": 3500},
    {"name": "ctx8192", "num_ctx": 8192, "repetitions": 7000},
)


def post_json(path: str, payload: dict, timeout: int = 1800) -> dict:
    request = urllib.request.Request(
        f"{URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def get_json(path: str, timeout: int = 10) -> dict:
    with urllib.request.urlopen(f"{URL}{path}", timeout=timeout) as response:
        return json.load(response)


def command_output(command: list[str]) -> str:
    return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()


def ollama_rss_mib() -> float:
    output = command_output(["ps", "-axo", "rss=,command="])
    total_kib = 0
    for line in output.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        rss, command = parts
        if (
            "ollama serve" in command
            or "ollama runner" in command
            or "/ollama/llama-server" in command
        ):
            try:
                total_kib += int(rss)
            except ValueError:
                continue
    return total_kib / 1024


def ollama_ps() -> str:
    try:
        return command_output(["ollama", "ps"])
    except subprocess.CalledProcessError as error:
        return error.output.strip()


def rate(count: int | None, duration_ns: int | None) -> float | None:
    if not count or not duration_ns:
        return None
    return count / (duration_ns / 1_000_000_000)


def run_case(case: dict, *, think: bool, results: Path = DEFAULT_RESULTS) -> dict:
    name = case["name"]
    prompt = case.get("prompt")
    if prompt is None:
        prompt = (
            "Read the following repeated marker sequence as a context-load benchmark. "
            + (" alpha" * case["repetitions"])
            + "\nReply with exactly DONE."
        )

    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": think,
        "keep_alive": "15m",
        "options": {
            "num_ctx": case["num_ctx"],
            "num_predict": case.get("num_predict", 32),
            "temperature": case.get("temperature", 0),
            "seed": 42,
        },
    }

    stop = threading.Event()
    peak_rss = [ollama_rss_mib()]
    started = time.monotonic()

    def monitor() -> None:
        last_report = started
        while not stop.wait(0.5):
            peak_rss[0] = max(peak_rss[0], ollama_rss_mib())
            now = time.monotonic()
            if now - last_report >= 30:
                print(
                    f"[progress] {name} elapsed={now-started:.0f}s "
                    f"ollama_rss={peak_rss[0]:.0f}MiB",
                    flush=True,
                )
                last_report = now

    print(
        f"[start] {name} ctx={case['num_ctx']} "
        f"max_output={case.get('num_predict', 32)} think={think}",
        flush=True,
    )
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        response = post_json("/api/chat", payload)
    finally:
        stop.set()
        thread.join(timeout=2)
    wall_seconds = time.monotonic() - started
    peak_rss[0] = max(peak_rss[0], ollama_rss_mib())

    (results / f"{name}-response.json").write_text(
        json.dumps(response, ensure_ascii=False, indent=2) + "\n"
    )
    message = response.get("message") or {}
    result = {
        "name": name,
        "model": response.get("model"),
        "configured_context": case["num_ctx"],
        "think": think,
        "done": response.get("done"),
        "done_reason": response.get("done_reason"),
        "prompt_tokens": response.get("prompt_eval_count"),
        "output_tokens": response.get("eval_count"),
        "prompt_seconds": (response.get("prompt_eval_duration") or 0) / 1_000_000_000,
        "generation_seconds": (response.get("eval_duration") or 0) / 1_000_000_000,
        "load_seconds": (response.get("load_duration") or 0) / 1_000_000_000,
        "total_seconds_reported": (response.get("total_duration") or 0) / 1_000_000_000,
        "wall_seconds": wall_seconds,
        "prompt_tok_s": rate(
            response.get("prompt_eval_count"), response.get("prompt_eval_duration")
        ),
        "generation_tok_s": rate(response.get("eval_count"), response.get("eval_duration")),
        "peak_ollama_rss_mib": peak_rss[0],
        "thinking_chars": len(message.get("thinking") or ""),
        "content_chars": len(message.get("content") or ""),
        "ollama_ps": ollama_ps(),
    }
    print("[done] " + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retry-fastapi-no-think",
        action="store_true",
        help="repeat only the FastAPI test with Ollama thinking disabled",
    )
    parser.add_argument(
        "--coding-context",
        type=int,
        default=4096,
        help="context size used for every coding case (default: 4096)",
    )
    parser.add_argument(
        "--coding-max-output",
        type=int,
        help="override the output-token limit for every coding case",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0,
        help="sampling temperature used for benchmark requests (default: 0)",
    )
    parser.add_argument(
        "--fastapi-no-think-only",
        action="store_true",
        help="run only the FastAPI case with thinking disabled",
    )
    parser.add_argument(
        "--coding-only",
        action="store_true",
        help="run the three coding cases without the separate context-load cases",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="disable thinking for every coding and context case",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
        help=f"output directory (default: {DEFAULT_RESULTS})",
    )
    args = parser.parse_args()
    results = args.results
    coding_cases = [
        {
            **case,
            "num_ctx": args.coding_context,
            "temperature": args.temperature,
            **(
                {"num_predict": args.coding_max_output}
                if args.coding_max_output is not None
                else {}
            ),
        }
        for case in CODING_CASES
    ]

    if args.retry_fastapi_no_think:
        if not results.exists():
            raise SystemExit(f"Primary result directory does not exist: {results}")
        case = dict(coding_cases[2])
        case["name"] = "test3_fastapi_no_think"
        result = run_case(case, think=False, results=results)
        (results / "test3_fastapi_no_think-summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        summary_path = results / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["quality_retry_no_think"] = result
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        return 0

    if results.exists():
        raise SystemExit(f"Refusing to overwrite existing results: {results}")
    results.mkdir(parents=True)

    tags = get_json("/api/tags")
    if not any(model.get("name") == MODEL for model in tags.get("models", [])):
        raise SystemExit(f"Model is not installed: {MODEL}")

    show = post_json("/api/show", {"model": MODEL})
    metadata = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "macos": platform.platform(),
        "machine": platform.machine(),
        "processor": command_output(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memory_bytes": int(command_output(["sysctl", "-n", "hw.memsize"])),
        "ollama_version": command_output(["ollama", "--version"]),
        "model": MODEL,
        "coding_context": args.coding_context,
        "coding_max_output": args.coding_max_output,
        "temperature": args.temperature,
        "thinking": not args.no_thinking,
        "model_details": show.get("details"),
        "model_info": show.get("model_info"),
    }
    (results / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )

    print("[warmup] loading model on Metal", flush=True)
    post_json(
        "/api/chat",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "stream": False,
            "think": False,
            "keep_alive": "15m",
            "options": {
                "num_ctx": args.coding_context,
                "num_predict": 8,
                "temperature": args.temperature,
                "seed": 42,
            },
        },
    )
    print("[warmup] " + ollama_ps().replace("\n", " | "), flush=True)

    if args.fastapi_no_think_only:
        case = dict(coding_cases[2])
        case["name"] = "test3_fastapi_no_think"
        result = run_case(case, think=False, results=results)
        summary = {
            "metadata": metadata,
            "coding": [],
            "context": [],
            "quality_retry_no_think": result,
        }
        (results / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
        print(f"[complete] results={results}", flush=True)
        return 0

    coding = [
        run_case(case, think=not args.no_thinking, results=results)
        for case in coding_cases
    ]
    context = []
    if not args.coding_only:
        context = [
            run_case(case, think=not args.no_thinking, results=results)
            for case in CONTEXT_CASES
        ]
    summary = {
        "metadata": metadata,
        "coding": coding,
        "context": context,
        "coding_average_prompt_tok_s": sum(item["prompt_tok_s"] for item in coding) / len(coding),
        "coding_average_generation_tok_s": sum(item["generation_tok_s"] for item in coding)
        / len(coding),
    }
    (results / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"[complete] results={results}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

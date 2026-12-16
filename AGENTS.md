# AGENTS.md — Debian llama.cpp CUDA server

## Scope

This directory is the source of truth for the local LLM server running on
a Debian laptop with a 6 GB NVIDIA GPU. Continue from the existing
installation and measurements; do not repeat setup or replace working
components without evidence that it is necessary.

The Mac connects to the Debian inference server through an SSH tunnel.

## Current deployment (2026-12-15): Qwen4

The service runs **Huihui Qwen4-35B-A3B abliterated UD-Q3_K_XL** (MoE, 3B active).
The full comparison against Qwen3.6 is kept in private notes (not included).

- Model: `/data/models/qwen4/Qwen4-35B-A3B-UD-Q3_K_XL-0000{1,2}-of-00002.gguf`
  (from `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF`, `unsloth/UD-Q3_K_XL/`).
  Needs the newer llama.cpp at `/data/llama.cpp-qwen4` (`--moe-cache-mib`, lazy mmap).
- API alias: `qwen4-35b-a3b`. Unit: repo copy of `llama-qwen.service` is current;
  the Qwen3.6 unit is saved on Debian as `llama-qwen.service.bak-20261215-qwen36`.
- Config: all `ffn_*_exps` on CPU (gx0) plus `--moe-cache-mib 1024` (GPU cache of hot
  experts), ctx 65536, q8_0 KV, `--ctx-checkpoints 32 --checkpoint-min-step 0`,
  `--cache-ram 0`, `--reasoning off`. About 5.1-5.25 GB VRAM used, 0.7-0.85 GB free.
- Vision: `--mmproj /data/models/qwen4/mmproj-BF16.gguf --no-mmproj-offload` (projector on
  CPU, it does not fit in VRAM; from the same Huihui repo, `unsloth/`). `/props` reports
  vision and video. A 1024x560 image is ~620 prompt tokens, ~22 s to encode.
- Measured: 15-28 tok/s generation (about 10 when thermally throttled), 150-500 tok/s
  prompt processing. Tool calling works with thinking off and low.
- Thinking: send `chat_template_kwargs: {"enable_thinking": true, "reasoning_effort":
  "low"|"high"|"xhigh"}`, or `{"enable_thinking": false}` for off. `reasoning_effort`
  alone fails with HTTP 500 ("Conflicting thinking settings") because the server
  default is off. The template default effort is `high`, which overthinks (it spent
  10K tokens without answering a FastAPI task); `low` is the useful level.
- Mac client `qwen`: `/effort off|low|high|xhigh` uses the native levels, with client
  safety caps of 4K and 12K reasoning tokens for low and high (budget forcing as
  below) and no cap for xhigh. The model name shown comes from the server.
- The Mac also runs the pi coding agent against this server:
  https://github.com/chico10117/pi-qwen4-local

## Previous deployment (2026-11-09 to 2026-12-15): Qwen3.6

The service ran **Huihui Qwen3.6-35B-A3B abliterated Q4_K** (MoE, 3B
active), not the 27B described in the historical sections below. It won the
2026-11-09 comparison on both quality and speed; raw data is in
`results/qwen36-*` and `results/qwen38-*`, and the driver is `moe_benchmark.py`.

- Model: `~/models/Huihui-Qwen3.6-35B-A3B-abliterated-ggml-model-Q4_K.gguf`
  (21,712,409,824 bytes, sha256 `63b75afb...0cf81`, from
  `huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF`)
- API alias: `qwen3.6-35b-a3b`
- Units: on demand since 2026-12-12 (see "systemd service"). Repo copies of
  `llama-qwen.service`, `llama-qwen-proxy.socket`, `llama-qwen-proxy.service`
  and both helper scripts are current. The previous always-on unit is saved on
  Debian as `llama-qwen.service.bak-20261212-always-on`, and the 27B unit as
  `llama-qwen.service.27b-backup`.
- Config: `--n-gpu-layers 99`, experts of layers 36-39 on CUDA0 and all other
  `ffn_*_exps` on CPU (`-ot`, first match wins), ctx 32768, q8_0 KV, batch
  2048 / ubatch 512, 6 threads. About 4.6 GB VRAM used, 1.3 GB free.
- Measured: ~21-24 tok/s generation when cool, 9-12 tok/s thermally
  throttled; 140-200 tok/s prompt processing.
- Thinking: do not use `reasoning_budget_tokens` (Qwen3.6 continues reasoning
  inside the visible answer when cut). Toggle with
  `chat_template_kwargs: {"enable_thinking": false|true}`.
- Mac client: `qwen` (symlink `~/.local/bin/qwen` -> `qwen-chat.sh`) opens the
  tunnel if needed and runs `chat.py` from the repo `.venv` (prompt_toolkit TUI
  with a footer: effort, context %, tok/s, Debian GPU/CPU temps via one SSH
  session). `/effort off|low|medium|high|max` sets a client-enforced reasoning
  cap (0/512/2K/8K/none): at the cap the client stops the stream and resends
  the partial reasoning as an assistant prefill so the model answers.
  `/config` (or `qwen --config`) prints server and client settings.
- Known model quirk (verified 2026-11-10): in long multi-turn chats this model
  sometimes emits `<|im_end|>` mid-sentence, usually right after a markdown
  heading, once sampling picks a lower-probability token (EOS then gets 60-87%).
  Reproduced via `/completion` (`stop_type=eos`) on CUDA and CPU-only, with q8_0
  and f16 KV, ubatch 512 and 2048, with and without prompt cache, and with
  presence_penalty 0/0.5 and min_p 0.1, so it is the weights, not this setup.
  `chat.py` repairs it: when an answer ends mid-sentence (`looks_cut`), it
  continues from that point via assistant prefill, first 24 tokens with
  `<|im_end|>`/`</think>` banned, then normally (max 2 repairs). A 34-message
  soak test passed with 2 automatic repairs and correct recall.

## Hosts and network

- SSH: `ssh gpu-box`, an SSH alias (mine goes through a reverse tunnel on a
  VPS, so it works away from the home LAN). The Mac client defaults to `gpu-box`;
  override it with `QWEN_SSH_HOST`.
- Debian hostname: `debian`
- The public entry point is `127.0.0.1:11434` on Debian, owned by the systemd
  socket `llama-qwen-proxy.socket`. `llama-server` itself binds only to
  `127.0.0.1:11444`, behind the proxy. Both stay on loopback.
- The Mac accesses it through `127.0.0.1:11435` using an SSH local forward.
- Never bind the server to `0.0.0.0`, expose port 11434 to the LAN, modify the
  router, or open firewall ports for this service.

Tunnel command:

```sh
ssh -fNT \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -L 127.0.0.1:11435:127.0.0.1:11434 \
  gpu-box
```

Before starting another tunnel, check whether the port is already occupied:

```sh
lsof -nP -iTCP:11435 -sTCP:LISTEN
```

## Debian hardware and software baseline

- Debian 12 Bookworm, x86_64
- Kernel observed during setup: `6.1.0-52-amd64`
- CPU: Intel Core i7-10750H, 6 cores / 12 threads
- RAM: approximately 15 GiB
- Swap: approximately 977 MiB
- GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM
- NVIDIA driver: `535.309.01`
- CUDA compatibility reported by `nvidia-smi`: 12.2
- Installed CUDA toolkit / `nvcc`: 11.8.89
- Compute capability targeted by the build: 8.6

Driver 535 works with the CUDA build and inference. Do not upgrade it merely
because 550 exists. At setup time, the configured Debian 12 repositories only
offered the 535 branch; obtaining 550 would have required mixing distribution
branches. Never replace NVIDIA packages, update the kernel, or reboot without
first explaining the exact need and obtaining user authorization.

## llama.cpp installation

- Official repository: `https://github.com/ggml-org/llama.cpp`
- Checkout: `~/llama.cpp`
- Commit: `ad6c66839af3c5646fba8c6c2e2087a1e4e38948`
- Reported version/build: `0.4.0-dev`, build 10950
- CUDA build directory: `~/llama.cpp/build`
- Binaries: `~/llama.cpp/build/bin/`
- Build log: `~/llama.cpp/build-cuda.log`
- Local CMake installation: `~/.local/opt/cmake-3.25.1`
- The build used the official CMake CUDA path, `GGML_CUDA=ON`, architecture 86,
  and GCC/G++ 11.

Expected binaries:

```text
~/llama.cpp/build/bin/llama-server
~/llama.cpp/build/bin/llama-cli
~/llama.cpp/build/bin/llama-bench
```

Do not pull or rebuild `llama.cpp` as a routine first step. Record the old and
new commits and rerun the relevant benchmarks if an update is requested.

## Model (historical, 27B; deleted from Debian 2026-11-09)

- Path: `~/Downloads/Qwen3.8-27B-OBLITERATED-IQ4_XS.gguf`
- Exact file size: 15,420,450,080 bytes
- Human-readable size: 14.36 GiB / 15.42 GB
- Architecture reported by llama.cpp: Qwen 3.5 family (`qwen35`)
- Parameters: approximately 27.32B
- Quantization: IQ4_XS, approximately 4.25 bits per weight
- API model alias: `qwen3.8-27b-iq4-xs`

Warnings about unused `blk.64`/next-token-prediction tensors were non-fatal.
Standard inference loaded correctly.

## 27B server configuration (historical)

The 27B benchmark used 20 of 66 loadable layers on the GPU, a 4096-token
context, and six CPU threads.

```sh
~/llama.cpp/build/bin/llama-server \
  --model ~/Downloads/Qwen3.8-27B-OBLITERATED-IQ4_XS.gguf \
  --alias qwen3.8-27b-iq4-xs \
  --ctx-size 4096 \
  --threads 6 \
  --threads-batch 6 \
  --n-gpu-layers 20 \
  --host 127.0.0.1 \
  --port 11434 \
  --parallel 1 \
  --batch-size 512 \
  --ubatch-size 256 \
  --flash-attn on \
  --fit off \
  --cache-ram 0
```

`--cache-ram 0` disabled the prompt cache to fit the laptop's roughly 15 GiB
of RAM.

Observed offload trade-off from short tests:

| GPU layers | Approx. VRAM | Prompt tok/s | Generation tok/s | Assessment |
|---:|---:|---:|---:|---|
| 12 | 3,472 MiB | 12.76 | 2.27 | Stable |
| 16 | 4,300 MiB | 13.29 | 2.47 | Stable |
| 20 | 5,132 MiB | 14.19 | 2.65 | Recommended |
| 21 | 5,338 MiB | 13.98 | 2.70 | Aggressive |
| 22 | 5,546 MiB | 14.17 | 2.76 | Only about 389 MiB free |

Do not optimize for filling all 6 GB of VRAM. Preserve several hundred MiB of
headroom for generation and desktop GPU use.

## systemd service

The deployment uses systemd user units running as the regular user (`Linger=yes`). Since
2026-12-12 the server runs on demand, at the owner's request, so the GPU, RAM
and swap stay free when nobody uses it:

1. `llama-qwen-proxy.socket` (enabled) listens on `127.0.0.1:11434`.
2. The first connection starts `llama-qwen-proxy.service`, which runs
   `systemd-socket-proxyd --exit-idle-time=4h 127.0.0.1:11444`. It `Requires=`
   and comes up `After=` `llama-qwen.service`.
3. `llama-qwen.service` (static, not enabled) serves on `127.0.0.1:11444`.
   Its `ExecStartPost=llama-qwen-wait-ready.sh` polls `/health`, so the proxy
   only forwards once the model is loaded (~13 s warm, up to ~1 min cold;
   `TimeoutStartSec=300`).
4. After 4 h without connections the proxy exits, and `StopWhenUnneeded=yes`
   stops `llama-qwen.service`.

Since 2026-12-14 the model file lives on the data partition: `~/models` is a
symlink to `/data/models` (`/dev/nvme0n1p8`, ext4, `nofail` in fstab). After a
reboot `nvidia_uvm` is not loaded by itself, and `llama-qwen` cannot load it
(`NoNewPrivileges` blocks the setuid `nvidia-modprobe`), which fails with
`ggml_cuda_init: failed to initialize CUDA`. The system unit
`/etc/systemd/system/nvidia-uvm-init.service` (enabled) runs
`nvidia-modprobe -u -c=0` at boot to prevent that.

`llama-qwen` being `inactive` is the normal idle state. An open keep-alive
connection counts as use and keeps the server up. `chat.py` waits up to 300 s
for the first answer and prints "Despertando Qwen…" during a cold start.

Inspect the units and the API from the Mac:

```sh
ssh gpu-box 'systemctl --user is-active llama-qwen-proxy.socket llama-qwen-proxy llama-qwen'
ssh gpu-box 'journalctl --user -u llama-qwen -u llama-qwen-proxy --no-pager -n 100'
ssh gpu-box 'curl -fsS --max-time 120 http://127.0.0.1:11434/health'
```

Safe operations, on Debian:

```sh
systemctl --user stop llama-qwen-proxy.service      # stop now; the next connection restarts it
systemctl --user restart llama-qwen.service         # reload the model, e.g. after editing flags
systemctl --user daemon-reload                       # after editing any unit
```

For isolated benchmarks, stop `llama-qwen-proxy.socket` and the proxy service,
then hit `127.0.0.1:11444` directly or run a manual server, and re-enable the
socket afterwards. Do not run a second server on 11434 while the socket owns it.

## API settings and smoke tests

Run these checks from the Mac. `qwen --check` opens the tunnel when needed.

```sh
qwen --check
qwen --config
```

For a generation smoke test, use the `qwen4-35b-a3b` example over
`http://127.0.0.1:11435/v1`. [README.md](README.md#usar-la-api-desde-la-macbook)

The chat defaults to `off` (no thinking), with 4096 tokens for generation.
See the [effort levels](INSTRUCCIONES.md#ajustes-del-chat) and
[sampling parameters](SAMPLING.md).

## 27B benchmarks before fan cleaning (historical)

All results below used 20 GPU layers, six CPU threads, context 4096, batch 512,
ubatch 256, and Flash Attention unless otherwise stated.

| Test | Prompt tokens | Output tokens | Prompt tok/s | Generation tok/s | Wall time | Peak RSS | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python code + pytest | 85 | 478 | 23.64 | 2.56 | 190.1 s | 10,225 MiB | 5,188 MiB |
| Python debugging | 112 | 416 | 29.19 | 2.54 | 166.4 s | 10,633 MiB | 5,173 MiB |
| FastAPI + SQLite | 84 | 1,273 | 23.73 | 2.20 | 582.4 s | 10,176 MiB | 5,144 MiB |

Arithmetic mean: 25.52 prompt tok/s and 2.43 generation tok/s.

The successful FastAPI run finished naturally, but its answer should not be
treated as production-ready code. An earlier 768-token attempt exhausted its
token limit in reasoning and returned no visible content; it is not the final
FastAPI result.

Context comparison with near-limit synthetic prompts:

| Context | Actual prompt | Prompt tok/s | Generation tok/s | Wall time | Peak RSS | Peak VRAM | Minimum free VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 3,571 | 141.81 | 2.43 | 37.98 s | 10,332 MiB | 5,238 MiB | 697 MiB |
| 8192 | 7,071 | 131.95 | 2.02 | 69.02 s | 10,568 MiB | 5,354 MiB | 581 MiB |

Both contexts completed without OOM. The f16 KV cache was 256 MiB at 4K and
512 MiB at 8K. The 27B deployment used context 4096 for its higher throughput
and greater VRAM and thermal margin.

Prompt throughput is not generation throughput. Long prompts are processed in
batches and therefore reached 132-142 prompt tok/s; autoregressive generation
remained around 2.0-2.6 tok/s.

## Mac 9B comparison

The local `qwen3.8-9b-mega:latest` was later rerun with context 32K, output up
to 4,096 tokens, temperature 0.6, seed 42, and thinking disabled. It averaged
13.53 generation tok/s and peaked at approximately 6,713 MiB Ollama RSS. The
matched Ornith 1.5 9B MLX run averaged 15.59 tok/s with a 5.28 GB MLX Metal
peak. Ornith was about 15% faster, but it was not consistently more accurate:
Qwen won the short transaction case, debugging was mixed, and both generated
fatally defective FastAPI implementations. Details are in
`MAC_OLLAMA_32K_BENCHMARK.md`.

## September thermal baseline (historical)

These measurements intentionally represent the laptop before its internal fans
were cleaned. Sustained tests reached 100 C CPU and 94 C GPU. NVIDIA reported
software thermal slowdown, and observed GPU clocks fell as low as 210 MHz.

The user explicitly authorized continuing despite thermal throttling. Still:

- Do not present these numbers as post-cleaning performance.
- Repeat the same benchmark suite after the cooling system is cleaned.
- Watch `nvidia-smi` and CPU sensors during sustained tests.
- Stop a test if the machine becomes unstable or reports hardware errors.
- Frozen gel packs can cause condensation; they must not contact the chassis,
  vents, or electronics directly.

## Mac Ollama 9B versus Debian 27B (historical)

The Mac's previous local setup ran Ollama (harness not included). Its main
abliterated model is `qwen3.8-9b-mega:latest`: Qwen 3.5-family architecture,
9.0B parameters, Q4_K_M, approximately 5.6 GB. Ollama 0.32.14 runs it 100% on
the Apple M3 Metal GPU with Flash Attention and Q8 KV cache.

Do not describe the Mac and Debian result as a same-model hardware benchmark.
The Mac model was 9B and the Debian model was 27.32B. In the coding suite, Mac
averaged 11.35 generation tok/s versus Debian's 2.43 tok/s (4.67x), but the Mac
hit its output limit in all three tests. It returned no visible FastAPI answer
with thinking enabled; a no-thinking retry was also truncated before the
endpoint. Debian produced more complete answers overall. Long-prompt ingestion
was faster on Debian: 141.81 vs 101.27 tok/s at 4K and 131.95 vs 88.59 at 8K.

See `MAC_OLLAMA_COMPARISON.md` for the complete analysis. The benchmark script
is `mac_ollama_benchmark.py`; final raw data is under
`results/mac-ollama-qwen3.8-9b-mega-final/`.

A Mac-only 32K follow-up is documented in `MAC_OLLAMA_32K_BENCHMARK.md`. With
the original output caps, 4K and 32K produced byte-identical responses in all
three short-prompt cases, while 32K used roughly 0.5-0.7 GiB more process RSS.
With a 4096-token output limit, the Python and debugging cases stopped naturally
and became complete. The thinking-enabled FastAPI case still spent all 4096
tokens in reasoning and returned no visible answer; its no-thinking retry
degenerated into repeated enum members and was also truncated. Raw data is in
`results/mac-ollama-qwen3.8-9b-mega-coding-ctx32768/` and
`results/mac-ollama-qwen3.8-9b-mega-coding-ctx32768-max4096/`.

A Mac-only FastAPI retry at temperature 0.6 and with thinking disabled stopped
naturally at 2,779 tokens, 12.13 tok/s, and 230.0 seconds. It eliminated the
repetition loop but produced non-runnable SQLAlchemy code and remained worse
than Debian for this task. See
`results/mac-ollama-qwen3.8-9b-mega-fastapi-ctx32768-temp06/`.

## Result files in this directory

- `INSTRUCCIONES.md`: human-facing Spanish setup and troubleshooting guide.
- `chat.py`: terminal client for the tunneled API with optional `prompt_toolkit`.
- `SAMPLING.md`: current sampling parameters vs. Qwen's official values, with
  the reasoning for each and the pending A/B test plan (Spanish).
- `MAC_OLLAMA_COMPARISON.md`: Mac Ollama 9B versus Debian llama.cpp 27B report.
- `MAC_OLLAMA_32K_BENCHMARK.md`: Mac-only 32K coding rerun and quality review.
- `mac_ollama_benchmark.py`: reproducible Mac Ollama speed benchmark.
- `REPORT.md`: historical 27B report and configuration.
- `README.md`: reproduction entry points.
- `llama-qwen.service`: local copy of the deployed systemd user unit.
- `context_benchmark.py`: reproducible 4K/8K benchmark driver.
- `results/bench-before-cleaning-ctx4096-t6-ngl20/`: coding benchmark JSON and
  server logs.
- `results/context-comparison-before-cleaning/`: 4K/8K comparison JSON and logs.

Use `summary.json` files for machine-readable measurements. Preserve the raw
JSON and logs; write post-cleaning runs to a new clearly named directory rather
than overwriting this baseline.

## Safety and continuation rules

1. Inspect current service, memory, VRAM, temperatures, disk space, and source
   commit before making changes.
2. Do not update the kernel, NVIDIA driver, CUDA packages, or BIOS without an
   evidenced compatibility problem and explicit user authorization.
3. Do not reboot Debian without explicit authorization.
4. Do not remove NVIDIA/CUDA packages or alter SSH/firewall/router settings.
5. Do not expose the inference port beyond Debian loopback.
6. Keep changes minimal and preserve the existing benchmark baseline.
7. Never claim benchmark results that were not measured on this laptop.
8. After fan cleaning, repeat the existing suite with the same settings first;
   only then compare alternative layer counts or contexts.

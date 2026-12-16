# Qwen3.8 27B llama.cpp CUDA report

Date: 2026-09-14

This report records the September Qwen3.8-27B deployment and its benchmarks.
For the active Qwen3.6-35B-A3B deployment and commands, see [README.md](README.md).

## Final configuration

1. SSH target: `user@LAPTOP_LAN_IP` (no SSH alias existed yet).
2. llama.cpp: `0.4.0-dev`, build 10950, commit `ad6c66839af3c5646fba8c6c2e2087a1e4e38948`.
3. CUDA: working; the build targets compute capability 8.6.
4. NVIDIA driver: `535.309.01`; no driver update was needed.
5. CUDA toolkit: 11.8.89. `nvidia-smi` reports driver API compatibility up to CUDA 12.2.
6. Model: `~/Downloads/Qwen3.8-27B-OBLITERATED-IQ4_XS.gguf`.
7. File size: 15,420,450,080 bytes (14.36 GiB / 15.42 GB).
8. Recommended context: 4096. Context 8192 is usable as an optional profile.
9. Recommended GPU offload: 20/66 layers. 21 is aggressive; 22 leaves too little desktop headroom.
10. 4K peak VRAM: approximately 5,238 MiB total, leaving 697 MiB in the near-limit prompt test.
11. 8K peak VRAM: approximately 5,354 MiB total, leaving 581 MiB.
12. Inference process RSS: approximately 10.0-10.4 GiB at 4K; 10.32 GiB in the 8K test.

## Coding benchmarks at 4K

Configuration: 20 GPU layers, 6 CPU threads, batch 512, ubatch 256, Flash Attention enabled.
These figures record the thermal-throttled state before cleaning the laptop fans.

| Test | Prompt tokens | Output tokens | Prompt tok/s | Generation tok/s | Wall time | Peak RSS | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 85 | 478 | 23.64 | 2.56 | 190.1 s | 10,225 MiB | 5,188 MiB |
| Debugging | 112 | 416 | 29.19 | 2.54 | 166.4 s | 10,633 MiB | 5,173 MiB |
| FastAPI/SQLite | 84 | 1,273 | 23.73 | 2.20 | 582.4 s | 10,176 MiB | 5,144 MiB |

Arithmetic mean: 25.52 prompt tok/s and 2.43 generation tok/s.

The FastAPI test used a per-request reasoning budget of 256 tokens and stopped naturally. The generated answer was complete, but it was not genuinely production quality: transaction handling, payload typing, HTTP error handling, and the global SQLite connection need correction. The debugging answer identified `list.sort()` returning `None`, but one proposed fix failed to sort and the `set` alternative only supports hashable values.

## Near-limit context comparison

| Context | Actual prompt | Prompt tok/s | Generation tok/s | Peak RSS | Peak VRAM | Free VRAM | Peak GPU/CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 3,571 tokens | 141.81 | 2.43 | 10,332 MiB | 5,238 MiB | 697 MiB | 73/89 C |
| 8192 | 7,071 tokens | 131.95 | 2.02 | 10,568 MiB | 5,354 MiB | 581 MiB | 82/99 C |

The f16 KV cache is 256 MiB at 4K and 512 MiB at 8K. Both cases completed without OOM.

## Service

The deployed unit is a systemd user service because SSH did not have non-interactive sudo. The account has `Linger=yes`, so the service starts at boot without requiring login and always runs as the regular user.

Unit path:

```text
%h/.config/systemd/user/llama-qwen.service
```

Management:

```sh
systemctl --user status llama-qwen
journalctl --user -u llama-qwen --no-pager -n 100
systemctl --user restart llama-qwen
```

Server command:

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

## Mac tunnel and API

```sh
ssh -fNT \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -L 127.0.0.1:11435:127.0.0.1:11434 \
  user@LAPTOP_LAN_IP
```

OpenAI-compatible client settings:

```text
Base URL: http://127.0.0.1:11435/v1
Model: qwen3.8-27b-iq4-xs
API key: empty; if a client requires a value, use any dummy value such as local
```

Final test:

```sh
curl -sS http://127.0.0.1:11435/v1/models

curl -sS http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b-iq4-xs",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 256
  }'
```

## Thermal baseline

During sustained coding workloads, the CPU reached 100 C and the GPU reached 94 C. NVIDIA reported software thermal slowdown and GPU clocks fell as low as 210 MHz. These benchmark results should be repeated after cleaning the internal cooling system. Frozen gel packs can cause condensation and should not contact the chassis or intake vents directly.

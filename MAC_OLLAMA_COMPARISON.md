# Mac Ollama 9B vs Debian llama.cpp 27B

Date: 2026-09-14

## What was compared

The Mac benchmark used the main abliterated model from the previous local Ollama
setup:

```text
Model: qwen3.8-9b-mega:latest
Architecture: qwen35
Parameters: 9.0B
Quantization: Q4_K_M
Model size reported by Ollama: 5.3-5.8 GB depending on context allocation
Backend: Metal, 100% GPU
Machine: Apple M3 MacBook Air, 16 GiB unified memory
Ollama: 0.32.14
```

Ollama ran on `127.0.0.1:11434` with Flash Attention enabled and Q8 KV cache.
Requests explicitly selected context 4096 or 8192.

The Debian baseline used:

```text
Model: Qwen3.8-27B-OBLITERATED-IQ4_XS.gguf
Parameters: 27.32B
Quantization: IQ4_XS
File size: 15.42 GB
Backend: hybrid CUDA + CPU/RAM, 20/66 layers on GPU
Machine: i7-10750H + RTX 3060 Laptop 6 GB + approximately 15 GiB RAM
```

This is a practical comparison of the two installations, not a hardware-only
comparison: the models have different weights, parameter counts, and
quantizations. The Mac model is approximately one third the parameter count and
its complete weight set fits in unified memory for Metal.

## Coding speed

Both installations received the same three user prompts. Mac output limits were
768, 768, and 2048 tokens. The Debian runs stopped naturally at 478, 416, and
1273 tokens respectively.

| Test | Mac prompt/output | Mac prompt tok/s | Mac generation tok/s | Mac wall | Debian generation tok/s | Debian wall | Mac generation advantage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python + pytest | 43 / 768 | 77.30 | 13.65 | 57.1 s | 2.56 | 190.1 s | 5.33x |
| Debugging | 70 / 768 | 350.79 | 9.12 | 84.6 s | 2.54 | 166.4 s | 3.60x |
| FastAPI/SQLite | 42 / 2,048 | 34.11 | 11.29 | 182.8 s | 2.20 | 582.4 s | 5.14x |

Mac arithmetic mean: 11.35 generation tok/s. Debian arithmetic mean: 2.43
generation tok/s. The Mac was 4.67x faster on average by generation throughput.

The short-prompt rates are not directly comparable. The two installations used
different tokenizers/templates, the prompts were only 42-112 tokens, and fixed
overhead or prefix reuse dominates such short measurements.

Peak combined Ollama process RSS on the Mac was approximately 5.8-6.0 GiB.
`ollama ps` reported the model as `100% GPU` for every run.

## Near-limit context speed

The context tests are a better prompt-processing comparison because both sides
processed nearly identical long marker sequences.

| Context | Mac actual prompt | Mac prompt tok/s | Mac generation tok/s | Mac wall | Debian actual prompt | Debian prompt tok/s | Debian generation tok/s | Debian wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 3,529 | 101.27 | 8.64 | 38.76 s | 3,571 | 141.81 | 2.43 | 37.98 s |
| 8192 | 7,029 | 88.59 | 8.11 | 87.19 s | 7,071 | 131.95 | 2.02 | 69.02 s |

The Debian RTX was 1.40-1.49x faster at ingesting long prompts. The Mac was
3.55-4.02x faster at autoregressive generation. Because these context tests
generated only 32 tokens, prompt ingestion dominated total wall time.

## Why Debian generation is slower

1. The Debian model has 27.32B parameters versus 9.0B on the Mac. Its GGUF is
   15.42 GB versus roughly 5.6 GB, so each generated token requires moving and
   applying far more weights.
2. The Mac runs the whole 9B model through Metal in unified memory. Debian can
   offload only 20 of 66 layers to its 6 GB RTX; most layers still run from
   system RAM through the CPU, with synchronization between CPU and GPU.
3. Token generation is largely constrained by memory movement. Prompt ingestion
   can batch many tokens and use the RTX efficiently, which explains why Debian
   wins the long-prompt benchmark despite losing generation speed.
4. The Debian measurements were taken with severe thermal throttling: CPU up to
   100 C, GPU up to 94 C, and GPU clocks observed as low as 210 MHz.
5. The fanless MacBook Air also showed lower sustained rates after the first
   test—13.65 tok/s initially and approximately 8-11 tok/s later—consistent with
   sustained-load throttling, although macOS temperatures were not measured.

## Response quality

### Test 1: Python function and pytest

- Debian: concise, correct implementation for `(amount, currency)` tuples and a
  complete set of pytest examples. It stopped naturally.
- Mac: the function itself was correct and included more edge cases, but the
  answer reached 768 tokens and was cut off in the middle of a floating-point
  test, leaving the response/code block incomplete.
- Verdict: Debian was more usable as delivered.

### Test 2: debugging

- Debian: correctly identified that `list.sort()` returns `None`, but its first
  proposed correction failed to sort. Its `sorted(set(values))` alternative was
  correct for hashable values.
- Mac: correctly returned `sorted(result)` and improved membership checks with a
  set. It inaccurately claimed the original performed no sorting—the sort occurs,
  but its `None` return is the problem—and it also assumed hashable values. Its
  pytest block was truncated.
- Verdict: the Mac had the better central implementation, but neither response
  was fully robust; the Debian response was complete.

### Test 3: FastAPI and SQLite

- Debian: returned a complete answer, but it was not production quality. It used
  a global SQLite connection, had weak payload/error handling, and did not commit
  writes correctly.
- Mac with thinking enabled: consumed all 2,048 tokens in repetitive reasoning
  and returned zero visible answer.
- Mac supplemental run with thinking disabled: generated 2,048 visible tokens at
  9.84 tok/s, but was cut off at the `process_event` function signature before
  providing an endpoint. It also proposed invalid/inappropriate SQLite details,
  including `SELECT ... FOR UPDATE` semantics and incompatible `StaticPool`
  arguments.
- Verdict: Debian clearly won this test, although its answer still requires
  engineering corrections before production use.

## Overall conclusion

The Mac installation is genuinely faster, but primarily because it is running a
much smaller 9B model entirely through Metal. It does not demonstrate that the
M3 is faster than the RTX laptop for the same model. In fact, Debian processed
the long prompts faster.

For quick local chat and simple coding, the Mac 9B offers a much better latency
experience. For harder design/reasoning tasks, the Debian 27B produced more
complete and controlled responses in this suite, despite generating at only
about 2.4 tok/s. The 9B needs stronger concision instructions, thinking disabled
for some prompts, or a larger output budget; increasing the budget also increases
latency and does not guarantee correctness.

A hardware-focused comparison would require running the same GGUF on both
machines. The 27B is not a practical full-GPU model for the 16 GiB Mac, so a
common 7B/9B model would be the safer comparison target.

## Reproduction and raw data

The Mac side ran from a separate local Ollama harness that is not part of this repo.

Benchmark implementation:

```text
mac_ollama_benchmark.py
```

Final raw results:

```text
results/mac-ollama-qwen3.8-9b-mega-final/
```

The similarly named directory without `-final` is an intentionally preserved
partial run whose RSS sampler omitted Ollama's internal `llama-server`; do not
use its memory metric.


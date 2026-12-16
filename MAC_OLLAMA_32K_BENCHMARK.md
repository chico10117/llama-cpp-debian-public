# Mac Ollama 32K coding benchmark

Date: 2026-09-14

This follow-up reruns only the Mac coding cases with
`qwen3.8-9b-mega:latest` and explicitly sends `num_ctx=32768` in every Ollama
request. No Debian benchmark was rerun. Debian figures below are the previously
recorded baseline.

## Configuration

- Model: `qwen3.8-9b-mega:latest`
- Architecture/size: Qwen 3.5 family, 9.0B, Q4_K_M
- Runtime: Ollama 0.32.14, 100% Apple Metal GPU
- Context: 32,768 tokens
- Temperature: 0
- Seed: 42
- Thinking: enabled, except the explicitly labelled FastAPI retry
- System prompt: none

The original output limits (768, 768, and 2048) were first preserved to isolate
the effect of changing context. A second pass used the model's native 4096-token
output limit because every original case was truncated.

## Controlled 4K versus 32K pass

| Test | 4K output/reason | 32K output/reason | 4K gen tok/s | 32K gen tok/s | 4K peak RSS | 32K peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Python + pytest | 768 / length | 768 / length | 13.65 | 13.22 | 6,017 MiB | 6,487 MiB |
| Debugging | 768 / length | 768 / length | 9.12 | 13.37 | 5,960 MiB | 6,586 MiB |
| FastAPI/SQLite | 2,048 / length | 2,048 / length | 11.29 | 12.76 | 5,920 MiB | 6,628 MiB |

The complete thinking-plus-content payloads were byte-identical between 4K and
32K for all three cases. Therefore 32K itself did not improve these short
answers. It primarily increased the reserved KV-cache memory. The speed
differences are run-to-run/sustained-load variation and do not establish that a
larger context is faster.

## 32K pass with 4096 output tokens

| Test | Prompt | Output | Stop reason | Gen tok/s | Wall time | Peak RSS | Visible chars |
|---|---:|---:|---|---:|---:|---:|---:|
| Python + pytest | 43 | 1,295 | stop | 11.67 | 111.7 s | 6,810 MiB | 4,176 |
| Debugging | 70 | 1,164 | stop | 10.85 | 108.7 s | 6,734 MiB | 3,311 |
| FastAPI, thinking | 42 | 4,096 | length | 10.31 | 398.2 s | 6,187 MiB | 0 |
| FastAPI, no thinking | 44 | 4,096 | length | 9.25 | 443.5 s | 6,306 MiB | 14,244 |

The mean generation rate of the three thinking-enabled cases was 10.94 tok/s.
Prompt rates for 42-70-token inputs are dominated by fixed overhead and are not
useful for hardware comparison.

## Quality review

### Python + pytest

The 4096-token pass stopped naturally and produced a complete, correct grouping
function plus extensive tests. It is more expansive than necessary and uses
binary floating-point for monetary examples, but it is usable. The earlier
768-token response had been cut off solely by the output limit.

Verdict versus Debian: the Mac answer is now at least as usable and has broader
test coverage; Debian remains more concise.

### Debugging

The main Mac correction is sound for hashable, mutually comparable values: use
a set for duplicate detection and return `sorted(result)`. However, the answer
incorrectly says the original function performs no sorting; it does sort in
place and then returns `None`. Two generated tests also fail on Python 3:
mixing `int` with `str`, and mixing `None` with integers, both raise
`TypeError` during sorting.

Verdict versus Debian: the Mac has the better central implementation, but its
claimed test suite is not all passing. Debian's first proposed correction was
wrong because it did not sort, although its `sorted(set(values))` alternative
was correct for hashable values.

### FastAPI + SQLite

With thinking enabled, the model used all 4096 tokens for repetitive reasoning
and returned no visible answer. With thinking disabled, it generated visible
text but degenerated into repeated `Enum` members: the four repeated member
patterns occurred 225 times. Repeated enum names make the class invalid, and
the response was truncated before completing an endpoint. It also contained
duplicate/inconsistent imports and inappropriate complexity.

Verdict versus Debian: Debian clearly wins this case. Its endpoint still had
transaction, connection, payload, and error-handling defects, but it was a
complete and inspectable answer rather than repetitive invalid output.

### FastAPI retry at temperature 0.6

The no-thinking FastAPI case was repeated with only the temperature changed
from 0 to 0.6. It stopped naturally after 2,779 output tokens instead of
reaching the 4,096-token cap. It generated 11,772 visible characters at 12.13
tok/s in 230.0 seconds, with approximately 6,091 MiB peak Ollama RSS. The
repetitive enum loop disappeared completely.

The response was coherent and complete, but still not production-ready or
directly executable. Important defects included calling the nonexistent
`sqlite.create_engine`, using `Base = DeclarativeBase` instead of defining a
declarative base subclass, never creating the tables, querying a failed
SQLAlchemy session before rollback, committing the idempotency marker before
business processing, incorrectly claiming SQLite row-level locks, and claiming
retry/signature behavior that was not implemented.

Temperature 0.6 therefore fixed the generation pathology but not the model's
technical reliability. Debian still wins the FastAPI case because its simpler
answer is closer to executable, although the Debian version also omitted
`commit`, used a process-global connection, and had weak validation and HTTP
error handling.

## Conclusion

Enabling 32K does not improve quality for prompts that only contain tens of
tokens. Raising `num_predict` from 768 to 4096 fixed the Mac's truncation on the
two simple coding cases. It did not fix the harder FastAPI case, where this 9B
model entered repetitive generation with and without thinking.

With equal weighting, the revised Mac run wins or ties the two simple cases and
Debian wins the difficult architecture case. For fast everyday code snippets,
the Mac 9B remains the better latency choice. For the harder design task in this
suite, Debian's 27B response was materially more useful despite its roughly
2.4 tok/s generation speed and its own engineering defects.

## Full temperature 0.6, no-thinking pass

For a controlled comparison with Ornith 1.5 9B MLX, all three Qwen cases were
repeated with context 32K, a 4,096-token output ceiling, temperature 0.6, seed
42, and thinking disabled. Every case stopped naturally.

| Test | Prompt | Output | Gen tok/s | Wall time | Peak Ollama RSS |
|---|---:|---:|---:|---:|---:|
| Python + pytest | 45 | 1,008 | 14.17 | 71.9 s | 6,513 MiB |
| Debugging | 72 | 944 | 14.21 | 67.4 s | 6,593 MiB |
| FastAPI + SQLite | 44 | 2,779 | 12.21 | 228.4 s | 6,713 MiB |

Mean generation speed was 13.53 tok/s. The FastAPI response was byte-identical
to the earlier temperature-0.6 retry because both used seed 42 and the same
effective request parameters.

Quality remained mixed. The transaction implementation and tests were sound.
The debugging explanation correctly identified `list.sort()` returning `None`,
but one generated test attempted to sort integers and strings together and
therefore raises `TypeError`. The FastAPI response remained non-executable: it
called nonexistent `sqlite.create_engine`, used `DeclarativeBase` incorrectly,
never created tables, queried a failed session before rollback, and described
row locks and retry behavior it did not implement.

Against Ornith under matched settings, Qwen was slower (13.53 versus 15.59
tok/s) but generated the stronger short solution. Debugging was a draw with
different defects, while both failed the production FastAPI requirement. The
evidence supports Ornith as the speed/memory choice and Qwen as the slight
quality choice; it does not support claiming that either is categorically the
smarter 9B model.

## Reproduce

Controlled 32K pass:

```sh
python3 mac_ollama_benchmark.py \
  --coding-context 32768 \
  --coding-only \
  --results results/mac-ollama-qwen3.8-9b-mega-coding-ctx32768
```

4096-output pass:

```sh
python3 mac_ollama_benchmark.py \
  --coding-context 32768 \
  --coding-max-output 4096 \
  --coding-only \
  --results results/mac-ollama-qwen3.8-9b-mega-coding-ctx32768-max4096
```

The raw responses and machine-readable summaries are in those two result
directories.

Temperature 0.6 FastAPI-only retry:

```sh
python3 mac_ollama_benchmark.py \
  --fastapi-no-think-only \
  --coding-context 32768 \
  --coding-max-output 4096 \
  --temperature 0.6 \
  --results results/mac-ollama-qwen3.8-9b-mega-fastapi-ctx32768-temp06
```

Full temperature 0.6, no-thinking pass:

```sh
python3 mac_ollama_benchmark.py \
  --coding-context 32768 \
  --coding-max-output 4096 \
  --temperature 0.6 \
  --no-thinking \
  --coding-only \
  --results results/mac-ollama-qwen3.8-9b-mega-coding-ctx32768-temp06-no-thinking
```

#!/usr/bin/env python3
"""Cliente de chat de terminal para el llama-server de la laptop Debian.

Interfaz estilo Claude Code cuando prompt_toolkit está disponible (el script
`qwen-chat.sh` usa el .venv del repo); si no, cae a input() simple.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.styles import Style

    HAVE_PT = True
except ImportError:  # dependency-free fallback
    HAVE_PT = False


BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11435/v1").rstrip("/")
SERVER_URL = BASE_URL.removesuffix("/v1")
# Sin LLM_MODEL se usa el modelo que sirve el llama-server (ver run_chat).
MODEL = os.environ.get("LLM_MODEL", "qwen4-35b-a3b")
SSH_HOST = os.environ.get("QWEN_SSH_HOST", "gpu-box")
MAX_TOKENS_ENV = os.environ.get("LLM_MAX_TOKENS")
TEMPERATURE_ENV = os.environ.get("LLM_TEMPERATURE")
HW_STATS = os.environ.get("LLM_HW_STATS", "1").lower() not in {"0", "false", "no"}
# Drop the oldest turns when the last request used more than this share of context.
TRIM_AT = float(os.environ.get("LLM_TRIM_AT", "0.8"))

# Thinking effort. Qwen4's chat template has native levels (low, high, xhigh),
# sent as chat_template_kwargs {"enable_thinking": true, "reasoning_effort": level};
# "off" sends enable_thinking=false. Both keys must go together: the server starts
# with --reasoning off, and reasoning_effort alone is rejected (HTTP 500).
# The value is a client-side safety cap on reasoning tokens: when it is reached the
# client stops the stream and re-sends the partial reasoning as an assistant prefill
# that closes the thinking block ("budget forcing"). Qwen4 at "high" can spend 10K+
# tokens thinking and never answer (benchmark 2026-12-14), hence the caps.
EFFORTS: dict[str, int | None] = {
    "off": 0,  # thinking disabled in the chat template
    "low": 4096,
    "high": 12288,
    "xhigh": None,  # no cap
}
EFFORT_ALIASES = {"medium": "low", "max": "xhigh"}  # names from the Qwen3.6 client
EFFORT_ORDER = list(EFFORTS)
DEFAULT_EFFORT = os.environ.get("LLM_EFFORT", "off").lower()
DEFAULT_EFFORT = EFFORT_ALIASES.get(DEFAULT_EFFORT, DEFAULT_EFFORT)
if DEFAULT_EFFORT not in EFFORTS:
    DEFAULT_EFFORT = "off"
FORCE_NOTE = "\n\nI have thought enough. Time to write the final answer now.\n"

# Sampling. Without thinking: the usual Qwen non-thinking values (greedy/low
# temperature causes repetition loops). With thinking: nothing is sent, so the
# server uses the model's own defaults from the GGUF (Qwen4: temperature 1.0,
# top_p 0.95, top_k 20, min_p 0.05).
NO_THINK_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
THINK_SAMPLING: dict = {}
ANSWER_TOKENS = 4096

SHOW_REASONING = os.environ.get("LLM_SHOW_REASONING", "1").lower() not in {
    "0",
    "false",
    "no",
}
SYSTEM_PROMPT = os.environ.get(
    "LLM_SYSTEM_PROMPT",
    (
        "You are a careful, evidence-driven assistant. Respond in the user's "
        "language and keep their dialect: for Spanish use neutral/Mexican Spanish "
        "with 'tú' (never voseo) unless the user writes otherwise. Start with a "
        "direct answer, then provide a detailed and nuanced explanation of the "
        "strongest evidence, counterarguments, uncertainties, and important "
        "distinctions. Clearly separate established facts from inference or "
        "speculation. Avoid unsupported claims. Be concise for simple questions and "
        "thorough when the subject warrants it.\n\n"
        "Facts about yourself: you are Qwen3.6-35B-A3B (a mixture-of-experts model, "
        "huihui abliterated build) running locally with llama.cpp on the user's own "
        "Debian laptop (RTX 3060 6 GB, 15 GB RAM), accessed from their Mac over an "
        "SSH tunnel. You are not running in any cloud and have no internet access; "
        "your knowledge has a training cutoff.\n\n"
        "Output is shown in a plain terminal: Markdown bold, lists, headings and code "
        "blocks are fine, but never use LaTeX ($...$, \\boxed, \\times, \\frac); "
        "write math as plain text, e.g. 3 x 12 = 36."
    ),
)

USE_COLOR = (
    sys.stdout.isatty()
    and "NO_COLOR" not in os.environ
    and os.environ.get("LLM_COLOR", "1").lower() not in {"0", "false", "no"}
)
# 256-color codes; override with e.g. LLM_ANSWER_COLOR=213 (pink) or 255 (white).
ANSWER_COLOR = os.environ.get("LLM_ANSWER_COLOR", "117")  # light sky blue
REASONING_COLOR = os.environ.get("LLM_REASONING_COLOR", "244")  # grey
LABEL_COLOR = os.environ.get("LLM_LABEL_COLOR", "75")
USER_COLOR = os.environ.get("LLM_USER_COLOR", "221")  # soft yellow
DIM_COLOR = "242"
MARGIN = max(0, int(os.environ.get("LLM_MARGIN", "4")))
MAX_WIDTH = max(20, int(os.environ.get("LLM_MAX_WIDTH", "100")))


def sgr(code: str) -> str:
    return f"\033[{code}m" if USE_COLOR else ""


def fg(color: str) -> str:
    return sgr(f"38;5;{color}")


RESET = sgr("0")
BOLD_ON = sgr("1")
BOLD_OFF = sgr("22")


class WrappedWriter:
    """Streams text word-wrapped inside left/right margins, rendering **bold**."""

    def __init__(self, color: str) -> None:
        cols = shutil.get_terminal_size((100, 24)).columns
        self.width = max(20, min(MAX_WIDTH, cols - 2 * MARGIN))
        self.indent = " " * MARGIN
        self.color = fg(color)
        self.col = 0  # visible column within the text area
        self.word: list[str] = []  # pieces (text or ANSI codes)
        self.word_len = 0
        self.pending_star = False
        self.bold = False
        self.at_line_start = True
        self.hang = 0  # continuation indent for wrapped list items
        self.words_on_line = 0
        self.bullet_pending = False
        self.in_code = False  # inside ``` fences: no bold, no bullets

    def _emit(self, text: str) -> None:
        sys.stdout.write(text)

    def _start_line(self, continuation: bool = False) -> None:
        pad = " " * self.hang if continuation else ""
        self._emit(self.indent + pad + self.color + (BOLD_ON if self.bold else ""))
        self.col = len(pad)
        self.at_line_start = False

    def _newline(self, hard: bool = True) -> None:
        self._emit(RESET + "\n")
        self.at_line_start = True
        if hard:
            self.hang = 0
            self.words_on_line = 0
            self.bullet_pending = False

    def _flush_word(self) -> None:
        if not self.word:
            return
        if self.at_line_start:
            self._start_line()
        elif not self.in_code and self.col > self.hang and self.col + self.word_len > self.width:
            self._newline(hard=False)
            self._start_line(continuation=True)
        text = "".join(self.word)
        if self.words_on_line == 0 and text.startswith("```"):
            self.in_code = not self.in_code
        elif self.in_code:
            pass
        elif self.words_on_line == 0 and text in {"*", "-", "+"}:
            text = "•"  # markdown bullet
            self.bullet_pending = True
        elif self.words_on_line == 0 and text[:-1].isdigit() and text.endswith((".", ")")):
            self.bullet_pending = True
        elif self.bullet_pending:
            self.hang = self.col  # wrapped lines align with the item text
            self.bullet_pending = False
        self._emit(text)
        self.col += self.word_len
        self.words_on_line += 1
        self.word, self.word_len = [], 0

    def _flush_star(self) -> None:
        if self.pending_star:
            self.word.append("*")
            self.word_len += 1
            self.pending_star = False

    def write(self, text: str) -> None:
        for ch in text:
            if ch == "*" and not self.in_code:
                if self.pending_star:
                    self.pending_star = False
                    self.bold = not self.bold
                    self.word.append(BOLD_ON if self.bold else BOLD_OFF)
                else:
                    self.pending_star = True
                continue
            self._flush_star()
            if ch == "\n":
                self._flush_word()
                if self.at_line_start:
                    self._emit("\n")
                else:
                    self._newline()
            elif ch == " ":
                self._flush_word()
                if self.at_line_start:
                    self._start_line()  # keep leading indentation (lists, code)
                if self.in_code or self.col < self.width:
                    self._emit(" ")
                    self.col += 1
            else:
                self.word.append(ch)
                self.word_len += 1
        sys.stdout.flush()

    def finish(self) -> None:
        self._flush_star()
        self._flush_word()
        if not self.at_line_start:
            self._newline()
        self._emit(RESET)
        sys.stdout.flush()


def request_json(url: str, *, timeout: int = 10) -> dict:
    request = urllib.request.Request(url, headers={"Authorization": "Bearer local"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def available_models(timeout: int = 10) -> list[str]:
    payload = request_json(f"{BASE_URL}/models", timeout=timeout)
    return [item.get("id", "") for item in payload.get("data", []) if item.get("id")]


# On Debian, llama-server starts on demand: a systemd socket on 11434 launches it
# and it stops after 4 h without connections. A cold call waits for the model load.
WAKE_TIMEOUT = 300


def wait_for_models() -> list[str]:
    try:
        return available_models(timeout=5)
    except TimeoutError:
        pass
    except urllib.error.URLError as error:
        if not isinstance(error.reason, TimeoutError):
            raise
    print("Despertando Qwen en la Debian (tarda ~15–60 s)...", file=sys.stderr, flush=True)
    return available_models(timeout=WAKE_TIMEOUT)


def print_connection_error(error: Exception) -> None:
    print(f"No se pudo conectar con {BASE_URL}: {error}", file=sys.stderr)
    print("Comprueba el túnel con: lsof -nP -iTCP:11435 -sTCP:LISTEN", file=sys.stderr)
    print("Consulta INSTRUCCIONES.md para iniciar el túnel.", file=sys.stderr)


def human(n: int) -> str:
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return f"{n / 1000:.1f}K" if n >= 1000 else str(n)


class State:
    def __init__(self) -> None:
        self.effort = DEFAULT_EFFORT
        self.n_ctx = 32768
        self.ctx_used = 0
        self.last_tps: float | None = None
        self.last_finish: str | None = None
        self.last_repairs = 0
        self.server_props: dict = {}
        self.gpu_temp: str | None = None
        self.gpu_mem: str | None = None
        self.cpu_temp: str | None = None
        self.hw_ok = False


# --------------------------------------------------------------------------
# Debian hardware monitor (one persistent SSH session, a line every 5 s)
# --------------------------------------------------------------------------

HW_SCRIPT = r"""
c=""; for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = coretemp ] && c=$h/temp1_input; done
while :; do
  g=$(nvidia-smi --query-gpu=temperature.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)
  t=$( [ -n "$c" ] && echo $(( $(cat $c) / 1000 )) )
  echo "HW $t, $g"
  sleep 5
done
"""


def hw_monitor(state: State) -> None:
    while True:
        try:
            proc = subprocess.Popen(
                ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30",
                 SSH_HOST, HW_SCRIPT],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True,
            )
            for line in proc.stdout:  # type: ignore[union-attr]
                if not line.startswith("HW "):
                    continue
                parts = [p.strip() for p in line[3:].split(",")]
                if len(parts) >= 4:
                    state.cpu_temp, state.gpu_temp = parts[0] or None, parts[1]
                    state.gpu_mem = f"{int(parts[2]) / 1024:.1f}/{int(parts[3]) / 1024:.0f}G"
                    state.hw_ok = True
            proc.wait()
        except (OSError, ValueError):
            pass
        state.hw_ok = False
        time.sleep(20)


# --------------------------------------------------------------------------
# Streaming with client-side thinking budget
# --------------------------------------------------------------------------

def open_stream(messages: list[dict], effort: str, max_tokens: int,
                logit_bias: dict | None = None):
    thinking = effort != "off"
    sampling = dict(THINK_SAMPLING if thinking else NO_THINK_SAMPLING)
    if TEMPERATURE_ENV:
        sampling["temperature"] = float(TEMPERATURE_ENV)
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": int(MAX_TOKENS_ENV) if MAX_TOKENS_ENV else max_tokens,
        **sampling,
        "presence_penalty": 0.5,
        "chat_template_kwargs": ({"enable_thinking": True, "reasoning_effort": effort}
                                 if thinking else {"enable_thinking": False}),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if logit_bias:
        payload["logit_bias"] = logit_bias
    request = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer local", "Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(request, timeout=1800)


def iter_deltas(response):
    """Yields (reasoning, content, timings, finish_reason) per SSE chunk."""
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        timings = chunk.get("timings")
        choices = chunk.get("choices") or []
        delta = (choices[0].get("delta") or {}) if choices else {}
        finish = choices[0].get("finish_reason") if choices else None
        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
        yield reasoning, delta.get("content") or "", timings, finish


class Renderer:
    def __init__(self) -> None:
        self.reasoning_writer: WrappedWriter | None = None
        self.answer_writer: WrappedWriter | None = None
        self.notice = False
        self.label = " " * MARGIN

    def reasoning(self, text: str) -> None:
        if SHOW_REASONING:
            if self.reasoning_writer is None:
                print(f"\n{self.label}{fg(REASONING_COLOR)}{BOLD_ON}✻ Razonamiento{RESET}")
                self.reasoning_writer = WrappedWriter(REASONING_COLOR)
            self.reasoning_writer.write(text)
        elif not self.notice:
            print(f"\n{self.label}{fg(REASONING_COLOR)}✻ Pensando…{RESET}", flush=True)
            self.notice = True

    def note(self, text: str) -> None:
        if self.reasoning_writer is not None:
            self.reasoning_writer.finish()
            self.reasoning_writer = None
        print(f"{self.label}{fg(DIM_COLOR)}{text}{RESET}", flush=True)

    def content(self, text: str, first: bool) -> None:
        if self.answer_writer is None:
            if self.reasoning_writer is not None:
                self.reasoning_writer.finish()
                self.reasoning_writer = None
            print(f"\n{self.label}{fg(LABEL_COLOR)}{BOLD_ON}⏺ Asistente{RESET}")
            self.answer_writer = WrappedWriter(ANSWER_COLOR)
        self.answer_writer.write(text.lstrip("\n") if first else text)

    def finish(self) -> None:
        for writer in (self.reasoning_writer, self.answer_writer):
            if writer is not None:
                writer.finish()
        sys.stdout.write(RESET)
        sys.stdout.flush()


EOS_TOKEN_IDS = ("248046", "248069")  # <|im_end|>, </think> in the Qwen3.6 vocab
BAN_END = {tid: -100 for tid in EOS_TOKEN_IDS}
MAX_REPAIRS = 2


def looks_cut(text: str) -> bool:
    """Heuristic: does the answer end mid-sentence / mid-markup?"""
    t = text.rstrip()
    if len(t) < 40 or t.endswith("```"):
        return False
    if t.count("```") % 2 or t.count("**") % 2:
        return True  # unclosed code block or bold
    last = t[-1]
    if last in ".!?…)]}»\"'`;" or last.isdigit() or ord(last) > 0x2000:
        return False
    return last.isalpha() or last in ",:-(*#|/"


def stream_chat(messages: list[dict], state: State) -> str:
    cap = EFFORTS[state.effort]
    render = Renderer()
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    reasoning_tokens = 0
    timings: dict | None = None
    speed_timings: dict | None = None  # longest generation, for tok/s
    finish: str | None = None
    forced = False
    repairs = 0
    started = time.monotonic()

    def consume(response, *, show_reasoning: bool, reasoning_limit: int | None,
                strip_prefix: str = "") -> bool:
        """Returns True if it stopped because the reasoning limit was hit.

        strip_prefix: on assistant-prefill continuations llama-server echoes the
        prefill at the start of the stream; it is removed before display.
        """
        nonlocal reasoning_tokens, timings, finish, speed_timings
        local_reasoning = 0
        pending = ""
        for reasoning, content, t, f in iter_deltas(response):
            if strip_prefix and content:
                pending += content
                if len(pending) < len(strip_prefix) and strip_prefix.startswith(pending):
                    continue
                content = pending[len(strip_prefix):] if pending.startswith(strip_prefix) else pending
                strip_prefix = ""
            if t:
                timings = t
                if t.get("predicted_n", 0) >= (speed_timings or {}).get("predicted_n", 0):
                    speed_timings = t
            if f:
                finish = f
            if reasoning and not content_parts:
                local_reasoning += 1
                if show_reasoning:
                    reasoning_tokens += 1
                    reasoning_parts.append(reasoning)
                    render.reasoning(reasoning)
                if reasoning_limit is not None and local_reasoning >= reasoning_limit:
                    return True
            if content:
                render.content(content, first=not content_parts)
                content_parts.append(content)
        return False

    try:
        max_tokens = ANSWER_TOKENS + (cap if cap else 0) if cap is not None else 16384
        with open_stream(messages, state.effort, max_tokens) as response:
            hit = consume(response, show_reasoning=True, reasoning_limit=cap or None)
        if hit:
            forced = True
            render.note(f"⏹ presupuesto de razonamiento ({human(cap)} tokens) agotado; respondiendo…")
            prefill = messages + [{
                "role": "assistant",
                "reasoning_content": "".join(reasoning_parts) + FORCE_NOTE,
                "content": "",
            }]
            with open_stream(prefill, state.effort, ANSWER_TOKENS) as response:
                still = consume(response, show_reasoning=False, reasoning_limit=400)
            if still:  # the model refused to close its thinking: answer without it
                with open_stream(messages, "off", ANSWER_TOKENS) as response:
                    consume(response, show_reasoning=False, reasoning_limit=None)
        # Repair premature end-of-turn (this model sometimes emits EOS mid-sentence
        # in long chats after sampling an unlikely token): continue from the exact
        # point, first a few tokens with EOS banned, then normally.
        while finish == "stop" and repairs < MAX_REPAIRS and looks_cut("".join(content_parts)):
            repairs += 1
            for max_tok, bias in ((24, BAN_END), (ANSWER_TOKENS, None)):
                prefix = "".join(content_parts).rstrip()
                content_parts[:] = [prefix]
                cont = messages + [{"role": "assistant", "content": prefix}]
                with open_stream(cont, "off", max_tok, logit_bias=bias) as response:
                    consume(response, show_reasoning=False, reasoning_limit=50,
                            strip_prefix=prefix)
                if finish == "stop" and bias is None:
                    break
    except KeyboardInterrupt:
        render.finish()
        print(f"\n{render.label}{fg(DIM_COLOR)}⏹ interrumpido{RESET}")
        return "".join(content_parts)
    finally:
        render.finish()

    elapsed = time.monotonic() - started
    if timings:
        state.ctx_used = (timings.get("cache_n", 0) + timings.get("prompt_n", 0)
                          + timings.get("predicted_n", 0))
        state.last_tps = (speed_timings or timings).get("predicted_per_second")
    state.last_finish = finish
    state.last_repairs = repairs
    if finish == "length":
        print(f"\n{render.label}{fg('214')}⚠ respuesta cortada por el límite de tokens{RESET}")
    if not content_parts:
        print("El modelo no devolvió contenido visible. Prueba con más effort o "
              "LLM_MAX_TOKENS más alto.", file=sys.stderr)
    answer_tokens = len(content_parts)  # one SSE delta per token (approx. after repairs)
    bits = []
    if reasoning_tokens:
        bits.append(f"pensó {human(reasoning_tokens)} tok" + (" (forzado)" if forced else ""))
    if answer_tokens:
        bits.append(f"respondió {human(answer_tokens)} tok")
    if state.last_tps:
        bits.append(f"{state.last_tps:.1f} tok/s")
    if repairs:
        bits.append(f"reparó {repairs} corte" + ("s" if repairs > 1 else ""))
    bits.append(f"{elapsed:.1f}s")
    print(f"\n{render.label}{fg(DIM_COLOR)}✻ " + " · ".join(bits) + RESET)
    return "".join(content_parts)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

COMMANDS = {
    "/effort": "razonamiento nativo de Qwen4: off, low (tope 4K), high (tope 12K), xhigh (sin tope); sin argumento rota",
    "/config": "muestra la configuración del servidor y del cliente",
    "/clear": "borra el historial (alias /limpiar)",
    "/help": "muestra esta ayuda",
    "/exit": "termina (alias /salir)",
}


def toolbar(state: State):
    cols = shutil.get_terminal_size((100, 24)).columns
    pct = 100 * state.ctx_used / state.n_ctx if state.n_ctx else 0
    ctx_style = "#87d787" if pct < 60 else "#ffd75f" if pct < TRIM_AT * 100 else "#ff5f5f"
    sep = ("#585858", " │ ")
    effort_cap = EFFORTS[state.effort]
    effort_txt = state.effort + ("" if effort_cap in (0, None) else f" ({human(effort_cap)})")
    parts = [
        ("#444444", "─" * cols + "\n"),
        ("", "  "),
        ("#d787ff", MODEL), sep,
        ("#87afff", f"effort: {effort_txt}"), sep,
        (ctx_style, f"context: {pct:.0f}% ({human(state.ctx_used)}/{human(state.n_ctx)})"),
    ]
    if state.last_tps:
        parts += [sep, ("#87d7d7", f"{state.last_tps:.1f} tok/s")]
    if state.hw_ok:
        gpu = f"GPU {state.gpu_temp}°C {state.gpu_mem}"
        cpu = f"CPU {state.cpu_temp}°C" if state.cpu_temp else ""
        hot = any(t and t.isdigit() and int(t) >= 95 for t in (state.gpu_temp, state.cpu_temp))
        parts += [sep, ("#ff8700" if hot else "#afafaf", f"{gpu} · {cpu}")]
    parts += [
        ("", "\n  "),
        ("#5f87af", f"⏵⏵ {SSH_HOST} → 127.0.0.1:11434"),
        ("#585858", "  ·  /effort  /config  /clear  /help  /exit  ·  Esc+Enter = nueva línea"),
    ]
    return FormattedText(parts)


def show_config(state: State) -> None:
    lbl = " " * MARGIN
    try:
        props = request_json(f"{SERVER_URL}/props")
        slots = request_json(f"{SERVER_URL}/slots")
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
        print_connection_error(error)
        return
    gen = props.get("default_generation_settings", {})
    slot = slots[0] if isinstance(slots, list) and slots else {}
    rows = [
        ("Servidor", ""),
        ("modelo", os.path.basename(props.get("model_path", "?"))),
        ("cuantización", props.get("model_ftype", "?")),
        ("alias", props.get("model_alias", "?")),
        ("contexto (n_ctx)", gen.get("n_ctx", slot.get("n_ctx", "?"))),
        ("slots", props.get("total_slots", "?")),
        ("build llama.cpp", props.get("build_info", "?")),
        ("Cliente", ""),
        ("effort", f"{state.effort} (tope de razonamiento: "
                   f"{'sin pensar' if EFFORTS[state.effort] == 0 else EFFORTS[state.effort] or 'sin tope'})"),
        ("muestreo sin pensar", NO_THINK_SAMPLING),
        ("muestreo pensando", THINK_SAMPLING or "el del modelo (servidor)"),
        ("presence_penalty", 0.5),
        ("max_tokens respuesta", MAX_TOKENS_ENV or ANSWER_TOKENS),
        ("recorte de historial", f"al superar {TRIM_AT:.0%} del contexto"),
        ("URL", BASE_URL),
    ]
    print()
    for key, value in rows:
        if value == "":
            print(f"{lbl}{fg(LABEL_COLOR)}{BOLD_ON}{key}{RESET}")
        else:
            print(f"{lbl}  {fg(DIM_COLOR)}{key:<22}{RESET}{value}")


def trim_history(messages: list[dict], state: State) -> list[dict]:
    if state.ctx_used <= TRIM_AT * state.n_ctx:
        return messages
    system = [m for m in messages if m["role"] == "system"][:1]
    convo = [m for m in messages if m["role"] != "system"]
    drop = max(2, len(convo) // 3)  # oldest third, in user/assistant pairs
    drop += drop % 2
    print(f"{' ' * MARGIN}{fg(DIM_COLOR)}✂ contexto al {100 * state.ctx_used / state.n_ctx:.0f}%: "
          f"se quitaron los {drop // 2} turnos más antiguos{RESET}")
    state.ctx_used = int(state.ctx_used * (1 - drop / max(1, len(convo))))
    return system + convo[drop:]


def make_reader(state: State):
    if not (HAVE_PT and sys.stdin.isatty() and sys.stdout.isatty()):
        def plain() -> str:
            return input(f"\n{fg(USER_COLOR)}{BOLD_ON}❯{RESET} ")
        return plain

    bindings = KeyBindings()

    @bindings.add("escape", "enter")
    def _(event):
        event.current_buffer.insert_text("\n")

    words = list(COMMANDS) + ["/limpiar", "/salir"] + [f"/effort {e}" for e in EFFORT_ORDER]
    session = PromptSession(
        history=InMemoryHistory(),
        completer=WordCompleter(words, sentence=True),
        complete_while_typing=True,
        key_bindings=bindings,
        bottom_toolbar=lambda: toolbar(state),
        refresh_interval=2,
        style=Style.from_dict({
            "bottom-toolbar": "noreverse bg:default",
            "prompt": "#ffd75f bold",
        }),
        prompt_continuation=lambda width, line, wrap: " " * width,
        reserve_space_for_menu=0,
    )

    def read() -> str:
        cols = shutil.get_terminal_size((100, 24)).columns
        print(f"\n{fg('238')}{'─' * cols}{RESET}")
        return session.prompt([("class:prompt", "❯ ")])

    return read


def run_chat() -> int:
    try:
        models = wait_for_models()
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
        print_connection_error(error)
        return 1
    global MODEL
    if MODEL not in models:
        if "LLM_MODEL" not in os.environ and models:
            MODEL = models[0]  # el modelo que esté sirviendo el llama-server
        else:
            print(f"Aviso: el modelo {MODEL!r} no aparece en {models!r}.", file=sys.stderr)

    state = State()
    try:
        props = request_json(f"{SERVER_URL}/props")
        state.server_props = props
        state.n_ctx = int(props.get("default_generation_settings", {}).get("n_ctx", state.n_ctx))
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError):
        pass
    if HW_STATS:
        threading.Thread(target=hw_monitor, args=(state,), daemon=True).start()

    lbl = " " * MARGIN
    print(f"\n{lbl}{fg(LABEL_COLOR)}{BOLD_ON}✻ Qwen chat{RESET} {fg(DIM_COLOR)}· {MODEL} · "
          f"{human(state.n_ctx)} de contexto · effort {state.effort}{RESET}")
    print(f"{lbl}{fg(DIM_COLOR)}/help para ver comandos{RESET}")

    read = make_reader(state)
    messages: list[dict] = []
    if SYSTEM_PROMPT:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})

    while True:
        try:
            user_text = read().strip()
        except (EOFError, KeyboardInterrupt):
            print("\nChat cerrado.")
            return 0
        if not user_text:
            continue

        cmd, _, arg = user_text.partition(" ")
        cmd = cmd.lower()
        if cmd in {"/salir", "/exit", "/quit"}:
            print("Chat cerrado.")
            return 0
        if cmd in {"/limpiar", "/clear"}:
            messages = messages[:1] if SYSTEM_PROMPT else []
            state.ctx_used = 0
            print(f"{lbl}{fg(DIM_COLOR)}Historial eliminado.{RESET}")
            continue
        if cmd in {"/effort", "/pensar"}:
            arg = arg.strip().lower()
            arg = EFFORT_ALIASES.get(arg, arg)
            if arg in EFFORTS:
                state.effort = arg
            elif cmd == "/pensar":
                state.effort = "off" if state.effort != "off" else "low"
            else:
                state.effort = EFFORT_ORDER[(EFFORT_ORDER.index(state.effort) + 1) % len(EFFORT_ORDER)]
            print(f"{lbl}{fg(DIM_COLOR)}effort: {state.effort}{RESET}")
            continue
        if cmd == "/config":
            show_config(state)
            continue
        if cmd == "/help":
            print()
            for name, desc in COMMANDS.items():
                print(f"{lbl}{fg(LABEL_COLOR)}{name:<10}{RESET}{desc}")
            continue

        messages.append({"role": "user", "content": user_text})
        try:
            assistant_text = stream_chat(messages, state)
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            print(f"Error HTTP {error.code}: {details}", file=sys.stderr)
            messages.pop()
            continue
        except (OSError, urllib.error.URLError) as error:
            print_connection_error(error)
            messages.pop()
            continue

        if assistant_text:
            messages.append({"role": "assistant", "content": assistant_text})
        else:
            messages.pop()
        messages = trim_history(messages, state)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="comprueba la conexión y muestra los modelos disponibles")
    parser.add_argument("--config", action="store_true",
                        help="muestra la configuración del servidor y del cliente")
    args = parser.parse_args()

    if args.check:
        try:
            models = wait_for_models()
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
            print_connection_error(error)
            return 1
        print(f"Conexión correcta: {BASE_URL}")
        print("Modelos: " + (", ".join(models) or "ninguno"))
        return 0
    if args.config:
        show_config(State())
        return 0
    return run_chat()


if __name__ == "__main__":
    raise SystemExit(main())

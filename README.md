# Servidor LLM local en Debian

*Qwen4-35B-A3B (MoE) served by llama.cpp on a Debian laptop with a 6 GB GPU, on demand via systemd
socket activation, plus a terminal chat client for the Mac and MoE benchmarks. Docs in Spanish/English.
Public copy of a private repo: raw benchmark logs are not included and hosts and paths are generic
(`gpu-box` is the SSH alias of the GPU machine). pi coding-agent setup:
[pi-qwen4-local](https://github.com/chico10117/pi-qwen4-local).*

Debian ejecuta **Huihui Qwen4-35B-A3B abliterated UD-Q3_K_XL** con llama.cpp
(`/data/llama.cpp-qwen4`) y CUDA, desde el 2026-12-15 (la unidad de Qwen3.6 quedó como
`llama-qwen.service.bak-20261215-qwen36`). El modelo tiene 65 536 tokens de contexto, arranca
sin razonamiento (`--reasoning off`) y la API lo identifica como `qwen4-35b-a3b`. El servidor arranca bajo demanda: el socket de usuario
[`llama-qwen-proxy.socket`](llama-qwen-proxy.socket) escucha en `127.0.0.1:11434`
de Debian. La primera conexión arranca
[`llama-qwen.service`](llama-qwen.service), que tarda ~15–60 s en cargar el
modelo. Después de 4 h sin conexiones se apaga solo y libera la GPU y la RAM.

## Usar el chat desde la MacBook

```sh
qwen --check
qwen
```

En esta Mac, `~/.local/bin/qwen` apunta a [`qwen-chat.sh`](qwen-chat.sh).
El script usa el alias SSH `gpu-box` para abrir el puerto local
`127.0.0.1:11435` cuando hace falta. `qwen --check` muestra el modelo disponible
y `qwen --config` muestra la configuración. Dentro del chat, usa `/help` para
ver los comandos y `/salir` para cerrar la sesión.

## Usar la API desde la MacBook

La URL base compatible con OpenAI es `http://127.0.0.1:11435/v1` y el modelo es
`qwen4-35b-a3b`. Si el cliente exige una clave, puedes usar `local`.

```sh
qwen --check
curl -fsS --max-time 30 http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "¿Cuál es la capital de Uruguay? Responde solo con el nombre de la ciudad."}],
    "chat_template_kwargs": {"enable_thinking": false},
    "max_tokens": 24
  }'
```

Si el modelo está dormido, la primera petición espera a que cargue. Ejecuta
`qwen --check` antes, o usa un `--max-time` de al menos 120 s.

Si falla la conexión, comprueba el socket y el endpoint de salud en Debian.
Que `llama-qwen` aparezca `inactive` es normal si nadie lo usó en 4 h.

```sh
ssh gpu-box 'systemctl --user is-active llama-qwen-proxy.socket llama-qwen; curl -fsS --max-time 120 http://127.0.0.1:11434/health'
```

## Configuración y mediciones

- La guía de uso y diagnóstico está en [INSTRUCCIONES.md](INSTRUCCIONES.md) y
  los ajustes de muestreo están en [SAMPLING.md](SAMPLING.md).
- El despliegue actual y sus parámetros están en [AGENTS.md](AGENTS.md).
- El script de comparación del 35B está en [moe_benchmark.py](moe_benchmark.py)
  y las mediciones están en [results/](results/).
- El [informe del 27B](REPORT.md) y el [script de comparación de contextos](context_benchmark.py)
  documentan el despliegue anterior de Qwen3.8-27B.
- Las pruebas previas con Ollama en la Mac están en la
  [comparación con Debian](MAC_OLLAMA_COMPARISON.md) y el
  [benchmark de código con contexto de 32K](MAC_OLLAMA_32K_BENCHMARK.md).

# Cómo usar el LLM desde esta Mac

La laptop Debian ejecuta **Huihui Qwen4-35B-A3B abliterated UD-Q3_K_XL** (desde el
2026-12-15; antes Qwen3.6) con un contexto de 65 536 tokens. La Mac se conecta mediante
un túnel SSH y accede a la API en `http://127.0.0.1:11435/v1` con el alias `qwen4-35b-a3b`.
El túnel lo mantiene el agente de launchd `local.tunnel-llm`.

## Inicio rápido

```sh
qwen --check
qwen
```

`qwen` usa el alias SSH `gpu-box` y abre el túnel en segundo plano cuando
hace falta. `qwen --check` comprueba la conexión y muestra el modelo disponible.
También puedes ejecutar `./qwen-chat.sh` desde el clon de esta Mac.

- Usa `/help` para ver los comandos y `/config` para consultar la configuración.
- Usa `/limpiar` para empezar una conversación nueva.
- Pulsa `Esc` y luego `Enter` para insertar una línea nueva en el chat interactivo.
- Pulsa `Ctrl-C` durante la generación para interrumpir la respuesta.
- Usa `/salir` para cerrar el cliente. El túnel queda abierto en segundo plano.

## Ajustes del chat

El cliente empieza con `/effort off` y un límite de 4096 tokens por petición.
El historial se va recortando a partir del 80 % del contexto. Puedes activar
el razonamiento nativo de Qwen4 con `/effort low` o `/effort high`. Como red de seguridad,
el cliente corta el razonamiento a los 4096 y 12 288 tokens respectivamente y fuerza la
respuesta, porque en `high` Qwen4 puede pensar sin terminar nunca. `/effort xhigh` no tiene tope
y usa un límite inicial de 16 384 tokens por petición. `low` es el útil; `medium` y `max`
se aceptan como alias de `low` y `xhigh`.
Consulta [SAMPLING.md](SAMPLING.md) para ver los parámetros de muestreo.

Para fijar un límite más corto por petición, usa `LLM_MAX_TOKENS`.

```sh
LLM_MAX_TOKENS=1024 qwen
```

Para abrir el chat con razonamiento activado y ocultar el texto intermedio,
usa `LLM_EFFORT` y `LLM_SHOW_REASONING`.

```sh
LLM_EFFORT=low LLM_SHOW_REASONING=0 qwen
```

## Usar un cliente compatible con OpenAI

Abre el túnel con `qwen --check` y configura el proveedor con estos valores.

```text
Base URL: http://127.0.0.1:11435/v1
Model: qwen4-35b-a3b
API key: local
```

La clave es opcional. Si envías peticiones directamente, sin parámetros sale sin
razonamiento. Para activarlo manda **las dos** claves juntas:
`"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "low"}` (niveles
low, high, xhigh). Si mandas `reasoning_effort` solo, el servidor responde HTTP 500. El
[ejemplo de la API](README.md#usar-la-api-desde-la-macbook) lo desactiva para
obtener una respuesta corta.

## Si no conecta

Comprueba si el túnel escucha en la Mac.

```sh
lsof -nP -iTCP:11435 -sTCP:LISTEN
```

Después comprueba el socket, el servicio y la API en Debian. El servidor
arranca con la primera conexión y se apaga tras 4 h sin conexiones, así que
`llama-qwen` detenido es normal. Lo importante es que el socket esté `active`.

```sh
ssh gpu-box 'systemctl --user is-active llama-qwen-proxy.socket'
ssh gpu-box 'systemctl --user status llama-qwen --no-pager'
ssh gpu-box 'curl -fsS --max-time 120 http://127.0.0.1:11434/health'
```

Para apagar el modelo ya, sin esperar las 4 h, ejecuta este comando. La
siguiente conexión lo vuelve a arrancar.

```sh
ssh gpu-box 'systemctl --user stop llama-qwen-proxy.service'
```

Consulta el registro para ver los últimos mensajes del servicio.

```sh
ssh gpu-box \
  'journalctl --user -u llama-qwen --no-pager -n 100'
```

## Detener solamente el túnel

Identifica el PID del proceso `ssh` que escucha en el puerto de la Mac.

```sh
lsof -nP -iTCP:11435 -sTCP:LISTEN
```

Comprueba con `ps -p PID -o command=` que el proceso corresponde al túnel de
Qwen. Ejecuta `kill PID` con ese número para cerrar el acceso desde la Mac.
El servidor sigue funcionando en Debian hasta cumplir 4 h sin conexiones.

## Seguridad

- El servidor escucha exclusivamente en `127.0.0.1:11434` de Debian.
- La Mac escucha exclusivamente en `127.0.0.1:11435` mientras existe el túnel.

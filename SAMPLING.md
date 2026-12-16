# Parámetros de muestreo del chat (`qwen` / `chat.py`)

Valores vigentes al 2026-11-10 para **Huihui Qwen3.6-35B-A3B abliterated Q4_K**
servido por `llama-server` (build b10950) en la laptop Debian. Fuente oficial
de comparación: la ficha de
[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), sección
*Best Practices*.

Estado: **valores provisionales**. Aún no hay un A/B que los respalde (ver
[Pendiente](#pendiente-prueba-ab)).

## Valores actuales

### Sin pensar (effort `off`, predeterminado)

| Parámetro | Usado | Oficial Qwen3.6 | Dónde se define |
|---|---|---|---|
| temperature | 0.7 | 0.7 | `NO_THINK_SAMPLING` en `chat.py` |
| top_p | 0.8 | 0.8 | `NO_THINK_SAMPLING` |
| top_k | 20 | 20 | `NO_THINK_SAMPLING` |
| min_p | **0.05** | 0.0 | default de llama-server (el cliente no lo envía) |
| presence_penalty | **0.5** | 1.5 | payload en `open_stream()` |
| repeat_penalty | 1.0 | 1.0 | default de llama-server |

### Pensando (effort `low`, `medium`, `high`, `max`)

| Parámetro | Usado | Oficial, tareas generales | Oficial, código preciso |
|---|---|---|---|
| temperature | **0.6** | 1.0 | 0.6 |
| top_p | 0.95 | 0.95 | 0.95 |
| top_k | 20 | 20 | 20 |
| min_p | **0.05** | 0.0 | 0.0 |
| presence_penalty | **0.5** | 1.5 | 0.0 |
| repeat_penalty | 1.0 | 1.0 | 1.0 |

### Resto

| Parámetro | Valor | Nota |
|---|---|---|
| DRY, XTC, mirostat, top_n_sigma, typical_p | apagados | defaults de llama-server |
| seed | aleatoria | cada respuesta es distinta |
| max_tokens | 4,096 + tope de pensamiento (16,384 en `max`) | oficial: 32,768 |
| logit_bias | `<|im_end|>` (248046) y `</think>` (248069) a −100 | solo en los primeros 24 tokens de una reparación |

Orden de los samplers en llama-server:

```
penalties → dry → top_n_sigma → top_k → typ_p → top_p → min_p → xtc → temperature → sorteo
```

Los filtros (top_k, top_p, min_p) deciden qué tokens pueden salir; la
temperatura se aplica al final y solo cambia el peso de los que sobrevivieron.

## Qué hace cada parámetro

- **temperature**: eleva cada probabilidad a 1/T y vuelve a normalizar. T < 1
  favorece al token más probable; T > 1 aplana el reparto; T = 0 es greedy.
  Ejemplo con probabilidades base 60.9 / 25.4 / 10.2 / 3.6 %: a T = 0.7 quedan
  72.4 / 20.8 / 5.6 / 1.2 %; a T = 0.3, 94.6 / 5.1 / 0.2 / 0.01 %.
- **top_k**: conserva solo los k tokens más probables.
- **top_p**: conserva los tokens más probables hasta sumar p de probabilidad.
- **min_p**: descarta los tokens con probabilidad menor que
  `min_p × probabilidad del más probable`. El umbral es relativo: estricto
  cuando el modelo está seguro, laxo cuando duda.
- **presence_penalty**: resta una cantidad fija al logit de todo token que ya
  apareció en la salida, para frenar repeticiones.

## Justificación

**temperature / top_p / top_k sin pensar (0.7 / 0.8 / 20).** Son los valores
oficiales. Con temperatura muy baja o greedy, los modelos Qwen tienden a caer en
bucles de repetición.

**temperature 0.6 al pensar.** Sin justificación sólida. Viene de las
recomendaciones de Qwen3 (generación anterior). Para Qwen3.6 corresponde al
modo de código preciso; para chat general la ficha pide 1.0. Hipótesis no
verificada: los modelos de razonamiento suelen entrenarse con RL muestreando a
T = 1.0, así que su razonamiento podría funcionar mejor con la distribución
natural. A favor de 0.6: reduce el peso de tokens poco probables, que son los que
disparan los cortes (ver abajo).

**presence_penalty 0.5 (oficial 1.5).** Bajado a propósito. La ficha advierte
que valores altos *"may occasionally result in language mixing and a slight
decrease in model performance"*; en un chat en español la mezcla de idiomas es un
riesgo real. Se probaron 0 y 0.5 contra los cortes y no hubo diferencia. 1.5 no
se ha probado.

**min_p 0.05 (oficial 0.0).** No fue decisión explícita: es el default de
llama-server porque el cliente no lo envía. Se mantiene porque descarta tokens
raros, que es donde empiezan los cortes. Con min_p 0.1 los cortes siguieron
(4 de 6 respuestas), así que reduce pero no elimina el problema. No se ha medido
si 0.0 lo empeora.

**max_tokens 4,096 (oficial 32,768).** El contexto del servidor es 32,768 tokens
en total e incluye todo el historial; 32K de salida no dejaría espacio para la
conversación. 4K basta para un chat. Si se alcanza el límite, el chat muestra
"⚠ respuesta cortada por el límite de tokens".

**logit_bias en reparaciones.** Este modelo a veces emite `<|im_end|>` a media
frase en conversaciones largas (diagnóstico en `AGENTS.md`, "Known model
quirk"). El caso típico: se muestrea un token poco probable (p. ej. `\n\n` al
2.7 %) y después `<|im_end|>` sube a 61–87 %. Cuando `looks_cut()` detecta el
corte, el cliente continúa desde ese punto con `<|im_end|>` y `</think>`
prohibidos durante 24 tokens, y después sigue normal (máximo 2 reparaciones).

## Cómo cambiarlos

- `LLM_TEMPERATURE=0.8 qwen`: sobrescribe la temperatura de ambos modos.
- `LLM_MAX_TOKENS=8192 qwen` fija `max_tokens` en cada petición, incluidas
  las continuaciones y las reparaciones.
- El resto se cambia en `chat.py` (`NO_THINK_SAMPLING`, `THINK_SAMPLING`,
  `presence_penalty` en `open_stream()`).
- `/config` dentro del chat (o `qwen --config`) muestra los valores en uso.

## Pendiente: prueba A/B

La prueba compara tres configuraciones con tres corridas por configuración.
Queda por incorporar el guion `t30.py`, que usa 17 mensajes del usuario y
17 respuestas.

| Config | presence_penalty | min_p | temperature pensando |
|---|---|---|---|
| A, actual | 0.5 | 0.05 | 0.6 |
| B, oficial | 1.5 | 0.0 | 1.0 |
| C, híbrida | 0.5 | 0.05 | 1.0 |

Antes de correrla hay que ampliar el guion:

- 4–5 preguntas de razonamiento con respuesta exacta, porque hoy solo 2 turnos
  usan pensamiento.
- Detección de mezcla de idiomas (palabras en inglés o caracteres CJK dentro de
  respuestas en español).

Métricas: respuestas cortadas y reparadas, aciertos de memoria y razonamiento,
mezcla de idiomas, tok/s. Recomendación provisional mientras tanto: temperature
pensando 1.0, presence_penalty 0.5 y min_p 0.05 enviado explícitamente desde
`chat.py`.

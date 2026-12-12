# Simulación de personas y perfiles mediante IA para crear datasets de opinión y gustos

Trabajo de Fin de Grado (Grado en Ingeniería Informática, ETSIINF, Universidad Politécnica de Madrid).
Autor: Hugo Eguiagaray Chaparro. Tutor: Pablo Calleja Ibáñez.

Se genera una población sintética con LLM abiertos (Qwen2.5-3B y Qwen2.5-7B Instruct) que valora películas
de MovieLens-1M, y se mide hasta qué punto reproduce las valoraciones reales, en especial las negativas.

- **Modo gemelo:** cada agente imita a un usuario real y vota películas cuyas notas reales se han reservado.
  Se compara ítem a ítem (AUC por usuario, distribución de notas, sesgo).
- **Modo población:** agentes nuevos con la demografía de `users.dat` votan un catálogo de 100 películas.
  Se compara en conjunto (orden de las películas, distribución de notas, diferencias entre grupos).
- **Variantes de perfil:** N (sin perfil), A (demografía), B (demografía y ficha de gustos generada por el LLM),
  C (demografía y 25 notas reales; solo modo gemelo).

## Estructura

```
src/tfg/data/      carga de ML-1M y split por usuario
src/tfg/llm/       cliente (API compatible con OpenAI: Ollama o vLLM), salida estructurada y semillas
src/tfg/profile/   prompts de las variantes y ficha de gustos (B)
src/tfg/sim/       ejecución de las llamadas (reanudable) y construcción de la población
src/tfg/eval/      baselines sin LLM y métricas
scripts/           ejecución, evaluación y utilidades
configs/           modelo y parámetros de cada entorno
tests/             pruebas (pytest)
```

## Datos

MovieLens-1M **no se incluye** en el repositorio (su licencia no permite redistribuirlo). Se descarga de
<https://grouplens.org/datasets/movielens/1m/> y se descomprime en `data/raw/ml-1m/`
(`movies.dat`, `ratings.dat`, `users.dat`). Referencia: F. M. Harper y J. A. Konstan (2015),
*The MovieLens Datasets: History and Context*, ACM TiiS 5(4), art. 19, DOI 10.1145/2827872.

Los resultados (`runs/`) tampoco se incluyen: son datos derivados de ML-1M y se regeneran con el código y las semillas.

## Instalación y pruebas

Requiere Python ≥ 3.11 y [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check . && uv run pytest -q
```

## Reproducir

El modelo se sirve con una API compatible con OpenAI y se elige con `--config`:

- **Local (Ollama, cuantizado):** `ollama pull qwen2.5:3b-instruct` (o `qwen2.5:7b-instruct`); configs `local.yaml` y `local_7b.yaml`.
- **GPU (vLLM, sin cuantizar):** configs `vllm_3b.yaml` y `vllm_7b.yaml`. Arranque usado para el 7B:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 --max-model-len 8192 \
  --gpu-memory-utilization 0.6 --served-model-name qwen2.5-7b \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'
```

Ejecución y evaluación (ejemplo con el 7B en vLLM; las ejecuciones se reanudan si se cortan):

```bash
# modo gemelo: 50 usuarios, variantes N/A/B/C, 3 repeticiones
uv run python scripts/run_pilot.py --config configs/vllm_7b.yaml --users 50 --conditions NABC --reps 3 --workers 16 --out runs/vllm_7b
uv run python scripts/eval_run.py --out runs/vllm_7b
uv run python scripts/eval_tastes.py --out runs/vllm_7b

# modo población: 500 agentes x 20 películas, variantes N/A/B
uv run python scripts/run_population.py --config configs/vllm_7b.yaml --workers 16 --out runs/pop_7b
uv run python scripts/eval_population.py --out runs/pop_7b

# salud de los logs (reintentos, respuestas inválidas, mezcla de idiomas)
uv run python scripts/log_health.py runs/vllm_7b/log.jsonl runs/vllm_7b/tastes.jsonl
```

Otros scripts: `explore_ml1m.py` (exploración de los datos), `make_pilot_split.py` (split del piloto),
`baselines_report.py` (baselines sin LLM), `show_prompts.py` (prompts literales de cada variante),
`smoke_llm.py` (prueba rápida del modelo local).

## Uso de IA

Gran parte del código de este repositorio se ha generado con Claude (Anthropic) a petición del autor, que lo ha
revisado, ejecutado y validado con pruebas automáticas y comprobando que los resultados se reproducen.
El detalle del uso de IA en el trabajo se declara en la memoria del TFG.
Los modelos Qwen2.5 son el objeto de estudio, no un asistente.

## Agradecimientos

A Pablo Calleja Ibáñez, tutor del TFG, y al Departamento de Inteligencia Artificial de la ETSIINF por el acceso a la
GPU en la que se ejecutaron los experimentos. A GroupLens (Universidad de Minnesota) por el conjunto de datos
MovieLens, y a los equipos de Qwen2.5, vLLM, XGrammar y Ollama por publicar sus modelos y herramientas.

## Referencias

- F. M. Harper y J. A. Konstan, "The MovieLens Datasets: History and Context", *ACM Trans. Interact. Intell. Syst.*,
  vol. 5, n.º 4, art. 19, 2015. DOI: [10.1145/2827872](https://doi.org/10.1145/2827872).
- Qwen Team, "Qwen2.5 Technical Report", arXiv:2412.15115, 2025.
- W. Kwon *et al.*, "Efficient Memory Management for Large Language Model Serving with PagedAttention", en
  *Proc. 29th Symp. Operating Systems Principles (SOSP)*, 2023. DOI: [10.1145/3600006.3613165](https://doi.org/10.1145/3600006.3613165).
- Y. Dong *et al.*, "XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models", en
  *Proc. 8th Conf. Machine Learning and Systems (MLSys)*, 2025.
- Ollama: <https://ollama.com>.

## Licencia

El código se distribuye bajo la licencia Apache 2.0 (ver [`LICENSE`](LICENSE)). Copyright 2026 Hugo Eguiagaray Chaparro.

MovieLens-1M se usa según las condiciones de GroupLens (uso de investigación, no comercial, sin redistribución);
ni el conjunto de datos ni los resultados derivados se incluyen en este repositorio.

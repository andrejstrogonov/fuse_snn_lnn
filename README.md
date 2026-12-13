# fuse_snn_lnn

OpenAI-совместимый прокси-сервис на **Rust + Axum**, который сжимает эмбеддинги в компактный 32-мерный fused-вектор (SNN + LNN) и ведёт persistent-память в **Qdrant** с поиском по косинусной близости. Подключается к любому OpenAI-совместимому бэкенду (OpenAI, Docker Model Runner, llama.cpp, Ollama, vLLM) и отдаёт готовые для интеграции Endpoints, включая потоковый чат (SSE) и `/metrics` для Prometheus.

## Зачем это нужно

- **Сжатие контекста для агентных сценариев**: вместо хранения сырых эмбеддингов (1024–1536 измерений) каждое вхождение памяти конвертируется в 32-мерный fused-вектор — в ~30–50 раз меньше данных, при этом фазированный (rate-coded) SNN+LNN энкодер сохраняет семантические паттерны.
- **RAG-память поверх любого OpenAI-совместимого эмбеддера**: тексты сохраняются в Qdrant, а в `/v1/chat/completions` автоматически подмешивается найденный контекст.
- **Стабильность для агентов** (Kilo Code / Cline): сервис чинит битые сообщения после сжатия контекста, ретраит транзиентные ошибки, восстанавливается при переполнении контекста и мапит «клиентские» 500 (llama.cpp) в понятные 400.
- **Наблюдаемость из коробки**: `/metrics` (Prometheus text format) + готовые дашборд и provisioning в `ops/`.

## Архитектура

```
                    ┌──────────────────────────────────────────────┐
  Kilo Code /       │  fuse_snn_lnn (порт 8080)     ┌────────────┐ │
  Cline / API  ───► │  Axum :8080                    │ Qdrant     │ │
                    │   /v1/chat/completions ──RAG──▶│ (память,   │ │
                    │   /v1/embeddings ──embed──────▶│  32-dim)   │ │
                    │   /memory/search               └────────────┘ │
                    │   /metrics ──────────────────────────────────►│ Prometheus ─► Grafana
                    │   │                                           │
                    │   ▼ (upstream: chat + embeddings)             │
                    │  OpenAI / Docker Model Runner / llama.cpp …   │
                    └──────────────────────────────────────────────┘
```

- **Embedding** (вход, напр. 1024) → `min_max_01` нормализация → **SNN** (LIF, 16 нейронов) + **LNN** (liquid, 16 нейронов) → конкатенация → L2-нормализация → **32-dim fused** → upsert в Qdrant.
- **Chat**: последний user-сообщение эмбеддится, ищется в памяти, найденный контекст подмешивается как system-сообщение, затем запрос проксируется в upstream (в т.ч. SSE-стриминг).

## Возможности

- OpenAI-совместимые Endpoints: `chat`, `embeddings`, `models`, `healthz`.
- Честный RAG: `/memory/search` и авто-инъекция контекста в чат.
- `store: false` у `/v1/embeddings` — эмбеддинги запросов не захламляют память.
- **Дедупликация** записи памяти (одна и та же память не пишется повторно).
- **Самолечение запросов**: починка `messages` после сжатия контекста (битые `tool_calls`, отсутствующий `content`), классификация причин ошибок, маппинг 500→400, ретраи с backoff, автосброс своего RAG-контекста при overflow.
- Полный SSE-passthrough для стриминга.
- `/metrics` без внешних зависимостей + дашборд Grafana с «прода»-диапазоном ratio поиски/upserts (2–5).
- Опциональный CUDA-бэкенд (`gpu` feature) на cudarc.

## Эндпоинты

| Метод | Путь | Описание |
|---|---|---|
| GET | `/healthz` | health check + размер fused-вектора |
| GET | `/v1/models` | список моделей (chat + embed) |
| POST | `/v1/embeddings` | эмбеддинг через fused-представление; опции: `store: bool` (по умолчанию `true`) |
| POST | `/v1/chat/completions` | чат с RAG и SSE-стримингом (`stream: true`) |
| POST | `/memory/search` | прямой поиск по памяти (`{ "query": "...", "top_k": 5 }`) |
| GET | `/metrics` | Prometheus-метрики |

## Переменные окружения

| Переменная | По умолчанию | Описание |
|---|---|---|
| `PORT` | `8080` | порт сервера |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | базовый URL OpenAI-совместимого upstream |
| `OPENAI_API_KEY` | — | ключ (для локальных моделей подойдёт любое значение, напр. `local`) |
| `CHAT_MODEL` | `gpt-4o-mini` | ID чат-модели upstream |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | ID эмбеддинг-модели upstream |
| `EMBEDDING_DIM` | `1536` | размерность эмбеддингов upstream (для bge-m3 = 1024) |
| `QDRANT_URL` | `http://localhost:6333` | URL Qdrant |
| `QDRANT_COLLECTION` | `fuse_snn_lnn` | имя коллекции (размерность — автоматически 32) |
| `UPSTREAM_TIMEOUT_SECS` | `300` | тайм-аут до upstream, сек |
| `RUST_LOG` | `info` | уровень логирования |

## Быстрый старт

### Запуск в Docker (рекомендуется)

```bash
cp .env.example .env   # заполните значения под свою модель
docker compose up --pull always -d --build
curl http://localhost:8090/healthz
```

Сервис слушает `8080` в контейнере и публикуется на `8090` хоста (`HOST_PORT`). В Docker Desktop включите Docker Model Runner и настройте доступ NVIDIA GPU. Compose объявляет chat- и embedding-модели в `models:`; Model Runner передаёт контейнеру endpoint и точные model IDs. NVIDIA GPU reservation для сервиса обязательна.

### Запуск из исходников

```bash
cargo run --release
# либо с GPU-бэкендом:
cargo run --release --features gpu
```

### Docker Model Runner и GPU

В `.env` задайте модельные IDs, доступные вашему Docker Model Runner:

```dotenv
OPENAI_API_KEY=local
DMR_CHAT_MODEL=ai/qwen2.5-coder
DMR_EMBEDDING_MODEL=ai/mxbai-embed-large
EMBEDDING_DIM=1024
HOST_PORT=8090
```

`docker compose up --pull always -d --build` подтягивает модели и запускает сервис с NVIDIA GPU reservation. Для других моделей замените DMR IDs; модель embeddings должна возвращать векторы размера `EMBEDDING_DIM`.

## Интеграция в Kilo Code (VS Code)

1. Запустите Compose после включения Docker Model Runner и NVIDIA GPU.
2. Проверьте `http://localhost:8090/healthz` и `http://localhost:8090/v1/models`.
3. В Kilo Code → Settings → API Configuration укажите **API Provider** `OpenAI Compatible`, **Base URL** `http://localhost:8090`, **API Key** `local`.
4. В поле **Model ID** введите `id` chat-модели из `/v1/models` (Compose передаёт ID из `DMR_CHAT_MODEL`). Не добавляйте `/v1` в Base URL.

Kilo Code подключается к OpenAI-compatible API приложения; Docker Model Runner обслуживает модели upstream, но не публикует этот пользовательский сервис как модель. Приложение использует отдельную DMR-модель embeddings для RAG.

## Jenkins CI/CD

В репозитории есть `Jenkinsfile`. Jenkins agent должен иметь label `docker && nvidia`, доступ к Docker Engine, NVIDIA Container Toolkit/GPU, Docker Model Runner с поддержкой Compose models, а также `curl`, `sh` и Compose plugin. Pipeline проверяет Compose, выполняет `cargo test` в Rust-контейнере, собирает образ; на ветке `main` поднимает стек и ждёт `/healthz`. Jenkinsfile использует `OPENAI_API_KEY=local`, подходящий для локального DMR; храните реальные upstream keys в Jenkins Credentials, если переключитесь на внешний API. Запуск production-деплоя требует, чтобы Docker daemon и DMR на Jenkins agent были тем же хостом, где сервис должен работать.

## Мониторинг (Prometheus + Grafana)

- `/metrics` отдаёт: HTTP-статусы по маршрутам, гистограммы латентности (p50/p95), счётчики памяти (upserts / searches / queries / dedup-skips), upstream-ошибки с классификацией причины, ретраи/восстановления.
- Готовые конфиги в `ops/`:
  - `ops/prometheus.yml` — scrape-job `fuse-snn-lnn` (по умолчанию `host.docker.internal:8090`);
  - `ops/grafana/provisioning/` — datasource `fuse-prometheus`;
  - `ops/grafana/dashboards/fuse-snn-lnn.json` — дашборд «Fuse SNN/LNN».
- Ratio-панель «Поиски / upserts»: зелёная зона **2–5 — прод-диапазон**; <1 — фаза загрузки корпуса, >5 — агент читает, но не запоминает.

Пример поднять мониторинг:

```bash
docker run -d --name prometheus -p 9090:9090 \
  --web.enable-admin-api \
  -v "$PWD/ops/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
  -v prom_data:/prometheus prom/prometheus \
  --config.file=/etc/prometheus/prometheus.yml --storage.tsdb.path=/prometheus

docker run -d --name grafana -p 3000:3000 grafana/grafana
# затем скопируйте provisioning и дашборд из ops/grafana/ в контейнер и перезапустите его.
```

## Тесты и разработка

```bash
cargo test --bin fuse_snn_lnn       # юнит-тесты (энкодер, санитайзер, классификатор, дедуп)
pwsh scripts/functional_test.ps1    # функциональный прогон 10/10 против поднятого сервиса
pwsh scripts/session_workload.ps1   # прод-сценарий: загрузка корпуса → шквал поисков
```

## Структура проекта

```
src/
  main.rs     — конфигурация, HTTP-клиент (тайм-ауты), запуск
  api.rs      — роутер, обработчики, санитайзер запросов, RAG
  metrics.rs  — Prometheus-метрики без внешних зависимостей
  fuse.rs     — fused SNN+LNN энкодер (32-dim)
  snn.rs      — LIF спайк-слой (rate-coded)
  lnn.rs      — liquid-слой
  qdrant.rs   — REST-клиент Qdrant
  openai.rs   — клиент OpenAI-совместимого upstream
ops/          — Prometheus/Grafana provisioning и дашборды
scripts/      — функциональные и нагрузочные тесты
```

## Лицензия и статус

Экспериментальный проект. Работает на CPU (по умолчанию) или CUDA (`features = ["gpu"]`). См. `HELP.md` — справочник по устранению неполадок.

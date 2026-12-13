# HELP.md — справочник по устранению неполадок

Всё, что может пойти не так при запуске `fuse_snn_lnn`, интеграции в Kilo Code / Cline и наблюдении через Prometheus/Grafana.

---

## 1. Сервис не стартует

### 1.1 «qdrant unreachable at …»

Сервис ретраит проверку Qdrant 10 раз по 2 секунды и завершается, если коллекция недоступна.

**Проверка:**
```bash
curl http://localhost:6333/healthz    # должно вернуть "healthz check passed"
```

**Решение:**
- Поднимите Qdrant: `docker compose up -d qdrant` (образ `qdrant/qdrant:v1.12.4`).
- Проверьте `QDRANT_URL`: из контейнера fuse это `http://qdrant:6333`, при запуске из исходников — `http://localhost:6333`.
- Если вручную запускали Qdrant с именем контейнера `qdrant`, а compose-сервис так и называется — порты/имена конфликтуют; используйте единый способ (compose).

### 1.2 «Invalid analysis target» у RustOwl

Не относится к fuse, но часто встречается в этом окружении — проходит после:

```bash
rustowl check .   # вместо пути к .rs-файлу
```
См. раздел про `rustowlc` ниже.

### 1.3 Порт 8080 занят (Apache/Jenkins)

По умолчанию сервис слушает `8080`, который часто занят Docker-контейнерами (Apache). Используйте:

```dotenv
PORT=8090                      # нативно
HOST_PORT=8090                 # в docker-compose (хостовое сопоставление 8090→8080)
```

---

## 2. Ошибки от upstream (модели)

Все upstream-ошибки логируются в WARN с полем `reason` и телом ответа + считаются в
`fuse_upstream_error_total{route="…",status="…",reason="…"}`.

### 2.1 `reason="malformed_messages"` (ответ llama.cpp «All non-assistant messages must contain 'content'»)

Возникает после сжатия контекста агентом: сообщения остаются без `content` или с битыми `tool_calls`.

**Сервис чинит сам** (санитайзер `sanitize_messages`):
- дозаполняет `content: ""` для не-assistant сообщений;
- удаляет `tool_calls` без функции;
- дозаполняет `type`/`arguments`;
- осиротевшие `tool`-сообщения превращает в `user`.

Это отражается счётчиком `fuse_messages_repaired_total`.

**Когда увидите:** если `malformed_messages` растёт — агент агрессивно компрессирует историю; сам эндпоинт продолжит отвечать 200.

### 2.2 `reason="context_overflow"` (500 от llama.cpp про размер контекста)

- Если переполнение вызвано **нашим** подмешанным RAG-контекстом — сервис сбрасывает только его и повторяет запрос (`fuse_context_shrink_recovered_total`); агент шаг не теряет.
- Если контекст переполнен самим агентским запросом (длинный файл OpenFPGA и т.п.) — запрос мапится в **400** с причиной. Лечение: поднять контекст модели (в Docker Model Runner — параметр контекста при запуске модели; чат-модель Qwen3.6 грузится с 262144 токенов, а не 8192), либо уменьшить `max_tokens`.

### 2.3 `reason="invalid_json"` (500 от llama.cpp «Failed to parse …»)

Обычно это битый JSON в `tool_calls.arguments` / `messages` с клиентской стороны. Сервис оставляет тело и мапит в 400 с `reason` — панель «Ошибки 5xx» остаётся на нуле.

### 2.4 `reason="tool_xml"`, `reason="content_policy"`, `reason="other"`

- `tool_xml` — подозрение на разорванный XML-тег инструмента (например `<write_to_file>` сломан компрессией).
- 500 с причиной `other` после всех ретраев → **502 Bad Gateway**; это честная серверная ошибка (модель недоступна/OOM/зависла).

### 2.5 Тайм-аут до модели (502, «operation timed out»)

По умолчанию `UPSTREAM_TIMEOUT_SECS=300` (5 минут). Длинная генерация за пределом → 502. Увеличьте тайм-аут для очень тяжёлых запросов либо уменьшайте `max_tokens` у агента. В лог при старте: `upstream timeout configured timeout_secs=300`.

---

## 3. Embeddings

### 3.1 «Pooling type 'none' is not OAI compatible» (400 от модели)

Чат-модель (Qwen3 и подобные) не умеет выдавать эмбеддинги — GGUF без pooling. **Используйте отдельную небольш модель** для `/v1/embeddings`, например:

```bash
docker model pull hf.co/ggml-org/bge-m3-Q8_0-GGUF:Q8_0   # dim = 1024
```

Затем: `EMBEDDING_MODEL=huggingface.co/ggml-org/bge-m3-q8_0-gguf:Q8_0`, `EMBEDDING_DIM=1024`.

### 3.2 «Unauthorized to pull model» в Docker Model Runner

Некоторые репозитории HF требуют авторизацию (например unsloth-эмбеддинги). Берите публичные GGUF: `ggml-org/bge-m3-Q8_0-GGUF`.

### 3.3 Память не заполняется

- Проверьте, что у запроса не стоит `"store": false` (это флаг «просто эмбеддинг запроса, не сохранять»).
- Проверьте дедуп: повторная запись того же текста игнорируется (`fuse_memory_upserts_skipped_total`).
- Проверьте `fuse_qdrant_errors_total` и логи `qdrant upsert failed`.

---

## 4. Соотношение поиски/upserts (панель Grafana)

Формула: `fuse_memory_searches_total / fuse_memory_upserts_total`.

| Зона | Значение | Смысл |
|---|---|---|
| Красный | < 1 | фаза загрузки корпуса (накапливаем память) |
| Жёлтый | 1–2 | компромисс |
| **Зелёный** | **2–5** | **прод-режим: память загружена один раз, поиск на каждый запрос** |
| Фиолетовый | > 5 | агент много читает, но ничего не запоминает |

**Как попасть в 2–5:**
- Загружайте корпус один раз (`store: true`), дальше только поиск.
- Поиски (`/memory/search` и RAG-чат) не пишут в память.
- `store: false` для эмбеддингов запросов.
- Дедуп не даёт upsert'ам раздуваться (счётчик `fuse_memory_upserts_skipped_total`).

Если ratio упал ниже 2 — агент стал активно сохранять память (нормально при изучении нового репозитория); выше 5 — вероятно, сломана запись памяти или всё «ищем у воздуха».

---

## 5. Дашборд Grafana

- **Datasource**: `fuse-prometheus` → `http://host.docker.internal:9090` (а не `prometheus:9090` — контейнеры на bridge-сети, DNS по имени не работает).
- **Панель «Ошибки upstream по причине»** читает `fuse_upstream_error_total`; после фиксирующих правок старые сэмплы можно вычистить из TSDB:
  ```bash
  curl -X POST --data-urlencode 'match[]={__name__=~"fuse_.*"}' \
    http://localhost:9090/api/v1/admin/tsdb/delete_series
  curl -X POST http://localhost:9090/api/v1/admin/tsdb/clean_tombstones
  ```
  (требует запуска Prometheus c `--web.enable-admin-api`).
- Провизорный файл дашборда подхватывается автоматически (updateIntervalSeconds=10); конфиг — `ops/grafana/dashboards/fuse-snn-lnn.json`.

---

## 6. Kilo Code / Cline в VS Code

1. Base URL: `http://localhost:8090` (+ `/v1` не добавляется).
2. API Key: любое значение, напр. `local`.
3. Model ID: полное имя модели из `CHAT_MODEL`.
4. Если агент получает пустой ответ при работе с reasoning-моделью — это исчерпание `max_tokens`:
   reasoning-фаза съедает весь бюджет, `content` остаётся пустым, но ответ не ошибка. Поднимайте `max_tokens` ≥ 400 в настройках клиента.
5. Панель «Статусы HTTP»: единственный 400 при нормальной работе — локальная валидация (мусорное тело): «chat request must be a JSON object with a `messages` array»; на upstream и на 5xx это не влияет.

---

## 7. RustOwl (отдельно от fuse)

Распространённые проблемы на Windows:

- `rustowlc not found; fallback` → `rustowl.exe` ищет `rustowlc.exe` в `~\.rustowl\sysroot\<toolchain>\bin\`. После установки через релизный zip `rustowlc.exe` лежит во вложенном `~\.rustowl\rustowl\sysroot\...\bin` — скопируйте его в основной sysroot:
  ```bash
  Copy-Item "$env:USERPROFILE\.rustowl\rustowl\sysroot\*\bin\rustowlc.exe" "$env:USERPROFILE\.rustowl\sysroot\*\bin\"
  ```
- Проверка: `rustowl check C:\путь\к\проекту` → должно завершиться `Successfully analyzed`.
- Для RustRover: плагин `intellij-rustowl` 0.6.1 (build 261–263), путь к серверу прописан в `%APPDATA%\JetBrains\RustRover2026.3\options\rustowl.xml` → `C:\Users\<user>\.cargo\bin\rustowl.exe`.

---

## 8. Docker / Compose

- **Переменная `HOST_PORT`** публикует сервис на хосте (по умолчанию `8090`, т.к. `8080` часто занят).
- **`.env`**: создан из `.env.example`; не коммитьте его (добавлено в `.gitignore`).
- **`OPENAI_API_KEY`** по умолчанию `local` — локальным upstream-серверам ключ безразличен; для OpenAI пропишите реальный.
- **GPU**: сборка `--features gpu` требует CUDA-тулчейн (по умолчанию — CPU). Для GPU в compose подключите `deploy.resources.reservations.devices` с драйвером nvidia (в Docker Desktop — WSL2 GPU).
- **Логи**: `docker compose logs -f fuse-snn-lnn`; в колонке дашборда «Ошибки по причине» видно то же, что в WARN-логах.

---

## 9. Чек-лист «всё чисто»

- `curl http://localhost:8090/healthz` → `{"status":"ok",...}`.
- `fuse_upstream_errors_total = 0`, `fuse_qdrant_errors_total = 0`.
- `sum(fuse_http_requests_total{status=~"5.."}) = 0`.
- ratio «Поиски/upserts» в зелёной зоне 2–5.
- Prometheus targets: `fuse-snn-lnn` up, `prometheus` up.
- Юнит-тесты зелёные: `cargo test --bin fuse_snn_lnn` (14+), функциональный прогон 10/10.

# findex

[![CI](https://github.com/8583009-glitch/findex/actions/workflows/ci.yml/badge.svg)](https://github.com/8583009-glitch/findex/actions/workflows/ci.yml)

**Пошукова система по документації Python-бібліотек, написана з нуля за курс: лінивий
конвеєр → інвертований індекс → BM25 → паралельна збірка → asyncio-краулер → FastAPI →
NumPy і семантичний пошук.**

**Жива адреса:** `https://findex-8583009-glitch.onrender.com` ← *вписати після деплою (див. [Деплой](#деплой))*
· **Відео (2–3 хв):** *посилання після запису* · Автор: **Ніка Воронова**

![Демо: пошук фрази і гібридний пошук перефразованого запиту](docs/demo.gif)

| 3 064 документи · 20.6 МБ · 3.1 млн токенів | p95 **551 мс** при 50 одночасних запитах (1 процес, 2 vCPU) | **×33** скорер на NumPy · **×25** снипети · **×30** завантаження |
|---|---|---|

## Швидкий старт

```bash
uv sync                                              # Python 3.13, залежності з uv.lock
python scripts/build_corpus.py --out data/pydocs     # корпус: API-документація встановлених пакетів
uv run findex index data/pydocs --out index.bin --positions
uv run findex search index.bin '"event loop" (asyncio OR trio) NOT deprecated'
uv run findex serve --index index.bin                # http://127.0.0.1:8000  (API: /docs)

# семантичний і гібридний пошук (необов'язково)
python scripts/download_model.py && uv pip install onnxruntime
uv run findex embed index.bin
uv run findex search index.bin "shrink data so it takes less disk space" --mode hybrid
```

Команди: `findex index | search | stats | crawl | embed | serve`; `-v`/`-vv` — логи в stderr;
`search --json` — JSON lines у stdout.

## Як це влаштовано

```mermaid
flowchart LR
    A["data/pydocs/*.txt<br/>build_corpus.py"] --> D
    B["сайт / дзеркало"] -->|"findex crawl<br/>asyncio, robots.txt"| C["crawl.jsonl"] --> D
    D["iter_documents<br/>лінивий генератор"] --> E["tokenize<br/>NFC · casefold · regex"]
    E --> F["build_partial × N процесів"] --> G["merge → Index<br/>term → postings"]
    G -->|save| H[("index.bin<br/>JSON-заголовок + array-блоки")]
    H -->|"load / np.memmap"| I["Index + NumpyIndex"]
    H -.->|"findex embed<br/>MiniLM ONNX"| J[("index.emb.npy<br/>18 661 × 384")]
    I --> K["парсер запитів<br/>AND · OR · NOT · фрази"] --> L["BM25 / TF-IDF<br/>NumPy · argpartition"]
    J --> M["semantic<br/>E @ q · best chunk"]
    L --> N["RRF hybrid"]
    M --> N
    N --> O["снипети"]
    O --> P["CLI: typer + rich"]
    O --> Q["FastAPI: /search /docs /stats /health<br/>Jinja2 UI"]
```

| Модуль | Лаба | Що робить |
|---|---|---|
| `corpus.py`, `tokenize.py`, `stats.py` | 1 | генератор документів (txt / JSONL / .gz), токенізатор, статистика за один прохід |
| `models.py`, `index.py`, `search.py`, `store.py` | 2 | `Posting`/`DocMeta` (frozen, slots), інвертований індекс, Boolean merge/set, формати `.pkl/.json/.bin` |
| `index.py` (`Index`), `query.py`, `ranking.py`, `utils.py` | 3 | `Index` як `Mapping`, `open_index`, рекурсивний парсер, `Scorer`-протокол, `@timed`, `lru_cache`, снипети |
| `cli.py`, `tests/`, `.github/workflows/` | 4 | typer + rich, pyright strict, тести з Hypothesis, CI, wheel |
| `parallel.py` | 5 | `build_partial` / `merge`, serial / threads / processes, `spawn` |
| `crawler/` | 6 | `fetch` (timeout, backoff + jitter, Retry-After), `RobotsCache`, `crawl` (Queue + TaskGroup) |
| `web/` | 7 | FastAPI + Pydantic на межі, `lifespan`, pydantic-settings, request id, Jinja2 UI |
| `vector.py`, `embed.py` | 8 | NumPy-скорер, MiniLM + WordPiece, семантичний пошук, RRF |

## Корпус

API-документація встановлених Python-бібліотек: stdlib + numpy, scipy, pandas,
scikit-learn, matplotlib, networkx, pydantic, starlette тощо (41 пакет). Один документ —
один модуль: docstring модуля + публічні класи/функції з сигнатурами, витягнуті **статично**
через `ast` (`scripts/build_corpus.py`, нічого не імпортується). Корпус генерується й не
комітиться (`data/` у `.gitignore`); для лаби 6 той самий корпус роздає локальне
HTML-дзеркало `scripts/mirror_site.py`. Чому він: його цікаво шукати («як прочитати csv»), і я
знаю правильні відповіді — це дало чесну розмітку для P@5.

## Вимірювання (лаби 1–8)

Машина для всіх чисел: Intel Xeon @ 2.10 GHz, **2 ядра**, 7 GB RAM, Linux, CPython 3.13.18
(+ 3.13.14t для лаби 5). Методика, повні таблиці й пояснення — у **[docs/LABS.md](docs/LABS.md)**.

**Лаба 1 — eager vs lazy** (весь корпус, пік `tracemalloc`):

| Version | Documents | Peak memory | Elapsed |
|---|---|---|---|
| eager (lists) | 3 064 | 199.3 MiB | 8.24 s |
| lazy (generators) | 3 064 | **8.3 MiB** | 7.21 s |

**Лаба 2 — представлення постінгів і формати** (641 505 постінгів):

| Postings | Peak (build) | Pickle size | Load |
|---|---|---|---|
| plain `@dataclass` | 74.5 MiB | 14.4 MiB | 0.43 s |
| `slots=True` | 50.1 MiB | 10.7 MiB | 1.03 s |
| `array('I')` pairs | **22.8 MiB** | **7.2 MiB** | **0.05 s** |

| Format | Size | Save | Load |
|---|---|---|---|
| `.pkl` | 10.7 MiB | 2.38 s | 0.94 s |
| `.json` | 6.2 MiB | 2.30 s | 0.45 s |
| `.bin` (array) | **6.0 MiB** | **0.11 s** | **0.31 s** |

Merge vs set: на довгих списках `set` швидший у 2.5–10× (операції в C), merge — лише на крихітних.

**Лаба 3 — якість ранжування**: P@5 на 10 розмічених запитах — **BM25 0.66** проти TF-IDF 0.58.
Sanity-check-и на корпусі: рідкісний терм вище частого; 20-те повторення додає 0.37 %
балу BM25; короткий документ з одним входженням — 4.86 проти 0.52 у довгого.

**Лаба 4** — pyright strict: 0 помилок; Hypothesis-властивості, CLI через `CliRunner`;
покриття 83 % на момент лаби 4 (зараз 78 % — `embed.py`/`cli embed` залежать від моделі).

**Лаба 5 — паралельна збірка** (медіана з 3 запусків, прискорення відносно serial):

| Executor | Workers | Wall | CPU | Speedup |
|---|---|---|---|---|
| serial | 1 | 2.06 s | 2.05 s | 1.00× |
| threads (GIL) | 2 / 8 | 2.39 / 2.73 s | 2.41 / 2.78 s | 0.86× / 0.76× |
| processes | 2 | **1.66 s** | 2.81 s | **1.24×** |
| threads (3.13t, без GIL) | 2 | 1.75 s | 2.94 s | 1.21× |

Free-threaded збірка відкрила гонку зі спільним `Counter`: 9–12 тис. втрачених оновлень
(виправлено, див. [docs/GIL.md](docs/GIL.md)). Контрольний I/O-bound дослід: 32 потоки — ×24.6.

**Лаба 6 — краулер** (300 сторінок, дзеркало з затримкою 100 мс):

| Concurrency (per host) | Wall | Pages/s |
|---|---|---|
| 1 (1) | 55.9 s | 5.4 |
| 5 (5) | 12.7 s | 23.6 |
| 20 (20) | **5.9 s** | **51.2** |
| 20 (2) | 27.9 s | 10.8 |

**Лаби 7 → 8 — HTTP-навантаження** (`oha`, `/search`, 1 200 різних URL, 50 з'єднань):

| Target | RPS, лаба 7 | RPS, лаба 8 | p95, лаба 7 | p95, лаба 8 |
|---|---|---|---|---|
| 1 worker, `async def` | 56.0 | 175.1 | 1 196 ms | 424 ms |
| 1 worker, `def` | 53.7 | **129.0** | 1 225 ms | **551 ms** |
| 4 workers, `def` | 106.7 | 170.2 | 888 ms | 532 ms |
| deployed | *після деплою* | | | |

`async def` з CPU-роботою блокує цикл подій (`/health` чекав до 7 с) — тому в коді `def`.

**Лаба 8 — швидкість і семантика:**

| Що | До | Після |
|---|---|---|
| скоринг BM25, терм `the` | 2.02 ms | **0.061 ms** (×33) |
| скоринг BM25, рідкісний терм | 0.010 ms | 0.018 ms (×0.7 — фіксована ціна NumPy) |
| снипети важкого запиту | 301 ms | **12 ms** (×25) |
| завантаження для скорингу | 274 ms (об'єкти) | **9 ms** (`np.memmap`) |
| збірка індексу (serial) | 2.10 s | 1.81 s |

| P@5, 15 запитів (10 з лаби 3 + 5 перефразованих) | keyword | semantic | hybrid (RRF) |
|---|---|---|---|
| середнє | 0.48 | 0.49 | **0.56** |

## Обмеження

* **Деплой, Docker-образ, відео** підготовлені (Dockerfile, `render.yaml`, команди нижче),
  але в середовищі, де писався код, не було Docker-демона й доступу до Render: образ не
  зібраний, сервіс не розгорнутий. `uv.lock` треба згенерувати один раз (`uv lock`) — без
  мережі його не можна було створити.
* **Пам'ять**: індекс тримається як об'єкти Python (~250 МБ RSS на процес з позиціями). На
  10× корпусі треба лишити тільки масиви (`NumpyIndex` + `memmap`) і стиснуті позиції.
* **Корпус у Docker-образі менший** (~870 модулів: stdlib + пакети образу), бо корпус
  генерується зі встановлених пакетів.
* **Семантика**: 21 хв на ембединги на CPU; маленька модель погано розуміє фрагменти з
  кодом; без стемінгу keyword-пошук не зводить «compress» і «compression».
* **2 ядра** обмежують усі паралельні виміри (стеля ×2).
* Краулер перевірено лише на власному локальному дзеркалі.

## Деплой

```bash
uv lock && git add uv.lock && git commit -m "Add uv.lock"   # один раз, потрібна мережа
docker build -t findex . && docker run -p 8000:8000 findex
# Render: New → Blueprint → цей репозиторій (render.yaml: Docker, healthCheckPath /health)
python bench/lab07_load.py --remote https://findex-8583009-glitch.onrender.com    # рядок "deployed"
```

## Документи

* [docs/LABS.md](docs/LABS.md) — журнал лаб 1–8: усі таблиці, методика, пояснення
* [docs/GIL.md](docs/GIL.md) — GIL, процеси, Амдал, free-threading, гонка (лаба 5)
* [docs/PROFILING.md](docs/PROFILING.md) — гарячі місця, гіпотези до / результати після (лаба 8)
* `docs/flame_*.svg` — флейм-графи py-spy; `docs/lab05_speedup.png` — графік прискорення

Ліцензія MIT.

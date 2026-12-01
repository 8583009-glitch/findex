# findex — пошукова система по документації Python

[![CI](https://github.com/8583009-glitch/findex/actions/workflows/ci.yml/badge.svg)](https://github.com/8583009-glitch/findex/actions/workflows/ci.yml)

Навчальний проєкт курсу «Python — Build a Search Engine». Автор: **Ніка Воронова**.

Кожна лабораторна додає одну особливість мови та один крок проєкту; стан після кожної лаби
позначено git-тегом `lab-01` … `lab-08`.

## Корпус

**API-документація встановлених Python-бібліотек**: стандартна бібліотека + numpy, scipy,
pandas, scikit-learn, matplotlib, networkx, pydantic, starlette тощо (41 пакет).

* 1 документ = 1 модуль Python; текст = docstring модуля + усі публічні класи/функції/методи
  з сигнатурами й docstring-ами (приблизно те, що показує `pydoc`);
* витягується **статично** через `ast` — жоден модуль не імпортується й не виконується;
* перший рядок файлу — назва модуля (`pandas.core.frame`), вона ж заголовок результату.

```bash
python scripts/build_corpus.py --out data/pydocs      # ~12 с
```

На моїй машині: **3 064 документи, 20.6 МБ тексту, 3.13 млн токенів, словник 46 560 термів**.
Вимога «~1 000 документів або ~50 МБ» виконана за кількістю документів. Корпус генерується,
у git не потрапляє (`data/` у `.gitignore`). На іншій машині набір пакетів буде трохи іншим —
скрипт бере те, що встановлено.

Чому цей корпус: його цікаво шукати («як прочитати csv», «parse command line arguments»),
а для оцінки якості ранжування (P@5, лаби 3 і 8) я точно знаю правильні відповіді.

## Структура

```txt
src/findex/
  corpus.py      iter_documents(root) -> Iterator[Document]   (лаба 1)
  tokenize.py    tokenize(text) -> Iterator[str]               (лаба 1)
  stats.py       python -m findex.stats data/pydocs            (лаба 1)
  models.py      Posting, DocMeta — frozen, slotted dataclasses (лаба 2)
  index.py       build_index: один прохід -> InvertedIndex       (лаба 2)
  search.py      Boolean-пошук: merge / set                      (лаба 2)
  store.py       save/load: .pkl, .json, .bin (array); open_index (лаби 2–3)
  query.py       рекурсивний парсер запитів -> дерево вузлів     (лаба 3)
  ranking.py     Scorer: TfIdf / BM25, search(top-k), снипети    (лаба 3)
  utils.py       @timed, пік RSS                                 (лаба 3)
  cli.py         typer-застосунок `findex index|search|stats`    (лаба 4)
  parallel.py    build_partial / merge, serial|threads|processes (лаба 5)
  crawler/       fetch.py, robots.py, crawl.py — asyncio-краулер (лаба 6)
scripts/mirror_site.py    локальне HTML-дзеркало корпусу для краулера (лаба 6)
docs/GIL.md               сторінка про GIL, Амдала і free-threading (лаба 5)
.github/workflows/ci.yml  ruff + pyright strict + pytest на push/PR
eval/                     розмічені запити + P@5
scripts/build_corpus.py   генерація корпусу
bench/                    скрипти вимірювань
tests/
```

---

## Лаба 1 — ітератори, генератори та корпус

```bash
python -m findex.stats data/pydocs            # лінивий конвеєр
python -m findex.stats data/pydocs --limit 200 # перші 200 документів (itertools.islice)
python -m findex.stats data/pydocs --eager     # навмисно «жадібна» версія
```

* `iter_documents` — генератор: `next(iter_documents(Path("data/pydocs")))` повертається за
  ~30 мс (лише `sorted(rglob)` шляхів + читання **одного** файлу). Підтримує дерево `.txt` і
  JSON-lines (`.jsonl`, `.jsonl.gz`). Невалідний UTF-8 → попередження в лог і
  `errors="replace"`, збірка не падає.
* `tokenize` — генератор над `re.finditer`: NFC → `casefold()` → регулярка `[^\W_]+(?:'[^\W_]+)*`.

### Правила токенізатора

| Випадок | Правило | Приклад |
|---|---|---|
| регістр | `casefold()`, не `lower()` | `Straße`, `STRASSE` → `strasse` |
| Unicode | NFC перед усім | `café` → `café` |
| літери | будь-які Unicode-літери | `Київ` → `київ` |
| `_` | розділяє | `read_csv` → `read`, `csv` |
| дефіс | розділяє | `thread-safe` → `thread`, `safe` |
| цифри | числа — окремі токени; змішані лишаються цілими | `3.13` → `3`, `13`; `float64` |
| апостроф | всередині слова — частина слова; `’ ʼ ‘ ´` → `'` | `п’ять` → `п'ять`, `don't` |
| лапки | апостроф на краю відкидається | `'quoted'` → `quoted` |

Стоп-слова не видаляю й стемінгу немає: IDF у BM25 (лаба 3) і так знецінює `the`.
Тести: `tests/test_tokenize.py` (10 перевірок: регістр, кирилиця, комбінований наголос,
пунктуація, порожній рядок, апострофи, дефіси, цифри).

### Вимірювання: eager vs lazy (повний корпус)

`python bench/lab01_eager_vs_lazy.py data/pydocs` — медіана з 3 запусків, пам'ять — пік
`tracemalloc`. Машина: Intel Xeon @ 2.10 GHz, 2 vCPU, 7 GB RAM, Python 3.13.

| Version | Documents | Tokens | Peak memory | Elapsed |
|---|---|---|---|---|
| eager (lists) | 3 064 | 3 133 921 | **199.3 MiB** | 8.24 s |
| lazy (generators) | 3 064 | 3 133 921 | **8.3 MiB** | 7.21 s |

**Куди пішла пам'ять.** Жадібна версія тримає одночасно три речі: список усіх 3 064 текстів
(≈ 21 МБ — це майже весь корпус), список списків токенів і ще один плаский список тих самих
токенів. Головний споживач — токени: кожен `match.group()` — окремий об'єкт `str`
(≈ 40 байт заголовка + довжина, у середньому ~46 байт), тобто 3.13 млн × 46 ≈ 145 МБ, плюс
по 8 байт на вказівник у кожному з двох списків (2 × 25 МБ). Разом ≈ 200 МБ — рівно те, що
показав `tracemalloc`. Лінива версія в будь-який момент тримає лише **поточний документ**
(найбільший — `pandas.core.frame`, 269 КБ, плюс його NFC/casefold-копії) і `Counter`.
Пам'ять не нульова, бо `Counter` — це відповідь: 46 560 унікальних рядків-ключів (~2.5 МБ) і
хеш-таблиця під них (~2.5 МБ), а ще буфери поточного документа. Час майже однаковий
(у ледачої трохи менший — немає мільйонів алокацій під списки): обидві версії роблять ту саму
роботу, різниця лише в тому, *скільки* проміжних даних живе одночасно. На корпусі в 10 разів
більшому жадібна версія з'їла б ~2 ГБ, лінива — ті самі ~10 МБ плюс ріст словника.

---

## Лаба 2 — інвертований індекс: словники, хешування та пам'ять

```bash
python -m findex.index data/pydocs --out index.bin [--positions]   # будує і зберігає
python -m findex.search index.bin "parse command line arguments"   # завантажує і шукає
python -m findex.search index.bin "asyncio OR trio NOT thread" --engine set
```

Обидві команди друкують час і пік пам'яті. Індекс корпусу: **3 064 документи, 46 560 термів,
641 505 постінгів**.

* `build_index` споживає лінивий конвеєр лаби 1: для кожного документа рахує `Counter`
  (або `defaultdict(list)` позицій), *скидає* його в `defaultdict(list)` постінгів і забуває
  документ. Документи йдуть у порядку зростання `doc_id`, тому кожен список постінгів
  відсортований без жодного `sort`.
* `Posting(doc_id, tf, positions=())` і `DocMeta(doc_id, path, title)` —
  `@dataclass(frozen=True, slots=True)`: хешовані (є тест, що їх можна класти в `set`).
* Позиції токенів — опційно, прапорець `--positions` (знадобляться для фраз у лабі 3).
* Запити: `a b` = AND, `OR`, `NOT`, зліва направо; кожне слово проходить той самий токенізатор.
  AND/OR/NOT — двовказівникове злиття відсортованих списків; `--engine set` — через `set`.

### Збереження: розмір і час (`bench/lab02_store.py`, медіана з 3)

| Format | Positions | File size | Save (s) | Load (s) |
|---|---|---|---|---|
| `.pkl` | no | 10.7 MiB | 2.38 | 0.94 |
| `.json` | no | 6.2 MiB | 2.30 | 0.45 |
| `.bin` | no | **6.0 MiB** | **0.11** | **0.31** |
| `.pkl` | yes | 19.9 MiB | 3.34 | 1.29 |
| `.json` | yes | 20.8 MiB | 5.92 | 1.28 |
| `.bin` | yes | 22.9 MiB | 0.64 | 0.71 |

`.bin` — мій бінарний формат: JSON-заголовок (терми, метадані) + кілька плоских
`array('I')`/`array('Q')` (зсуви термів, doc_id, tf, позиції), кожен пишеться `tofile` і
читається одним `frombytes`. Час завантаження `.bin` — це майже повністю створення 641 тис.
об'єктів `Posting` з масивів (масиви без об'єктів читаються за 0.05 с, див. нижче).

**Чому pickle небезпечний.** `pickle` — це не дані, а програма для маленької віртуальної
машини: опкод `REDUCE` викликає *будь-який* імпортований callable з будь-якими аргументами,
а клас може визначити `__reduce__`, що поверне `(os.system, ("rm -rf ~",))`. Тобто
`pickle.load` на завантаженому файлі = запуск завантаженого скрипта. У `store.py` біля
`load_pickle` про це коментар; для чужих файлів — `.json` або `.bin` (там читаються лише числа
й рядки).

Дві знахідки під час вимірювань:

* **pickle + `python -m`**. Перший збережений `.pkl` не завантажувався: модуль `findex.index`,
  запущений як `-m`, має ім'я `__main__`, і pickle записав клас як `__main__.InvertedIndex`.
  Виправлення — у `main()` імпортувати модуль за справжнім іменем (`from findex import index as real`).
* **GC під час завантаження.** Завантаження pickle займало 1.6 с, з них половина — циклічний
  збирач сміття: кожні ~2000 алокацій він запускається й переглядає купу, що росте. Ми
  точно знаємо, що 650 тис. нових об'єктів — не сміття, тож `load` працює в контексті
  `no_gc()` → 0.8 с.

### Дослідження пам'яті: три представлення постінгів (`bench/lab02_memory.py`)

| Postings representation | Peak memory (build) | Index file size (pickle) | Load time |
|---|---|---|---|
| `list[Posting]` with plain `@dataclass` | 74.5 MiB | 14.4 MiB | 0.43 s |
| `list[Posting]` with `slots=True` | 50.1 MiB | 10.7 MiB | 1.03 s |
| `array('I')` pairs (doc_ids, tfs) — no objects | **22.8 MiB** | **7.2 MiB** | **0.05 s** |
| (довідково) `slots=True` + positions | 166.1 MiB | 19.9 MiB | 1.43 s |

**Куди пішли байти.** Спільна частина всіх рядків — ~15 МБ: словник на 46 560 термів
(рядки-ключі + хеш-таблиця), `doc_meta` (3 064 `DocMeta` зі шляхами й заголовками) і
`doc_lengths`. Решта — постінги, 641 505 штук:

Розміри перевірив `sys.getsizeof` і `tracemalloc` на 100 тис. об'єктів:

* **plain dataclass**: сам об'єкт — 48 Б (заголовок + вказівник на `__dict__`), плюс значення
  атрибутів, які у 3.13 зберігаються окремим масивом «inline values» / `__dict__` — ще ~48 Б,
  плюс 8 Б вказівника у списку ≈ **104 Б на постінг** → ~64 МБ.
  (`int`-и майже безкоштовні: `tf` здебільшого < 257 і береться з кешу малих чисел, а
  `doc_id` — один і той самий об'єкт `int` для всіх термів документа.)
* **`slots=True`**: немає `__dict__`, три поля лежать слотами прямо в об'єкті: 16 Б заголовок
  + 3 × 8 Б слоти + 16 Б службових = 56 Б, плюс 8 Б у списку ≈ **64 Б на постінг** → ~39 МБ.
  Різниця 40 Б × 641 505 = 24.5 МБ — рівно різниця 74.5 − 50.1 у таблиці. Віддаємо:
  не можна додавати нові атрибути на льоту, немає `__dict__`/`vars()`, складніше з
  множинним наслідуванням.
* **`array('I')`**: жодних об'єктів — 4 Б на `doc_id` і 4 Б на `tf` підряд у C-буфері
  ≈ **8 Б на постінг** (плюс запас на ріст масиву) → ~5 МБ. Тобто N ≈ 64 / 8 = 8 на самих
  постінгах; у таблиці різниця менша (×2.2), бо спільні ~15 МБ словника й метаданих
  однакові в усіх рядках. Тому ж і pickle найменший (сирі байти), і завантаження миттєве
  (один `memcpy` на масив).

Несподіванка в стовпці *Load time*: slotted-версія завантажується **повільніше**, ніж plain.
Для `frozen=True, slots=True` `dataclasses` генерує `__getstate__`/`__setstate__` на Python,
і pickle викликає їх для кожного з 641 тис. об'єктів; для plain-класу стан — це `__dict__`,
який відновлюється на C. З тієї ж причини `.json` (явне `Posting(...)` у comprehension)
вантажиться швидше за `.pkl`. Позиції коштують ×3.3 пам'яті при збірці й ×3.8 розміру
`.bin` — кожна позиція це ще 4 Б у масиві або 28-байтовий `int` у кортежі в пам'яті.

### Merge vs set (`bench/lab02_merge_vs_set.py`, медіана, мкс на операцію)

| Pair | df | Op | merge (µs) | set (µs) | faster |
|---|---|---|---|---|---|
| 2 most common: `the`, `a` | 2944, 2770 | AND | 314.7 | 116.0 | set ×2.7 |
| 2 most common: `the`, `a` | 2944, 2770 | OR | 326.8 | 130.0 | set ×2.5 |
| 2 rarest: `headerset`, `typeconversiondict` | 2, 2 | AND | 0.3 | 0.3 | merge ×1.3 |
| 2 rarest: `headerset`, `typeconversiondict` | 2, 2 | OR | 0.3 | 0.3 | merge ×1.0 |
| common + rare: `the`, `headerset` | 2944, 2 | AND | 267.7 | 25.6 | set ×10.5 |
| common + rare: `the`, `headerset` | 2944, 2 | OR | 294.1 | 55.2 | set ×5.3 |

Асимптотично обидва варіанти O(n + m): merge — один прохід двома вказівниками, set — побудова
хеш-таблиць O(n + m) + перетин O(min(n, m)) + `sorted` результату. Але merge виконує цикл
**байткодом Python** (~50 нс на крок), а `set(a) & set(b)` — у C. Тому на довгих списках
set виграє в 2.5–10 разів, а merge — лише на крихітних списках, де ціна створення двох
множин більша за саму роботу. На парі «частий + рідкісний» merge особливо поганий: він
усе одно доходить до кінця довгого списку. Для такого випадку правильна відповідь —
не set, а «galloping»/бінарний пошук (`bisect`) рідкісних doc_id у довгому списку:
O(m log n). У лабі 8 це питання зникає — постінги стануть масивами NumPy.

---

## Лаба 3 — рейтинг і модель об'єктів: dunder-методи, протоколи, декоратори

```bash
python -m findex.index data/pydocs --out index.bin --positions
python -m findex.search index.bin 'python AND (async OR await) NOT java "event loop"'
python -m findex.search index.bin '"event loop" (asyncio OR trio) NOT deprecated' --scorer tfidf -v
```

```txt
16 documents match '"event loop" (asyncio OR trio) NOT deprecated'; top 3 by bm25:
 1.  33.00  anyio._core._eventloop
      …name of the asynchronous **event loop** implementation – currently either **asyncio** or **trio** …
 2.  26.16  asyncio.runners
      asyncio.runners class Runner A context manager that controls **event loop** life cycle.…
 3.  22.95  asyncio.events
      **asyncio**.events **Event loop** and **event loop** policy. class Handle Object returned by…
```

* **`Index`** (`index.py`) успадковує `collections.abc.Mapping[str, list[Posting]]`:
  `len(ix)`, `"term" in ix`, `ix["term"]` (KeyError, якщо нема), `for t in ix`, `repr(ix)` →
  `Index(docs=3,064, terms=46,560, positions=True)`; `num_docs`, `avg_doc_length`
  (`@cached_property`), `doc_length()`, `df()`. `__hash__`/`__eq__` — за ідентичністю
  (індекс — ресурс, а не значення), тож його можна передавати в `lru_cache`.
* **`open_index(path)`** (`store.py`) — `@contextmanager`: до `yield` — завантаження, у
  `finally` — `close()` і очищення кешу запитів, тому ресурси звільняються й при винятку
  (є тест, що кидає `RuntimeError` всередині `with`).
* **`Scorer`** — `typing.Protocol` з методом `score(term, posting, index) -> float`;
  `TfIdf` і `BM25(k1=1.5, b=0.75)` — frozen dataclass-и без спільного предка.
  `search(index, query, scorer=BM25(), k=10)` рахує бали лише для документів, що пройшли
  булевий фільтр, і бере top-k через `heapq.nlargest`. Результат — `SearchResult` з
  `order=True`: перше поле — прихований `sort_key = (-score, doc_id)`, тож `sorted(results)`
  дає найкращі першими.
* **Парсер** (`query.py`) — рекурсивний спуск, одне правило граматики = один метод:
  `or_expr → and_expr ("OR" and_expr)*`, `and_expr → not_expr (["AND"] not_expr)*`,
  `not_expr → "NOT" not_expr | atom`, `atom → ( … ) | "фраза" | слово`. Вузли `Term`,
  `Phrase`, `And`, `Or`, `Not` — frozen dataclass-и з `evaluate(index)`, перевантажують
  `&`, `|`, `~`. `a NOT b` рахується як різниця множин, без побудови «усіх документів».
  Ідентифікатор `read_csv` стає фразою `"read csv"`. Фрази перевіряються за позиціями
  (індекс з `--positions`); без позицій — попередження в лог і AND. Тести порівнюють
  **дерева**: `parse("a OR b c") == Or(Term("a"), And(Term("b"), Term("c")))`.
* **`@timed`** (`utils.py`, з `functools.wraps`) стоїть на `build_index`, `search`, `load`, `save`.
  **`@lru_cache(maxsize=256)`** — на `ranked_ids(index, query, scorer, k)`, тобто шляху
  «запит → (doc_id, бал)». Повторний запит у лозі (`--repeat 2 -v`):

```txt
14:21:10,071 findex.timing: load took 728.36 ms
14:21:10,074 findex.timing: search took 2.71 ms
14:21:10,075 findex.ranking: cache hit for 'parse OR command OR line OR arguments' (CacheInfo(hits=1, misses=1, maxsize=256, currsize=1))
14:21:10,075 findex.timing: search took 0.05 ms
```

  Перший виклик 2.71 мс, повторний — 0.05 мс (кеш-хіт, лише створення `SearchResult`).
* **Снипети**: вікно ±80 символів навколо входження з найбільшою кількістю *різних*
  термів запиту; регулярка корпусу проганяється по оригінальному тексту, а порівнюються
  нормалізовані токени, тож регістр і наголоси в снипеті зберігаються. Підсвітка — ANSI у
  терміналі (у лабі 4 — `rich`, у лабі 7 — `<mark>`).
* Зміна з лаби 2: CLI тепер показує **пік RSS** (`getrusage`), а не `tracemalloc` —
  трасування алокацій сповільнювало завантаження індексу в 10 разів (7.3 с → 0.73 с).

### Три sanity-check-и ранжування на корпусі (`bench/lab03_sanity.py`)

**1. Рідкісний терм вище частого.** Запит `the OR dijkstra`: df(the) = 2 944,
df(dijkstra) = 7. Усі top-5 містять `dijkstra` (networkx.algorithms.shortest_paths.generic —
13.61, …weighted — 13.14, …); найкращий бал документа лише з `the` — 0.10. IDF «the» майже
нуль: він є в 96 % документів.

**2. BM25 насичується.** Терм `coroutine` (df = 30) у документі середньої довжини
(dl = 1022 ≈ avgdl):

| tf | BM25 | приріст від цього повторення | TF-IDF (1+ln tf) | сирий tf × idf |
|---|---|---|---|---|
| 1 | 4.612 | +4.612 | 4.626 | 4.61 |
| 2 | 6.588 | +1.976 | 7.833 | 9.22 |
| 3 | 7.685 | +1.097 | 9.709 | 13.83 |
| 5 | 8.867 | +0.483 | 12.072 | 23.05 |
| 10 | 10.023 | +0.143 | 15.279 | 46.10 |
| 19 | 10.682 | +0.043 | 18.248 | 87.59 |
| 20 | 10.722 | **+0.039** | 18.485 | 92.20 |

20-те повторення додає 0.039 (0.37 % балу); стеля — `idf × (k1+1)` = 11.53. TF-IDF з
логарифмом теж сповільнюється, але без стелі.

**3. Короткий документ з одним входженням вище довгого.** Терм `deprecated`, tf = 1 в обох:
`starlette.exceptions` (dl = 53) — BM25 **4.855**; `pandas.core.groupby.generic`
(dl = 10 855) — BM25 **0.523**. У TF-IDF без нормалізації довжини обидва мають 2.786 —
саме цю ваду BM25 виправляє параметром `b`.

### precision@5: TF-IDF vs BM25 (`eval/evaluate.py`, `eval/queries.json`)

10 запитів, для кожного я заздалегідь (до запуску) виписала, які модулі мають бути в
топ-5. Слова запиту з'єднуються через `OR` (ранжований bag-of-words; AND занадто строгий
для оцінки).

| # | Query | P@5 bm25 | P@5 tfidf |
|---|---|---|---|
| 1 | parse command line arguments | 0.6 | 0.6 |
| 2 | read csv file | 0.4 | 0.2 |
| 3 | event loop coroutine | 1.0 | 1.0 |
| 4 | http request headers | 1.0 | 0.8 |
| 5 | json encode decode | 0.2 | 0.4 |
| 6 | regular expression pattern match | 0.4 | 0.4 |
| 7 | sparse matrix | 0.8 | 0.2 |
| 8 | shortest path graph | 0.6 | 0.8 |
| 9 | fast fourier transform | 1.0 | 0.8 |
| 10 | compress file archive | 0.6 | 0.6 |
| | **mean** | **0.66** | **0.58** |

BM25 у середньому кращий (0.66 vs 0.58), найпомітніше на `sparse matrix` (0.8 vs 0.2):
TF-IDF без нормалізації довжини витягує величезні модулі sklearn, де «sparse» і «matrix»
згадуються сотні разів між іншим, а BM25 віддає перевагу коротким модулям `scipy.sparse.*`.
TF-IDF виграв на `json encode decode` і `shortest path graph`. Частина «промахів» спірна —
`setuptools._distutils.archive_util` для «compress file archive» насправді релевантний, але
мітки я не змінювала після перегляду результатів. Вибірка маленька й шумна — важлива сама
звичка вимірювати ранжування.

---

## Лаба 4 — типи, тести, пакування і CLI

### Встановлення

```bash
uv sync                                   # залежності + dev-група (з uv.lock)
uv tool install .                         # кладе команду findex у PATH
# або з релізу:
uv tool install https://github.com/8583009-glitch/findex/releases/download/v0.4.0/findex-0.4.0-py3-none-any.whl
findex --help
```

### Команди

```bash
findex index data/pydocs --out index.bin --positions      # rich-прогрес у stderr
findex search index.bin '"event loop" asyncio' --k 5      # rich-таблиця зі снипетами
findex search index.bin 'sparse matrix' --json | jq -r .title   # JSON lines у stdout
findex stats index.bin --top 20
findex -v  search …      # INFO-логи (таймінги, кеш) у stderr
findex -vv search …      # DEBUG
```

Очікувані помилки — один рядок у stderr і ненульовий код, без стека викликів:

```txt
$ findex search nope.bin x          ->  error: index file not found: nope.bin (build it with `findex index`)   [exit 2]
$ findex search index.bin "(a OR"   ->  error: bad query: query ends where a term was expected               [exit 2]
```

### Типи

* `pyright` у режимі **strict** (`[tool.pyright] typeCheckingMode = "strict"`): **0 errors**.
* `Scorer` — `typing.Protocol`; `BM25` і `TfIdf` його задовольняють без наслідування.
* Генератори: `iter_documents -> Iterator[Document]`, `tokenize -> Iterator[str]`,
  `build_index(docs: Iterable[Document])` — *приймаємо* найширше (`Iterable`), *повертаємо*
  найточніше (`Iterator`).
* `Literal["bm25", "tfidf"]`, `Literal["merge", "set"]` — для назв скорерів і рушіїв; typer
  сам перетворює `Literal` на варіанти CLI з перевіркою.
* PEP 695: `def timed[**P, R](fn: Callable[P, R]) -> Callable[P, R]` і
  `def measure[**P, R](...)` — декоратор зберігає сигнатуру обгорнутої функції для pyright.
* Жодного `# type: ignore` у `src/` не лишилось: замість них `BinHeader(TypedDict)` + один
  `cast` для JSON-заголовка, фабрика постінгів `Callable[[int, int, tuple[int, ...]], Posting]`
  і `windll: Any = getattr(ctypes, "windll")` з коментарем (атрибут існує лише на Windows).

### Тести: 86 (pytest + Hypothesis)

```bash
uv run pytest                 # усі
uv run pytest -m "not slow"   # без повільних (так у CI)
uv run pytest --cov           # з покриттям
```

| Файл | Що перевіряє |
|---|---|
| `conftest.py` | фікстури: мініатюрний корпус на диску (8 файлів, включно з кирилицею) і session-індекс |
| `test_tokenize.py` | `parametrize` на 17 випадків: регістр, `casefold`, NFC, кирилиця, CJK, апострофи, дефіси, цифри |
| `test_corpus.py` | директорія, JSONL, JSONL.gz, битий UTF-8 → лог, лінивість, eager == lazy |
| `test_index.py` | постінги відсортовані й хешовані, позиції, Boolean merge/set, round-trip трьох форматів |
| `test_query.py` | парсер — **порівняння дерев**, `&`/`|`/`~`, синтаксичні помилки |
| `test_ranking.py` | dunder-и `Index`, три sanity-check-и лаби 3 як тести, `open_index` при винятку, кеш, снипети |
| `test_properties.py` | **4 властивості Hypothesis**: `load(save(ix))` == `ix` для всіх форматів; постінги завжди відсортовані, унікальні, `tf` збігається з підрахунком; merge == операції над `set`; `tokenize` ідемпотентний |
| `test_cli.py` | `typer.testing.CliRunner`: index → search (таблиця і `--json`) → stats, коди виходу, stderr vs stdout, `--version` |
| `test_real_corpus.py` | `@pytest.mark.slow` (~10 с): ранжування на справжньому корпусі; пропускається без `data/` |

**Покриття: 83 %** (рядки + гілки, `pytest --cov`). Свідомо не покрито:

* `search.py` main, `stats.py` main, `index.py` main (68–73 %) — argparse-команди лаб 1–2
  (`python -m findex.search`), які лишила для відтворюваності старих вимірювань; їхня логіка
  (`boolean_search`, `lazy_stats`, `build_index`) покрита, а інтерфейс тепер `findex`;
* `utils._peak_rss_windows` — гілка лише для Windows (CI на Linux);
* `__main__.py` (3 рядки, `python -m findex`).

### Пакування й реліз

* `pyproject.toml` (PEP 621): метадані, залежності `typer`, `rich`; dev-група `ruff`, `pyright`,
  `pytest`, `pytest-cov`, `hypothesis`; `[project.scripts] findex = "findex.cli:app"`.
* `uv build` → `dist/findex-0.4.0-py3-none-any.whl`. Перевірено в **чистому** оточенні
  (`include-system-site-packages = false`): `uv tool install dist/findex-0.4.0-py3-none-any.whl`
  → `findex --version` → `findex 0.4.0`. При встановленні `[project.scripts]` створює файл
  `bin/findex` (на Windows — `Scripts\findex.exe`): маленький скрипт із shebang на Python
  оточення, який робить `from findex.cli import app; sys.exit(app())`.
* Логування: усі діагностичні повідомлення — через `logging` (`log.info("%s took %.2f ms", …)`),
  налаштовується **один раз** у `cli.main` (`RichHandler` у stderr), рівень з `-v/-vv`.
  `print` лишився тільки для *результатів* у старих argparse-командах.
* CI (`.github/workflows/ci.yml`): `uv sync --locked`, `ruff check`, `ruff format --check`,
  `pyright`, `pytest`. `release.yml`: на тег `v*` збирає wheel, ставить його через
  `uv tool install`, запускає `findex --help` і прикріплює wheel до GitHub Release.

---

## Лаба 5 — конкурентність і GIL: потоки, процеси, паралельна індексація

```bash
findex index data/pydocs --out index.bin                                  # processes x cpu_count
findex index data/pydocs --out index.bin --executor threads --workers 4
findex index data/pydocs --out index.bin --executor serial
```

* `build_index` розділено на `build_partial(Chunk) -> PartialIndex` (функція рівня модуля,
  приймає **шляхи** й діапазон doc_id, повертає компактні `array('I')`) і
  `merge(partials) -> Index` (шматки впорядковані за `start`, тож злиття = конкатенація).
  doc_id роздаються наперед: шматок *i* володіє `[start_i, start_i + len_i)`.
* `merge([build_partial(усі шляхи)])` дає **байт-ідентичний** `.bin`, що й `build_index`
  лаби 4, і так само для `threads`/`processes` — тести `tests/test_parallel.py`
  (порівнюються байти збережених файлів).
* Процеси запускаються через `multiprocessing.get_context("spawn")` (єдиний метод на
  Windows/macOS). Виняток у воркері → `future.result()` піднімає його в батька з віддаленим
  стеком у `__cause__`, решта шматків скасовується (`cancel_futures=True`), без зависання.
* Під час `merge` (і `load`) вимкнено циклічний GC (`utils.no_gc`): 641 тис. нових об'єктів
  без нього запускали збирача сотні разів; merge 0.43 → 0.27 с.

### Бенчмарк (`bench/lab05_parallel.py`, графік — `bench/lab05_plot.py`)

**Методика.** Повний корпус (3 064 документи, 20.6 МБ), кожна клітинка — **медіана з 3
запусків**, кожен запуск в окремому свіжому процесі (`bench/lab05_run.py`), щоб пік RSS не
накопичувався між запусками. Wall — `perf_counter`; CPU — `os.times()` (user + sys свого
процесу + завершених дочірніх); Peak RSS — `getrusage(RUSAGE_SELF).ru_maxrss` батька;
Merge — окремо виміряний час `merge`. Прискорення — відносно `serial` тієї самої збірки
Python. **Машина:** Intel Xeon @ 2.10 GHz, **2 ядра** (`os.cpu_count() = 2`, тому рядок
«workers = cpu_count» збігається з 2), 7 GB RAM, Linux; CPython 3.13.18 і 3.13.14t
(`sys._is_gil_enabled() == False`; архів python-build-standalone — той самий, який ставить `uv python install 3.13t`).

| Executor | Python | Workers | Wall (s, median) | CPU (s) | Peak RSS (parent) | Merge (s) | Speedup |
|---|---|---|---|---|---|---|---|
| serial | 3.13 | 1 | 2.06 | 2.05 | 119 MiB | 0.27 | 1.00× |
| threads | 3.13 | 1 | 2.29 | 2.26 | 124 MiB | 0.31 | 0.90× |
| threads | 3.13 | 2 | 2.39 | 2.41 | 132 MiB | 0.33 | 0.86× |
| threads | 3.13 | 4 | 2.44 | 2.43 | 142 MiB | 0.35 | 0.84× |
| threads | 3.13 | 8 | 2.73 | 2.78 | 155 MiB | 0.41 | 0.76× |
| processes | 3.13 | 1 | 2.50 | 2.53 | 149 MiB | 0.30 | 0.83× |
| processes | 3.13 | 2 | **1.66** | 2.81 | 143 MiB | 0.33 | **1.24×** |
| processes | 3.13 | 4 | 1.79 | 3.07 | 149 MiB | 0.35 | 1.15× |
| processes | 3.13 | 8 | 2.20 | 3.71 | 152 MiB | 0.53 | 0.94× |
| serial | 3.13t | 1 | 2.12 | 2.11 | 132 MiB | 0.27 | 1.00× |
| threads | 3.13t | 1 | 2.39 | 2.34 | 136 MiB | 0.30 | 0.89× |
| threads | 3.13t | 2 | **1.75** | 2.94 | 143 MiB | 0.33 | **1.21×** |
| threads | 3.13t | 4 | 1.94 | 3.25 | 153 MiB | 0.33 | 1.09× |
| threads | 3.13t | 8 | 1.90 | 3.19 | 177 MiB | 0.35 | 1.12× |

![Speedup vs workers](docs/lab05_speedup.png)

Повне пояснення — **[docs/GIL.md](docs/GIL.md)**: чому потоки під GIL лише сповільнили
(0.76–0.90×, CPU ≈ wall), чому процеси дали 1.24× і що коштували (CPU 2.81 с замість 2.05:
`spawn` + pickle; RSS), закон Амдала на часі merge (f ≈ 0.13 → стеля 1.77× на 2 ядрах),
що змінилося на 3.13t (потоки — 1.21×) і **гонка зі спільним `Counter`**, яку 3.13t
відкрив (9–12 тис. втрачених оновлень; виправлення — `Lock` або без спільного стану).
`--executor processes` — новий типовий режим.

### Контрольний дослід: I/O-bound (`bench/lab05_io.py`)

100 HTTP-запитів до локального сервера з затримкою 50 мс на відповідь, звичайна збірка з GIL:

| Threads | Wall (s, median of 3) | URLs/s | Speedup |
|---|---|---|---|
| 1 | 5.18 | 19 | 1.0× |
| 2 | 2.60 | 39 | 2.0× |
| 4 | 1.30 | 77 | 4.0× |
| 8 | 0.68 | 148 | 7.6× |
| 16 | 0.37 | 273 | 14.1× |
| 32 | 0.21 | 475 | 24.6× |

Поки потік чекає на сокеті, GIL відпущено — тут потоки масштабуються (а 32 потоки на 2
ядрах — 24.6×, бо ядра майже не зайняті).

---

## Лаба 6 — асинхронний краулер: asyncio

```bash
python scripts/mirror_site.py data/pydocs --port 8765 --latency 0.1     # у іншому терміналі
findex crawl http://127.0.0.1:8765/ --max-pages 300 --concurrency 20 --per-host 20 \
       --out data/crawl.jsonl --log crawl.log            # живі лічильники rich у stderr
findex index data/crawl.jsonl --out crawl.bin            # індексація — вже поза циклом подій
findex search crawl.bin 'centrality'
```

### Звідки дозвіл

Краулер ходить лише на **моє власне локальне дзеркало** (`scripts/mirror_site.py`,
`127.0.0.1`): це HTML-версія того самого корпусу документації — головна сторінка → сторінки
пакетів → сторінки модулів із посиланнями на сусідні модулі. Дозвіл не потрібен нікому, крім
мене, а `robots.txt` дзеркала (`Disallow: /private/`) краулер усе одно виконує. Щоб це було
схоже на справжню мережу, дзеркало: затримує кожну відповідь на 100 мс ± 30 %; на **перший**
запит деяких сторінок відповідає `503`, `429` з `Retry-After: 1` або «зависає» на 4 с (більше
за таймаут краулера); має петлю редиректів `/loop/a ↔ /loop/b` і мертві посилання (404).
Для справжнього сайту: `--allow` обмежує домени, `--delay` задає мінімальну паузу між
запитами до хоста, `Crawl-delay` з robots.txt враховується автоматично. User-Agent чесний:
`findex-crawler/0.6 (student search-engine project by Nika Voronova; +https://github.com/8583009-glitch/findex)`.

### Як влаштовано

* **`fetch`** (`crawler/fetch.py`): `async with asyncio.timeout(...)` на кожну спробу; статус,
  байти, час, кількість спроб у `FetchResult`. Повтор — лише для 429, 5xx, таймаутів і
  мережевих помилок, **щонайбільше 3 рази**, з exponential backoff + «full jitter»
  (`random() × base × 2^(n−1)`); `Retry-After` (секунди або HTTP-дата) має пріоритет над нашим
  backoff. Інші 4xx — без повтору; петля редиректів (`TooManyRedirects`) — одразу помилка.
  `CancelledError` не ловиться (це `BaseException` саме для того, щоб `except Exception` її не
  проковтнув).
* **`RobotsCache`** (`crawler/robots.py`): один `RobotFileParser` на хост; одночасні перші
  запити до хоста чекають *один* спільний `Task`, тож robots.txt качається рівно раз.
  2xx → правила файлу, 4xx → дозволено все, 5xx/мережа → заборонено все.
* **`crawl`** (`crawler/crawl.py`) — **асинхронний генератор** `AsyncIterator[Page]`: черга
  адрес `asyncio.Queue`, `concurrency` воркерів у `TaskGroup`, глобальний `Semaphore` на всі
  запити + `Semaphore` і мінімальна пауза **на кожен хост**. Адреси канонізуються (схема й хост
  у нижньому регістрі, без `#фрагмента`, без порту за замовчуванням і кінцевого `/`,
  відсортований query), множина `seen` гарантує, що жодна адреса не завантажується двічі.
  Бюджет сторінок — `Semaphore(max_pages)`: воркер «бронює» сторінку *до* запиту й повертає
  бронь, якщо відповідь не стала сторінкою, тож навіть 20 запитів у польоті не перевищать
  `max_pages`. На бюджеті всі воркери скасовуються, генератор віддає останні сторінки,
  клієнт закривається в `finally`. Посилання й текст — через `html.parser` зі stdlib.
* **`findex crawl`** пише **JSON-рядок на сторінку одразу при надходженні** (у пам'яті нічого не
  накопичується); `iter_documents` з лаби 1 читає цей файл, `findex index` індексує вже після
  завершення циклу подій. `rich.Live` показує: зібрано сторінок, сторінок/с, запитів у польоті,
  помилок, глибину черги, пропущено robots.txt. `crawl.log` — статус кожного URL + кожен повтор.
* Тести (`tests/test_crawler.py`, 24 шт.) — через `httpx.MockTransport`, без мережі й без сну
  (sleep і генератор випадкових чисел інжектуються): backoff 0.5 → 1.0 с, `Retry-After: 7`,
  здатися після 3 повторів, без повтору на 400/403/404/410, таймаут → повтор, петля
  редиректів, канонізація (7 випадків), ціла mock-сторінка: жодного дубля, robots.txt рівно раз,
  `/private/` і чужий домен не чіпаються, `max_pages` точно дотримано при concurrency 1/3/10.
* **Блокувань немає:** прогін 300 сторінок з `--debug` (`asyncio.run(..., debug=True)`, поріг
  повільного колбеку 100 мс) — **0** попереджень «Executing … took …».

### Бенчмарк (`bench/lab06_crawl.py`): той самий seed, `max_pages = 300`

Для кожного рядка — свіже дзеркало (ті самі збої) і окремий процес `findex crawl`; таймаут
спроби 3 с.

| Concurrency | Per-host | Pages | Wall (s) | Pages/s | Errors | Retries | Peak RSS |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 300 | 55.9 | 5.4 | 8 | 13 | 51.0 MiB |
| 5 | 5 | 300 | 12.7 | 23.6 | 8 | 13 | 51.4 MiB |
| 20 | 20 | 300 | 5.9 | 51.2 | 2 | 33 | 52.2 MiB |
| 20 | 2 | 300 | 27.9 | 10.8 | 8 | 13 | 51.0 MiB |

**Чому 20 одночасних запитів в одному потоці швидші за підхід лаби 5.** Краулер майже весь час
*чекає*: 100 мс мережі на кожну сторінку проти ~1–2 мс CPU (розбір HTML). Коли корутина
доходить до `await` на сокеті, цикл подій ставить її на паузу й запускає іншу, а сокети
відстежує `epoll`; GIL тут не заважає, бо в кожен момент Python-код виконує лише одна
корутина, і їй цього досить. Звідси майже лінійне прискорення: 5.4 → 23.6 → 51.2 стор./с
(×9.5 при 20). У лабі 5 робота була обчислювальною — там не було чого «перекривати», а
потоки лише сперечалися за GIL. І в порівнянні з потоками корутина коштує кілобайти, а не
мегабайти стеку, і перемикається без ОС: пік RSS однаковий (~51 МіБ) для 1 і 20 запитів.

**Ціна ліміту на хост.** Рядок `20 / 2`: глобально дозволено 20 запитів, але на один хост лише 2
— і швидкість падає до 10.8 стор./с, майже як concurrency 2. Для дзеркала, яке я сама підняла,
можна дозволити 20 (рядок `20 / 20`), але для чужого сайту ліміт залишається: 20 паралельних
з'єднань від одного клієнта — це вже навантажувальний тест чужого сервера. Тому за
замовчуванням `--per-host 2`; глобальна межа потрібна окремо — для кількох хостів одночасно
вона обмежує *наші* ресурси (сокети, пам'ять), а хостова — навантаження на *кожен* сервер.

**Де цикл зупинився б.** Якби кожну сторінку одразу токенізувати й додавати в індекс
всередині корутини (~2–5 мс CPU на сторінку, а на великих — десятки мс), цикл стояв би на
цих викликах: жоден інший сокет не обслуговується, таймаути інших запитів «тікають», а
`debug=True` показав би `Executing <Task …> took 0.150 seconds`. Тому індексація — окремий крок
після краулу, а якби CPU-робота була потрібна під час краулу — `loop.run_in_executor` з
`ProcessPoolExecutor` (лаба 5) або черга до окремого процесу.

Кількість помилок і повторів між рядками різна, бо від concurrency залежить порядок обходу,
а отже, *які* 300 сторінок потрапили в бюджет (і скільки з них мали збій на першій спробі).

### Оброблений збій: таймаут і 429 (`crawl.log`)

Сторінка `docx.oxml.simpletypes` на першому запиті «зависає» на 4 с; через 3 с `asyncio.timeout`
обриває спробу, після jitter-паузи повтор успішний:

```txt
12:44:12,850 INFO    retry 1/3 for http://127.0.0.1:8766/mod/docx.oxml.simpletypes.html in 0.19s (timeout after 3s)
12:44:13,155 INFO    200      2580 B    3308 ms attempts=2 http://127.0.0.1:8766/mod/docx.oxml.simpletypes.html
```

`429` з `Retry-After: 1` — пауза рівно 1 с замість власного backoff, потім 200:

```txt
12:44:14,351 INFO    retry 1/3 for http://127.0.0.1:8766/mod/networkx.algorithms.assortativity.pairs.html in 1.00s (HTTP 429)
```

Петля редиректів не повторюється — це не тимчасовий збій:

```txt
12:44:14,429 INFO    redirect loop (too many redirects)    0 B   641 ms attempts=1 http://127.0.0.1:8766/loop/a
```

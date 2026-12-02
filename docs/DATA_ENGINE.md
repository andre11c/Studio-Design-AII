# Teny Data Engine 0.1

Локальная подготовка корпуса для будущего собственного BPE-токенизатора Teny.
Пакет не обучает модель, не вызывает сеть и не меняет веб-интерфейс.

Запуск из корня репозитория:

```text
python -m data_engine --root . ingest --input material.txt --sidecar material.json
python -m data_engine --root . export
python -m data_engine --root . stats
```

Проверки:

```text
python -m unittest discover -s tests -t . -v
```

## Что делает конвейер

1. Сохраняет исходные байты в `datasets/raw/blobs/<sha256>` один раз.
2. Сохраняет sidecar рядом, в `datasets/raw/sidecars/<sha256>.json`, тоже без перезаписи.
3. Проверяет UTF-8, отсутствие NUL, лицензию, язык, длину и схему.
4. Нормализует текст и считает SHA-256. Повтор того же текста не создаёт второй документ.
5. Считает SimHash. Ширина и порог Хэмминга читаются из `configs/data_engine.yaml` (64 бита и 3).
6. Назначает Train или Validation всему кластеру сразу. Кластер — это близкие дубликаты одного языка и документы одной `source.group`, включая цепочку связей.
7. Пишет экспорт `datasets/processed/tokenizer/train.jsonl` только из Train.

Отказ не удаляет уже сохранённые байты. Причина попадает в `datasets/processed/quarantine.jsonl` без текста документа. Журнал `logs/data_engine.log` пишет идентификаторы и хеши.

## Sidecar

```json
{
  "language": "ru",
  "domain": "typography",
  "source": {
    "title": "Название",
    "origin": "manual",
    "collected_at": "2026-12-02",
    "group": "устойчивый-код-группы"
  },
  "license": {"spdx": "CC-BY-4.0", "note": ""}
}
```

`origin` может быть только `manual`. `domain` — один из кодов: `graphic_design`, `branding`, `typography`, `color_science`, `ux_ui`, `web_design`, `editorial`, `packaging`, `motion`, `design_3d`, `product_design`, `design_history`, `design_theory`. Язык — `ru` или `en`.

`source.group` обязателен. Все материалы одной группы остаются в одном split. Новые документы группы наследуют уже назначенный split.

## Лицензии

В корпус входят только:

- `CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0` для текстов.
- `MIT` и `Apache-2.0` только если материал действительно распространяется под этой лицензией и по назначению является программой или документацией к программе. В sidecar нужны `material_kind` со значением `software` или `software_documentation` и `distribution_attested: true`.
- `project-studio-design-internal` — отдельная внутренняя лицензия Project Studio Design. Она применяется только к оригинальному тексту, созданному Project Studio Design для Teny. Допустимое использование — локальная подготовка данных, обучение и оценка Teny внутри проекта. Идентификатор не разрешает распространять текст вне проекта, не является открытой лицензией и не покрывает чужие материалы. В sidecar обязательны `holder` со значением `Project Studio Design`, `original_work: true` и `conditions_accepted: true`.

Пустая лицензия, `unknown` и любая другая пометка уходят в карантин. Автоматического скачивания нет.

## Сплит и токены

Доля Validation — 10 процентов. Ключ нового кластера — наименьший `doc_id`. Назначение записывается в `datasets/processed/splits/assignments.jsonl` и больше не переписывается. Если новый документ связывает уже существующие Train и Validation, он в корпус не входит.

`bpe_token_count` в документе и `bpe_tokens` в отчёте равны `null`. Сейчас считаются символы, слова и pretokens методом `unicode_words_v1`. Число токенов BPE появится только после обучения собственного токенизатора на Train.

## Ограничения версии

Исправление уже принятых метаданных отдельным журналом поправок не реализовано: другой sidecar для тех же байтов даёт конфликт и не затирает старый файл. Блокировка рассчитана на один локальный процесс. Порог длины по умолчанию — 200 символов после очистки.

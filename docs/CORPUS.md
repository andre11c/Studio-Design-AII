# Наполнение корпуса Teny

Оператор добавляет тексты вручную через Data Engine. Команды ниже не скачивают материалы и не запускают обучение. `ready_for_review` означает только размер и отсутствие найденных нарушений. Pretraining остаётся отдельным решением.

Пороги не изменились: 1000 документов и 1 000 000 символов в Train, которые можно передать в обучение. Документ без подтверждённого происхождения или без условий лицензии в этот набор не входит.

## Что можно добавлять

- Обычный текст в UTF-8 без байта NUL. PDF, HTML и DOCX конвейер не читает.
- Язык `ru` или `en`. Письменность должна совпадать с заявленным языком: доля букв не ниже 0,6.
- После нормализации не короче 200 символов.
- Лицензия из уже разрешённого списка. Новые лицензии сами не добавляются.
- Один источник или одно произведение — одна `source.group`. Так Train и Validation не разъедутся, а Test Holdout нельзя назначить только одной главе, оставив остальные в обучении.

`origin` может быть только `manual`. Это значит, что файл передал человек с локального диска. Это не подтверждение авторства и не замена поля `provenance`. Значение `provenance: manual` отклоняется.

Происхождение задаётся отдельно:

- `project_original` — текст создан Project Studio Design. Для внутренней лицензии это обязательное значение. Правообладатель — `Project Studio Design`.
- `external_manual` — человек вручную получил внешний материал и записал, откуда он взят. Нужна `source.reference`.
- Поле отсутствует или заполнено иначе — происхождение неизвестно. Файл может сохраниться, но в BPE и pretraining не попадёт.

Автоматический приём скачанных материалов по-прежнему запрещён.

## Лицензия

SPDX сам по себе не разрешает обучение.

| SPDX | Что ещё нужно для обучения |
| --- | --- |
| `CC0-1.0` | Происхождение. Для внешнего текста — ссылка или описание источника. Для своего текста — правообладатель Project Studio Design. |
| `CC-BY-4.0`, `CC-BY-SA-4.0` | Автор или правообладатель, URL лицензии, текст атрибуции, источник, дата получения, происхождение. |
| `MIT`, `Apache-2.0` | Только `software` или `software_documentation`, `distribution_attested: true`, автор, источник, происхождение. Обычный текст под этими лицензиями не принимается. |
| `project-studio-design-internal` | Только свой оригинал: `holder` = `Project Studio Design`, `original_work: true`, `conditions_accepted: true`, `provenance: project_original`. |

Неподтверждённые условия оставляют документ вне обучающей выборки. Исходные байты не удаляются.

## Тема

Тему оператор пишет в `domain`. Из текста она не выводится. `technology` и `programming` — общие тексты, не дизайн.

Общие коды: `general`, `popular_science`, `technical_documentation`, `programming`, `technology`.

Дизайнерские коды: `graphic_design`, `branding`, `typography`, `color_science`, `composition`, `ux_ui`, `web_design`, `packaging`, `advertising`, `editorial`, `motion`, `design_3d`, `product_design`, `design_history`, `design_theory`.

После приёма тему можно подтвердить. Это не меняет текст и split:

```text
python -m data_engine --root . topics confirm --doc-id sha256:...
```

## Шаблоны sidecar

Общий текст:

```json
{
  "language": "ru",
  "domain": "general",
  "source": {
    "title": "Название произведения",
    "author": "Автор",
    "origin": "manual",
    "provenance": "external_manual",
    "reference": "Откуда получен текст",
    "collected_at": "2026-12-02",
    "group": "один-код-на-всё-произведение"
  },
  "license": {
    "spdx": "CC-BY-4.0",
    "holder": "Автор",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "attribution": "Автор — «Название», CC BY 4.0"
  }
}
```

Дизайнерский текст:

```json
{
  "language": "ru",
  "domain": "typography",
  "source": {
    "title": "Название произведения",
    "author": "Автор",
    "origin": "manual",
    "provenance": "external_manual",
    "reference": "Откуда получен текст",
    "collected_at": "2026-12-02",
    "group": "один-код-на-всё-произведение"
  },
  "license": {
    "spdx": "CC-BY-SA-4.0",
    "holder": "Автор",
    "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    "attribution": "Автор — «Название», CC BY-SA 4.0"
  }
}
```

Свой текст Project Studio Design использует `provenance: project_original` и лицензию `project-studio-design-internal` либо `CC0-1.0` с правообладателем `Project Studio Design`.

## Порядок действий

1. Проверить лицензию, автора, источник и дату. Если это нельзя подтвердить, файл не импортировать.
2. Выбрать одну группу на произведение. Не дробить одну работу по группам.
3. Импортировать:

```text
python -m data_engine --root . ingest --input material.txt --sidecar material.json
```

4. Прочитать строку результата. `accepted` — документ записан. `duplicate` — тот же текст уже есть, split не менялся. `quarantine` — в корпус не вошёл, причина в `datasets/processed/quarantine.jsonl`, байты сохранены.
5. Подтвердить тему командой `topics confirm`.
6. Test назначать только явно и целиком по группе. Команда откажется, если в той же группе или среди близких текстов есть другой документ:

```text
python -m data_engine --root . holdout add --doc-id sha256:...
```

Сохранённый split при этом не переписывается. Документ из Train сам в Test не переносится.
7. Сверить отчёт:

```text
python -m data_engine --root . report
```

`insufficient` — порог Train не достигнут. `integrity_failed` — есть утечка, дыра в атрибуции или неподтверждённое происхождение. `ready_for_review` — порог достигнут и таких нарушений не найдено. Ни один из статусов не запускает pretraining.

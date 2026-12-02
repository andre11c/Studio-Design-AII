# Установка Teny 0.1.0

Приложение локальное. Регистрация не нужна. Для расчёта контраста и палитр интернет не нужен. Отдельной отправки телеметрии в коде нет.

## Готовые файлы

Сборка от 2026-12-02 на Windows 10 x64:

- `dist\Teny\Teny.exe` — каталог приложения, Python 3.12.10, PyInstaller 6.16.0. Рядом лежит `_internal\python312.dll`.
- `dist\Teny-0.1.0-Setup.exe` — установщик Inno Setup 6.7.3, около 15 МБ.

Эти каталоги не входят в git. Их нужно собирать заново на машине, где есть исходники.

## Установка

1. Запустите `dist\Teny-0.1.0-Setup.exe`.
2. Каталог программы по умолчанию — `{autopf}\Project Studio Design\Teny`. Права администратора не требуются: при обычной учётной записи установщик может выбрать каталог пользователя.
3. Ярлык «Teny» появляется в меню «Пуск». Ярлык на рабочем столе ставится только если отметить эту задачу.
4. Установщик создаёт каталоги данных, если их ещё нет:

   - `%LOCALAPPDATA%\Project Studio Design\Teny\logs`
   - `%LOCALAPPDATA%\Project Studio Design\Teny\storage\checks\records`
   - `%LOCALAPPDATA%\Project Studio Design\Teny\storage\palettes\records`

Проверки, палитры и журнал пишутся туда, а не в каталог установки и не во временную папку Windows.

## Первый запуск

`Teny.exe` — консольное окно. В нём виден адрес `http://127.0.0.1:8000`. Откройте этот адрес в браузере. Закрытие окна останавливает сервер. Если порт 8000 занят, процесс завершается с кодом 1 и текстом «Порт 8000 уже занят. Закройте другой экземпляр Teny и запустите снова.»

Системный Python для запуска не нужен: интерпретатор 3.12 лежит внутри сборки.

## Удаление

Удаление через «Программы и компоненты» или `unins000.exe` убирает программу и ярлык. Каталог `%LOCALAPPDATA%\Project Studio Design\Teny` и файлы в нём остаются. Это проверено тихой установкой в `%LOCALAPPDATA%\TenyInstallTest` и последующим удалением: каталог программы исчез, сохранённая проверка осталась.

## Что проверено и чего не было

На этой же Windows 10 x64 `Teny.exe` и установленная копия запускались с `PATH`, в котором были только `C:\Windows\System32` и `C:\Windows`. `/health` вернул версию `0.1.0` и `model: disabled`. Проверка контраста пережила остановку и новый запуск. Повреждённый соседний файл не скрыл годную запись. Слушающий адрес был `127.0.0.1`.

Отдельная виртуальная машина без когда-либо установленного Python не использовалась. Сборка уже содержит `python312.dll` и библиотеки Visual C++ в `_internal`.

## Запуск из исходников

Нужен Python 3.12 или новее. Разработка этих недель шла и на 3.12.10, и на 3.15.1.

```text
python -m pip install -r requirements.txt
python run_web.py
```

В этом режиме данные лежат в корне репозитория: `storage/checks/`, `storage/palettes/`, `logs/teny.log`. Переменная `TENY_DATA_ROOT` может указать другой абсолютный каталог. `TENY_PORT` меняет порт. `TENY_RELOAD=1` включает автоперезагрузку Uvicorn. По умолчанию она выключена.

Проверки:

```text
python -m unittest discover -s tests -t .
```

Проверка чата без браузера, при уже запущенном `run_web.py`:

```text
python -c "import json,urllib.request; print(json.load(urllib.request.urlopen('http://127.0.0.1:8000/api/teny/status')))"
```

Ожидаемое состояние при текущем корпусе — `model_not_trained`. PyTorch для этого запроса не загружается. Интерпретатор разработки — Python 3.15.1; сборка 0.1.0 по-прежнему на Python 3.12.10 и не содержит torch. `requirements.txt` и `requirements-language.txt` не менялись.

На 2026-12-02 полный набор `python -m unittest discover -s tests -t .` проходит: 120 тестов. Прежние 114 входят в него.

## Повторная сборка

Из корня репозитория, интерпретатор 3.12:

```text
py -3.12 -m venv build\py312
build\py312\Scripts\python.exe -m pip install -r requirements.txt pyinstaller==6.16.0
build\py312\Scripts\python.exe -m PyInstaller packaging\teny.spec --noconfirm --distpath dist --workpath build\pyinstaller
```

Затем компилятор Inno Setup 6:

```text
"%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" packaging\teny.iss
```

Пути в `packaging\teny.spec` считаются от корня репозитория. Спецификация лежит в `packaging\`, поэтому относительный `run_web.py` рядом со спецификацией сборку не находит.

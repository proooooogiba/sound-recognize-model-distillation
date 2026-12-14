# Распознавание хлопка и стука на ESP32

KY-037 передаёт звуковой сигнал, а ESP32 распознаёт хлопок, стук по дереву или другой звук. Результат появляется в USB-консоли как `event=clap`, `event=knock` или `event=other`.

[Отчёт ДЗ1](report.pdf) · [Отчёт ДЗ2](docs/hw2-report.md) · [Обзор проекта](docs/overview.pptx)

## Подключение

Нужны плата **ESP32 DevKit с модулем ESP32-WROOM-32**, датчик **KY-037 (HW-485)**, USB-кабель с передачей данных и три провода. Сверяй контакты по надписям на своих платах.

| KY-037 | ESP32 DevKit |
| --- | --- |
| `+` / `VCC` | `3V3` |
| `G` / `GND` | `GND` |
| `AO` / `A0` | `GPIO34` / `IO34` |
| `DO` / `D0` | Оставь свободным |

![Схема подключения KY-037 к ESP32 и Mac](docs/wiring.svg)

Отключи USB, соедини три провода и подключи плату к Mac. Питай KY-037 от **3,3 В**, чтобы его аналоговый выход оставался в допустимом для входа ESP32 диапазоне.

## Прошивка на Mac

Установи ESP-IDF **5.4.2** один раз. Нужны Git, Python 3.10–3.12, CMake и Ninja. Если пользуешься Homebrew, установи последние два командой `brew install cmake ninja`. Подробности есть в [руководстве Espressif](https://docs.espressif.com/projects/esp-idf/en/v5.4.2/esp32/get-started/macos-setup.html).

```sh
mkdir -p ~/esp
git clone --depth 1 --branch v5.4.2 --recurse-submodules --shallow-submodules \
  https://github.com/espressif/esp-idf.git ~/esp/esp-idf
~/esp/esp-idf/install.sh esp32
```

Подключи ESP32 и запусти из корня проекта:

```sh
source ~/esp/esp-idf/export.sh
idf.py set-target esp32
idf.py build
ls /dev/cu.*
idf.py -p /dev/cu.usbserial-XXXX flash monitor
```

Подставь порт, который появился при подключении платы. Имя может начинаться с `/dev/cu.usbserial`, `/dev/cu.SLAB_USBtoUART` или `/dev/cu.wchusbserial`. Монитор работает на **115200 бод**. Для выхода нажми `Ctrl+]`.

После запуска дай датчику секунду тишины для оценки фона. Дождись `ready`, затем хлопни или постучи по дереву рядом с микрофоном. В консоли появится класс события. Проверяй результат по одному звуку за раз.

| Что видно | Что проверить |
| --- | --- |
| USB-порт не появился | Поменяй кабель на кабель с передачей данных. Если нужно, установи драйвер для USB–UART чипа своей платы. |
| Ошибка `Failed to connect` | Зажми `BOOT`, начни прошивку и отпусти кнопку после начала записи. |
| Есть `ready`, событий нет | Проверь `AO → GPIO34` и общий `GND`. Начни с хлопка рядом с микрофоном. Строка `level` показывает пиковое `rms` за секунду наблюдения, порог `trigger` и примерный уровень АЦП `adc` в шкале 0–4095. |
| Слишком много срабатываний | Перезапусти плату в тишине. Минимальный порог задаётся константой `kMinTriggerRms` в [main.cpp](main/main.cpp). |

## Как это работает

АЦП снимает сигнал с `GPIO34` при 24 кГц. Фильтр оставляет поток 8 кГц. Когда уровень превышает порог, прошивка собирает окно 500 мс, включая 125 мс до срабатывания. Log-mel признаки поступают в INT8-модель TensorFlow Lite Micro. На время одного распознавания чтение АЦП приостанавливается.

Файл [model.tflite](main/model.tflite) содержит модель `fold5_int8.tflite` из эксперимента ДЗ2 на [ESC‑50](https://github.com/karolpiczak/ESC-50). Прошивка встраивает готовую модель при сборке, поэтому Python для её запуска на ESP32 не нужен. Качество распознавания с конкретным экземпляром KY‑037 зависит от аналогового сигнала и требует проверки на стенде.

## Обучение и сжатие модели

Для эксперимента нужен Python 3.12. Запускай команды из корня репозитория.

```sh
python3.12 -m venv model/.venv
source model/.venv/bin/activate
python -m pip install -r model/requirements.txt
python model/fetch_esc50.py
python model/experiment.py
python model/experiment_pruning.py
```

[experiment.py](model/experiment.py) обучает CNN на пяти фолдах ESC-50 и сохраняет модели FP32 и INT8 в `model/results/models/`. Диапазоны INT8 калибруются на обучающих окнах.

[experiment_pruning.py](model/experiment_pruning.py) оставляет 32 из 48 каналов последнего свёрточного слоя по сумме абсолютных значений весов. Затем скрипт дообучает сеть, квантизирует её в INT8 и сохраняет модели в `model/results/pruned/`.

Итоги эксперимента приведены в [отчёте ДЗ2](docs/hw2-report.md). Опубликованы [сводные метрики](docs/hw2-results/metrics.csv), [метрики по фолдам](docs/hw2-results/fold_metrics.csv) и [предсказания по всем записям](docs/hw2-results/predictions.csv).

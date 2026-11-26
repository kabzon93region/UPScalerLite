# Upscale WebUI - Standalone AI Image Upscaler

Автономный апскейлер изображений с веб-интерфейсом.

## Требования

- **Python 3.10+** (рекомендуется 3.10-3.12)
- **NVIDIA GPU** с CUDA (рекомендуется) или CPU
- ~2 GB дискового пространства для зависимостей

## Быстрая установка

### Windows

1. Установите Python с [python.org](https://www.python.org/downloads/)
   - **Обязательно** поставьте галочку "Add Python to PATH"
2. Склонируйте репозиторий (или скачайте архив) в любую папку
3. Запустите `setup.bat`
4. Положите модели `.pth` в `models/upscale_models/`
5. Запустите `run.bat`

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy Pillow fastapi "uvicorn[standard]" python-multipart pystray
mkdir -p models/upscale_models outputs
python tray_manager.py
```

## Доступ из сети

Сервер слушает на `0.0.0.0:7866` — доступен по любому IP в локальной сети.

```
Local:   http://127.0.0.1:7866
Network: http://192.168.0.x:7866
```

- Телефон/планшет: открой `http://192.168.0.x:7866` в браузере
- Другой ПК: аналогично

## Горячие клавиши

| Действие | Описание |
|----------|----------|
| ПКМ по иконке в трее → Open in Browser | Открыть интерфейс |
| Двойной клик по иконке | Скрыть/показать консоль |
| ПКМ → Stop Service | Остановить сервер |

## Авто-открытие

При запуске браузер автоматически открывается через 2 секунды.

## Структура

```
├── tray_manager.py          # Точка входа (system tray)
├── upscale_webui.py         # FastAPI бэкенд
├── upscale_webui.html       # Веб-интерфейс
├── config.txt               # Пути к моделям
├── requirements.txt         # Зависимости
├── README.md                # Эта инструкция
├── LICENSE                  # GPL-3.0 (лицензия проекта)
├── THIRD_PARTY_NOTICES.md   # Атрибуция стороннего кода
├── LICENSE-APACHE-2.0.txt   # Текст Apache-2.0
├── LICENSE-REALESRGAN-BSD-3.txt  # Текст BSD-3 (Real-ESRGAN)
├── setup.bat / setup.sh     # Установка
├── run.bat / run.sh         # Запуск
├── modules/
│   ├── config.py            # Конфигурация путей
│   └── extra_utils.py       # Утилиты
└── ldm_patched/
    ├── modules/utils.py     # tiled_scale
    └── pfn/architecture/    # RRDB, SRVGG, SwinIR
```

## Модели

Совместимые форматы:
- **RRDB** (Real-ESRGAN, realesrgan-*)
- **SRVGG** (realesr-general-x4v3)
- **SwinIR** (swinir-*)

Положите `.pth` файлы в `models/upscale_models/`.

## Настройка

Отредактируйте `config.txt`:

```json
{
    "path_upscale_models": "models/upscale_models",
    "path_outputs": "outputs"
}
```

Или через переменные окружения:
```bash
set path_upscale_models=<path-to-upscale-models>
set path_outputs=<path-to-output-folder>
```

## Параметры запуска

```bash
python upscale_webui.py --listen 0.0.0.0 --port 8080
```

| Параметр | По умолчанию | Описание |
|----------|--------------|----------|
| `--listen` | `0.0.0.0` | IP для прослушивания |
| `--port` | `7866` | Порт сервера |

## Зависимости

```
torch>=2.0.0
torchvision
numpy
Pillow>=9.0.0
fastapi>=0.100.0
uvicorn[standard]>=0.23.0
python-multipart
pystray
```

## Известные ограничения

- AMD GPU: пока не поддерживается (планируется)
- Apple Silicon: не тестировалось

## Поддержка Intel GPU

### Вариант 1: torch-directml (Python 3.8-3.12)

```bash
pip install --pre torch-directml
```

Выберите "Intel GPU (DirectML)" в селекторе устройства.

### Вариант 2: OpenVINO (Python 3.13+, лучшая производительность)

```bash
pip install openvino
```

Выберите "Intel GPU (OpenVINO)" в селекторе устройства. Модели автоматически конвертируются из .pth в .onnx при первом использовании.

### Вариант 3: ONNX Runtime DirectML (Python 3.11+, Windows)

```bash
pip install onnxruntime-directml
```

Выберите "Intel GPU (DirectML)" в селекторе устройства. Модели автоматически конвертируются из .pth в .onnx.

**Примечания:**
- Поддерживается Windows 10+ и Linux (WSL2)
- Требуется DirectX 12 совместимая карта (Intel Haswell 4th gen+)
- Для SwinIR моделей возможен fallback на CPU для отдельных операций
- Рекомендуется tile size 256-512 для встроенных GPU
- Конвертация в ONNX происходит автоматически, оригинальные .pth файлы сохраняются

## Планы

- [ ] Поддержка AMD видеокарт (ROCm / DirectML)
- [ ] Авто-детекция доступного устройства
- [ ] Batch queue с приоритетами
- [ ] Плагины для обработки (шумоподавление, ретушь)

## Лицензия и сторонний код

Проект распространяется по лицензии **GNU GPL v3.0** — полный текст в [LICENSE](LICENSE).
Он включает код сторонних проектов (ComfyUI, Fooocus, BasicSR, VSGAN, SwinIR, timm);
перечень компонентов и тексты соответствующих лицензий — в
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Веса моделей в репозиторий не входят: `realesr-general-x4v3` — часть проекта
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) и распространяется по лицензии
BSD 3-Clause его авторами.

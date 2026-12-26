
# Pet re-identification service

FastAPI-сервис, который принимает фотографию животного и возвращает его
визуальный embedding, рассчитанный моделью ResNet50.

Сервис не хранит изображения и не обращается к базе данных. Он загружает одну
модель при старте и использует её для всех запросов процесса.

## Структура

```text
reid-service/
├── app/
│   ├── main.py                    # ASGI-точка входа
│   ├── factory.py                 # сборка FastAPI-приложения
│   ├── core/
│   │   ├── config.py              # конфигурация из переменных окружения
│   │   ├── errors.py              # безопасные ответы ошибок
│   │   └── guard.py               # токен, лимиты и слоты до чтения тела
│   ├── models/
│   │   ├── model.py               # профиль и загрузка checkpoint
│   │   └── pet_reid_model.py      # ResNet50 и инференс
│   └── services/
│       └── image_service.py       # проверка и декодирование изображения
├── scripts/
│   └── inspect_weights.py         # просмотр содержимого checkpoint
├── tests/                         # контрактные тесты без весов
├── model/
│   └── pet_reid_resnet50.pth      # локальный checkpoint, не коммитить в Git
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── requirements-dev.txt
```

## Требования

- Python 3.12;
- Docker с Compose v2 — для контейнерного запуска;
- checkpoint `pet_reid_resnet50.pth`;
- зависимости из `requirements.txt`.

Модель не должна попадать в публичный Git-репозиторий. Она игнорируется
правилом `services/reid-service/model/*.pth` в корневом `.gitignore`.

## Конфигурация

Приложение читает настройки из переменных окружения. Файл `.env` для Python
не используется.

| Переменная | Обязательна | Пример | Назначение |
|---|---:|---|---|
| `EMBEDDINGS_SERVICE_TOKEN` | нет | `internal-secret` | Токен заголовка `X-Internal-Token`. Если пустой, проверка отключена. |
| `EMBEDDINGS_MODEL_NAME` | да | `pet-reid-resnet50` | Имя версии модели. |
| `EMBEDDINGS_DIMENSION` | да | `512` | Размер embedding. |
| `EMBEDDINGS_MODEL_PATH` | да | `model/pet_reid_resnet50.pth` | Путь к `.pth`-файлу. |
| `EMBEDDINGS_INFERENCE_TIMEOUT_SECONDS` | да | `25` | Таймаут инференса, от 1 до 300 секунд. |
| `EMBEDDINGS_MAX_CONCURRENT_REQUESTS` | да | `1` | Число запросов в обработке, от 1 до 16. |
| `EMBEDDINGS_BODY_TIMEOUT_SECONDS` | нет | `30` | Время на приём тела запроса, от 1 до 300 секунд. |
| `EMBEDDINGS_ENABLE_DOCS` | нет | `0` | `1` включает `/docs`, `/redoc` и `/openapi.json`. |

Переменная `EMBEDDINGS_MODEL_PATH` должна указывать именно на файл, а не на
каталог. Размерность в конфигурации должна совпадать с размерностью checkpoint.

## Локальный запуск без Docker

Из каталога `services/reid-service`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PowerShell:

```powershell
$env:EMBEDDINGS_MODEL_NAME = "pet-reid-resnet50"
$env:EMBEDDINGS_DIMENSION = "512"
$env:EMBEDDINGS_MODEL_PATH = (Resolve-Path ".\model\pet_reid_resnet50.pth").Path
$env:EMBEDDINGS_INFERENCE_TIMEOUT_SECONDS = "25"
$env:EMBEDDINGS_MAX_CONCURRENT_REQUESTS = "1"

uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Linux/macOS:

```bash
export EMBEDDINGS_MODEL_NAME=pet-reid-resnet50
export EMBEDDINGS_DIMENSION=512
export EMBEDDINGS_MODEL_PATH="$PWD/model/pet_reid_resnet50.pth"
export EMBEDDINGS_INFERENCE_TIMEOUT_SECONDS=25
export EMBEDDINGS_MAX_CONCURRENT_REQUESTS=1

uvicorn app.main:app --host 127.0.0.1 --port 8001
```

## Запуск через Docker Compose

По умолчанию `docker-compose.yml` подключает локальный файл модели в
контейнер только для чтения:

```yaml
volumes:
  - ./model/pet_reid_resnet50.pth:/models/pet_reid_resnet50.pth:ro
```

Поместите checkpoint в `services/reid-service/model/`, затем выполните:

```bash
docker compose up --build
```

Для включения токена задайте его в окружении хоста до запуска.

PowerShell:

```powershell
$env:EMBEDDINGS_SERVICE_TOKEN = "internal-secret"
docker compose up --build -d
```

Linux/macOS:

```bash
export EMBEDDINGS_SERVICE_TOKEN=internal-secret
docker compose up --build -d
```

В production образ следует публиковать в приватный Container Registry и
запускать через `image:`, а не собирать на сервере. Модель можно включить в
образ или подключить из защищённого model artifact storage. Не передавайте
секрет токена через `Dockerfile` или аргумент `docker build`.

## Интерактивная документация

По умолчанию выключена. Для локальной разработки задайте
`EMBEDDINGS_ENABLE_DOCS=1` и откройте `http://127.0.0.1:8001/docs`.
Если задан токен, введите его через кнопку **Authorize**.

`/docs` и `/redoc` загружают скрипты с CDN, поэтому браузеру нужен интернет.
В production не включайте документацию: она доступна без токена.

## Проверка готовности

```bash
curl http://127.0.0.1:8001/health/ready
```

Успешный ответ:

```json
{"status":"ready"}
```

Пока модель загружается, порт ещё не принимает соединения. Если модель
загрузить не удалось, процесс завершается с `model_load_failed`.

`ready` означает, что модель загружена. Зависший инференс эта проверка не
обнаруживает.

## API эмбеддинга

### `POST /v1/embeddings`

Тело запроса — `multipart/form-data` с обязательным полем `file` и
необязательным полем `model_name`.

Поддерживаются `image/jpeg`, `image/png` и `image/webp`. Изображение
декодируется и преобразуется в RGB.

Пример без токена:

```bash
curl --request POST http://127.0.0.1:8001/v1/embeddings \
  --form 'file=@./photo.jpg;type=image/jpeg' \
  --form-string 'model_name=pet-reid-resnet50'
```

Пример с токеном:

```bash
curl --request POST http://127.0.0.1:8001/v1/embeddings \
  --header "X-Internal-Token: ${EMBEDDINGS_SERVICE_TOKEN}" \
  --form 'file=@./photo.jpg;type=image/jpeg' \
  --form-string 'model_name=pet-reid-resnet50'
```

Успешный ответ:

```json
{
  "model_name": "pet-reid-resnet50",
  "embedding": [0.0123, -0.0456]
}
```

В реальном ответе массив содержит ровно 512 чисел.

## Ограничения и перегрузка

- Файл — не больше 160 МиБ, всё тело — не больше 160 МиБ + 64 КиБ.
- Сторона изображения — до 16 384 пикселей, площадь — до 50 миллионов пикселей,
  декодированные данные — до 128 МиБ. Только один кадр.
- Запрос занимает слот с начала приёма тела и до окончания инференса. Если
  свободных слотов нет, сервис сразу отвечает 429, очереди нет.
- Запрос, превысивший таймаут инференса, получает 503, но поток прервать
  нельзя: слот освободится, когда вычисление действительно закончится. До этого
  новые запросы получают 429. Если инференс завис, перезапустите контейнер.
- Медленная загрузка занимает слот не дольше
  `EMBEDDINGS_BODY_TIMEOUT_SECONDS`.
- Временные файлы загрузки пишутся на диск (`TMPDIR`). Учитывайте это, если
  ограничиваете `/tmp` через tmpfs.

## Коды ошибок

| HTTP | Код | Причина |
|---:|---|---|
| 400 | `invalid_multipart` | Некорректное multipart-тело. |
| 401 | `unauthorized` | Токен отсутствует, повторён или неверен. |
| 404 | `not_found` | Неизвестный путь. |
| 405 | `method_not_allowed` | Неподдерживаемый метод. |
| 413 | `payload_too_large` | Превышен размер файла или тела. |
| 415 | `unsupported_media_type` | Неподдерживаемый тип изображения. |
| 422 | `invalid_fields` / `invalid_image` / `invalid_model_name` | Ошибка полей, изображения или имени модели. |
| 429 | `overloaded` | Все слоты заняты. |
| 500 | `inference_failed` | Ошибка обработки моделью. |
| 503 | `model_unavailable` / `inference_timeout` | Модель не готова, тело не получено вовремя или инференс превысил таймаут. |

Формат ошибки:

```json
{"error":{"code":"invalid_image"}}
```

## Тесты

Из каталога `services/reid-service`:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

Тесты используют подменную модель, поэтому checkpoint не нужен. Качество
эмбеддингов они не проверяют.

## Известные ограничения

- Размер входа (224) и нормализация ImageNet заданы в коде. Значения `side`,
  `mean`, `std` из checkpoint не читаются. Сверьте их:
  `python scripts/inspect_weights.py model/pet_reid_resnet50.pth`.
- `docker-compose.yml` публикует порт 8001 на всех интерфейсах, а токен по
  умолчанию пустой. Перед production задайте токен и уберите `ports` или
  привяжите порт к `127.0.0.1`.
- Зависимости не закреплены по версиям, и на Linux pip ставит CUDA-сборку torch.
- В ответах 200 нет `Cache-Control: no-store`; лишние поля формы и повтор
  `model_name` не отклоняются.

## Обновление модели

Новая модель должна получать новое значение `EMBEDDINGS_MODEL_NAME`. Старые
эмбеддинги нельзя смешивать с результатами модели, обученной в другом
пространстве признаков.

Рекомендуемый процесс:

1. положить новый checkpoint в защищённое хранилище;
2. собрать и протестировать новый Docker image;
3. изменить `EMBEDDINGS_MODEL_NAME`, `EMBEDDINGS_MODEL_PATH` и размерность;
4. выполнить smoke-тест `/health/ready` и `/v1/embeddings`;
5. только после проверки переключить production deployment.

# Person Object Detection Service

Сервис детекции людей на изображениях на базе обученной модели **RT-DETR**/

Классы: person (обучен на датасете detect-people-ldtfi).
https://universe.roboflow.com/ntquien/detect-people-ldtfi/dataset/3


## Возможности

- REST API на FastAPI: `/health`, `/predict`, `/batch_predict`, `/stats`, `/history`
- Веб-интерфейс с drag-and-drop загрузкой изображения
- Сохранение истории запусков в SQLite
- Контейнеризация через Docker и docker-compose
- Автоматическое определение устройства (CPU/GPU)
- Smoke-тесты и тесты на реальных изображениях

## Быстрый старт (локально)

```bash
cd PersonDetect
pip install -r requirements.txt
uvicorn service.app.main:app --reload --host 0.0.0.0 --port 8000
```


## Запуск через Docker

```bash
cd PersonDetect
docker compose up -d
```
После запуска сервис доступен по адресу: [http://localhost:8000](http://localhost:8000)


## API

### `GET /health`
Проверка готовности сервиса, загрузки модели и её версии.

### `POST /predict`
Принимает изображение (multipart/form-data, поле file).

Параметры:
- confidence — порог уверенности (по умолчанию 0.5, диапазон 0.05–0.95)
Возвращает: список детекций, количество объектов, время обработки, аннотированное изображение в base64.

### `POST /batch_predict`
Пакетная обработка до 10 изображений за один запрос.

### `GET /stats`
Сводная статистика: общее число запросов, средняя задержка, среднее количество объектов, число ошибок.

### `GET /history`
История последних запусков с полными метаданными.

## Структура проекта

```
PersonDetect/
├── configs/
│   └── inference.yaml          # Настройки модели и сервиса
├── models/
│   └── model_info.yaml         # Метаданные модели
├── src/
│   └── Train_Valid_CV.ipynb        # Код Train/test моделей
├── service/
│   └── app/
│       ├── main.py             # FastAPI-приложение
│       ├── detector.py         # Класс PersonDetector
│       ├── database.py         # SQLite хранилище
│       ├── schemas.py          # Pydantic-схемы
│       └── static/             # Веб-интерфейс
│           ├── index.html
│           ├── css/style.css
│           └── js/app.js
├── weights/
│   └── best_rtdetr.pt          # Обученные веса модели
├── tests/
│   ├── test_smoke.py           # Базовые smoke-тесты
│   ├── test_real_images.py     # Тесты на реальных изображениях
│   └── test_data/              # Тестовые изображения
├── data/                       # Создаётся автоматически
│   ├── history.db              # SQLite база данных
│   └── results/                # Аннотированные результаты
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Тесты

```bash
# Запуск всех тестов через Docker
docker compose exec rtdetr-service pytest tests/ -v

# Только smoke-тесты
docker compose exec rtdetr-service pytest tests/test_smoke.py -v

# Только тесты на реальных изображениях
docker compose exec rtdetr-service pytest tests/test_real_images.py -v
```

## Примечания

- Веса модели должны находиться в weights/best_rtdetr.pt
- Результаты инференса и история сохраняются в data/
- Устройство (CPU/GPU) определяется автоматически при запуске

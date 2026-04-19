# Отчет

Логи дообучения: https://wandb.ai/udalov0078-/musicproject/runs/e4486f72

## 1. Цель работы

Gодготовка пайплайна fine-tuning MusicGen на structured metadata и получение генераций по тестовым prompts.

## 2. Данные

- Исходный датасет: MusicCaps
- Формат аудио: 10-секундные фрагменты
- Формат metadata: structured JSON

## 3. Structured metadata schema

Используемые поля в JSON, с помозью которых дообучаем:
- `description`
- `general_mood`
- `genre_tags`
- `lead_instrument`
- `accompaniment`
- `tempo_and_rhythm`
- `vocal_presence`
- `production_quality`

## 4. Что было реализовано

- скачивание аудиофрагментов;
- enrichment caption -> structured JSON;
- patch AudioCraft;
- подготовка manifests;
- fine-tuning `musicgen-small`;
- генерация тестовых wav.

## 5. Конфигурация обучения

- модель: `musicgen-small`
- batch size: `10`
- learning rate: `2e-5`
- epochs: `8`

## 6. Метрики

### Количественные метрики
Итоговые метрики:  
Val:    ce=3.769 
        ppl=48.671 
Train:  ce=3.731
        ppl=46.617


## 7. Основные проблемы

- Уперся в бесплатные литимы Grok, поэтому использовал локальную ollama и использовал модель llama3.1:8b, чего вполне хватило

- Основная практическая сложность была связана со скачиванием аудио из MusicCaps. Часть ссылок YouTube оказалась недоступной или нестабильной, а прямой подход через `yt-dlp -g` с последующей передачей ссылки в `ffmpeg` часто приводил к ошибкам `403 Forbidden`. В итоге более устойчивым решением стало использование официального бинарника `yt-dlp`, `deno`, cookies и вырезания нужного фрагмента напрямую через `yt-dlp`.

- Отдельной проблемой было прохождение YouTube challenge и работа с cookies. При использовании `--cookies-from-browser` скачивание было медленнее и нестабильнее, а без корректной настройки `js runtime` и `remote components` часть видео не скачивалась вообще. Для повышения стабильности пришлось настраивать `deno`, использовать cookies и аккуратно подбирать число воркеров, чтобы ускорить скачивание, но не увеличить количество падений.

- Существенные трудности возникли при настройке конфигов AudioCraft и Hydra. Нужно было правильно подключить внешние конфиги через `hydra.searchpath`, исправить базовый `config.yaml`, добавить `datasource`, а также привести `dset`-конфиг к формату, который ожидает AudioCraft. Без этого обучение падало с ошибками вида `Key 'datasource' is not in struct` и `Key 'max_sample_rate' is not in struct`.


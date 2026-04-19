# Fine-tune audiocraft

Проект подготавливает датасет MusicCaps, обогащает текстовые описания в structured JSON, собирает датасет для AudioCraft и запускает fine-tuning `musicgen-small`.

Логи дообучения: https://wandb.ai/udalov0078-/musicproject/runs/e4486f72

Папка с треками есть в репозитории Generations/
А также на Яндекс диске вместе с **весами** модели: https://disk.yandex.ru/d/c6j_tp6hbKuyDA

[Отчет](report.md)
## Установка

```bash
chmod +x setup.sh
./setup.sh
```

`setup.sh`:
- создаёт `.env` из `.env.example`, если его нет;
- создаёт `.venv` в корне проекта;
- клонирует AudioCraft;
- применяет patch;
- ставит `ffmpeg`, `deno`, официальный `yt-dlp`;
- ставит зависимости и AudioCraft.

## Ollama

Для enrichment используется Ollama.

```bash
ollama pull llama3.1:8b
ollama serve
```

В `.env` должны быть заданы:

```bash
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
```

## Основной пайплайн

### 1. Скачать аудио

```bash
./run_main.sh download --limit 100
```

Результат:
- `data/wav/`
- ошибки: `data/download_failures.json`

### 2. Сделать enrichment metadata

```bash
./run_main.sh enrich --limit 100
```

Результат:
- `data/metadata/`

### 3. Почистить не найденные файлы

```bash
python scripts/cleanup_missing_pairs.py --apply --remove-empty
```

### 4. Собрать датасет для AudioCraft

```bash
./run_main.sh build
```

Результат:
- `data/audiocraft_dataset/data.train.jsonl.gz`
- `data/audiocraft_dataset/data.valid.jsonl.gz`

### 5. Запустить обучение

```bash
./run_main.sh train --wandb-name hw4_run
```

### 6. Запустить генерацию

Базовая модель:

```bash
./run_main.sh infer --model-ref facebook/musicgen-small
```

Дообученная модель по checkpoint:

```bash
./run_main.sh infer --checkpoint-path /tmp/audiocraft_humtech/xps/<xp_id>/checkpoint.th
```

Результат:
- `outputs/test_generations/`

## Полезные проверки

Проверить наличие аудио:

```bash
python scripts/check_audio_presence.py \
  --csv-path data/musiccaps.csv \
  --wav-dir data/wav
```

[Отчет](report.md)
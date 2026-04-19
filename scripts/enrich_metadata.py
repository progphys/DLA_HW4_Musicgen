import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from common import coerce_structured_metadata, write_json


REQUIRED_COLUMNS = ["ytid", "start_s", "end_s", "caption"]


def ensure_dir(path: Path) -> None:
    """Создаёт папку."""
    path.mkdir(parents=True, exist_ok=True)


def check_required_columns(df: pd.DataFrame) -> None:
    """Проверяет колонки CSV."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Нет колонок в CSV: {missing}")


def build_item_id(ytid: str, start_s: float, end_s: float) -> str:
    """Строит item_id."""
    return f"{ytid}_{int(float(start_s))}_{int(float(end_s))}"


def load_system_prompt(prompt_config_path: Path) -> str:
    """Читает системный prompt."""
    with prompt_config_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if "system_prompt" not in data:
        raise ValueError("В prompts.json нет ключа 'system_prompt'")
    prompt = str(data["system_prompt"]).strip()
    if not prompt:
        raise ValueError("Системный prompt пустой")
    return prompt


def extract_json_object(text: str) -> dict[str, Any]:
    """Извлекает JSON из ответа."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Ollama не вернула JSON")
    return json.loads(text[start:end + 1])


def call_ollama(caption: str, system_prompt: str, base_url: str, model: str, timeout_sec: int, temperature: float) -> dict[str, Any]:
    """Вызывает Ollama."""
    url = base_url.rstrip("/") + "/api/chat"
    user_prompt = "Описание музыкального фрагмента:\n" + caption + "\n\nВерни строго JSON без пояснений."
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": temperature},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    response = requests.post(url, json=payload, timeout=timeout_sec)
    if response.status_code >= 400:
        raise RuntimeError(f"Ollama вернула ошибку {response.status_code}: {response.text}")
    data = response.json()
    if "message" not in data or "content" not in data["message"]:
        raise RuntimeError("Не удалось прочитать ответ Ollama")
    content = data["message"]["content"]
    parsed = extract_json_object(content)
    return coerce_structured_metadata(parsed)


def enrich_one_item(ytid: str, start_s: float, end_s: float, caption: str, wav_dir: Path, metadata_dir: Path, system_prompt: str, base_url: str, model: str, timeout_sec: int, temperature: float, retry_count: int, sleep_sec: float, overwrite: bool) -> dict:
    """Обогащает один элемент."""
    item_id = build_item_id(ytid, start_s, end_s)
    wav_path = wav_dir / f"{item_id}.wav"
    meta_path = metadata_dir / f"{item_id}.json"

    if not wav_path.exists():
        return {"item_id": item_id, "ok": False, "skipped": True, "error": "Нет wav для enrichment"}
    if meta_path.exists() and not overwrite:
        return {"item_id": item_id, "ok": True, "skipped": True, "error": None}

    caption = str(caption or "").strip()
    if not caption:
        return {"item_id": item_id, "ok": False, "skipped": False, "error": "Пустой caption"}

    ensure_dir(metadata_dir)
    last_error = None
    for attempt in range(1, retry_count + 1):
        try:
            enriched = call_ollama(caption, system_prompt, base_url, model, timeout_sec, temperature)
            write_json(meta_path, enriched)
            return {"item_id": item_id, "ok": True, "skipped": False, "error": None}
        except Exception as exc:
            last_error = str(exc)
            if attempt < retry_count:
                time.sleep(sleep_sec)

    return {"item_id": item_id, "ok": False, "skipped": False, "error": last_error}


def parse_args() -> argparse.Namespace:
    """Читает аргументы."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", type=Path, required=True)
    parser.add_argument("--wav-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--prompt-config-path", type=Path, default=Path("prompts/prompts.json"))
    parser.add_argument("--base-url", type=str, default="http://localhost:11434")
    parser.add_argument("--model", type=str, default="llama3.1:8b")
    parser.add_argument("--timeout-sec", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--retry-count", type=int, default=3)
    parser.add_argument("--sleep-sec", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    """Запускает enrichment."""
    args = parse_args()
    df = pd.read_csv(args.csv_path)
    check_required_columns(df)
    if args.limit is not None:
        df = df.head(args.limit).copy()

    system_prompt = load_system_prompt(args.prompt_config_path)
    ensure_dir(args.metadata_dir)
    results = []
    for _, row in df.iterrows():
        results.append(
            enrich_one_item(
                ytid=str(row["ytid"]).strip(),
                start_s=float(row["start_s"]),
                end_s=float(row["end_s"]),
                caption=str(row["caption"]),
                wav_dir=args.wav_dir,
                metadata_dir=args.metadata_dir,
                system_prompt=system_prompt,
                base_url=args.base_url,
                model=args.model,
                timeout_sec=args.timeout_sec,
                temperature=args.temperature,
                retry_count=args.retry_count,
                sleep_sec=args.sleep_sec,
                overwrite=args.overwrite,
            )
        )

    total = len(results)
    ok_count = sum(1 for item in results if item["ok"])
    skipped_count = sum(1 for item in results if item["skipped"])
    fail_count = sum(1 for item in results if not item["ok"])
    print(f"Всего: {total}")
    print(f"Успешно: {ok_count}")
    print(f"Пропущено: {skipped_count}")
    print(f"Ошибок: {fail_count}")


if __name__ == "__main__":
    main()

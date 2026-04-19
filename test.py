import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List


REQUIRED_COLUMNS = ["ytid", "start_s", "end_s", "caption"]


def build_item_id(ytid: str, start_s: float, end_s: float) -> str:
    """Строит item_id."""
    return f"{ytid}_{int(float(start_s))}_{int(float(end_s))}"


def ensure_dir(path: Path) -> None:
    """Создаёт папку."""
    path.mkdir(parents=True, exist_ok=True)


def read_rows(csv_path: Path) -> List[Dict]:
    """Читает строки из CSV."""
    with csv_path.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    for column in REQUIRED_COLUMNS:
        if column not in fieldnames:
            raise ValueError(f"Нет колонки в CSV: {column}")

    return rows


def check_audio_presence(rows: List[Dict], wav_dir: Path) -> Dict[str, List[Dict]]:
    """Проверяет наличие wav для каждой строки."""
    present: List[Dict] = []
    missing: List[Dict] = []

    for row in rows:
        ytid = str(row["ytid"]).strip()
        start_s = float(row["start_s"])
        end_s = float(row["end_s"])
        caption = str(row["caption"])

        item_id = build_item_id(ytid, start_s, end_s)
        wav_path = wav_dir / f"{item_id}.wav"

        item = {
            "item_id": item_id,
            "ytid": ytid,
            "start_s": start_s,
            "end_s": end_s,
            "caption": caption,
            "wav_path": str(wav_path.resolve()),
        }

        if wav_path.exists():
            present.append(item)
        else:
            missing.append(item)

    return {
        "present": present,
        "missing": missing,
    }


def save_json(data: Dict, path: Path) -> None:
    """Сохраняет JSON."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    """Читает аргументы."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", type=Path, required=True)
    parser.add_argument("--wav-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/check_audio"))
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    """Запускает проверку."""
    args = parse_args()

    if not args.csv_path.exists():
        raise FileNotFoundError(f"Не найден CSV: {args.csv_path}")

    if not args.wav_dir.exists():
        raise FileNotFoundError(f"Не найдена папка с wav: {args.wav_dir}")

    rows = read_rows(args.csv_path)

    if args.limit is not None:
        rows = rows[: args.limit]

    result = check_audio_presence(rows, args.wav_dir)

    present = result["present"]
    missing = result["missing"]

    total = len(rows)
    present_count = len(present)
    missing_count = len(missing)

    print(f"Всего строк: {total}")
    print(f"Найдено wav: {present_count}")
    print(f"Пропущено wav: {missing_count}")

    output_dir = args.output_dir
    ensure_dir(output_dir)

    save_json({"items": present}, output_dir / "audio_present.json")
    save_json({"items": missing}, output_dir / "audio_missing.json")

    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "total": total,
                "present": present_count,
                "missing": missing_count,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Список найденных сохранён в: {output_dir / 'audio_present.json'}")
    print(f"Список пропущенных сохранён в: {output_dir / 'audio_missing.json'}")
    print(f"Сводка сохранена в: {output_dir / 'summary.json'}")

    if missing_count > 0:
        print("\nПервые пропущенные:")
        for item in missing[:10]:
            print(f"- {item['item_id']}")


if __name__ == "__main__":
    main()
import argparse
from pathlib import Path
from typing import Dict, List, Set


def collect_stems(directory: Path, suffix: str) -> Dict[str, Path]:
    """Собирает файлы по stem."""
    items: Dict[str, Path] = {}
    for path in sorted(directory.glob(f"*{suffix}")):
        items[path.stem] = path
    return items


def format_paths(paths: List[Path], limit: int = 20) -> str:
    """Готовит список путей для печати."""
    if not paths:
        return "  нет"

    lines = []
    for path in paths[:limit]:
        lines.append(f"  - {path}")

    if len(paths) > limit:
        lines.append(f"  ... и ещё {len(paths) - limit}")

    return "\n".join(lines)


def remove_paths(paths: List[Path]) -> int:
    """Удаляет файлы и возвращает число удалённых."""
    removed = 0
    for path in paths:
        try:
            if path.exists():
                path.unlink()
                removed += 1
        except OSError as exc:
            print(f"Не удалось удалить {path}: {exc}")
    return removed


def find_empty_files(paths: List[Path]) -> List[Path]:
    """Находит пустые файлы."""
    empty: List[Path] = []
    for path in paths:
        try:
            if path.exists() and path.is_file() and path.stat().st_size == 0:
                empty.append(path)
        except OSError as exc:
            print(f"Не удалось проверить размер {path}: {exc}")
    return empty


def parse_args() -> argparse.Namespace:
    """Читает аргументы."""
    parser = argparse.ArgumentParser(
        description="Ищет и при необходимости удаляет wav/json без пары."
    )
    parser.add_argument(
        "--wav-dir",
        type=Path,
        default=Path("data/wav"),
        help="Папка с wav файлами.",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=Path("data/metadata"),
        help="Папка с metadata json файлами.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Если указан, сиротские файлы будут удалены.",
    )
    parser.add_argument(
        "--remove-empty",
        action="store_true",
        help="Если указан, дополнительно удаляются пустые wav/json файлы.",
    )
    return parser.parse_args()


def main() -> None:
    """Запускает проверку пар wav/json."""
    args = parse_args()

    wav_dir = args.wav_dir.resolve()
    metadata_dir = args.metadata_dir.resolve()

    if not wav_dir.exists():
        raise FileNotFoundError(f"Не найдена папка с wav: {wav_dir}")
    if not metadata_dir.exists():
        raise FileNotFoundError(f"Не найдена папка с metadata: {metadata_dir}")

    wav_map = collect_stems(wav_dir, ".wav")
    json_map = collect_stems(metadata_dir, ".json")

    wav_stems: Set[str] = set(wav_map.keys())
    json_stems: Set[str] = set(json_map.keys())

    wav_without_json = sorted(wav_stems - json_stems)
    json_without_wav = sorted(json_stems - wav_stems)

    wav_orphans = [wav_map[stem] for stem in wav_without_json]
    json_orphans = [json_map[stem] for stem in json_without_wav]

    print("Проверка пар wav/json")
    print(f"WAV папка: {wav_dir}")
    print(f"JSON папка: {metadata_dir}")
    print()
    print(f"Всего wav: {len(wav_map)}")
    print(f"Всего json: {len(json_map)}")
    print(f"Wav без json: {len(wav_orphans)}")
    print(f"Json без wav: {len(json_orphans)}")
    print()

    if wav_orphans:
        print("Wav без json:")
        print(format_paths(wav_orphans))
        print()

    if json_orphans:
        print("Json без wav:")
        print(format_paths(json_orphans))
        print()

    empty_files: List[Path] = []
    if args.remove_empty:
        empty_files = find_empty_files(list(wav_map.values()) + list(json_map.values()))
        print(f"Пустых файлов: {len(empty_files)}")
        if empty_files:
            print(format_paths(empty_files))
            print()

    if not args.apply:
        print("Ничего не удалено. Добавь --apply, чтобы удалить сиротские файлы.")
        return

    removed_wav = remove_paths(wav_orphans)
    removed_json = remove_paths(json_orphans)
    removed_empty = 0

    if args.remove_empty:
        removed_empty = remove_paths(empty_files)

    print("Удаление завершено")
    print(f"Удалено wav без json: {removed_wav}")
    print(f"Удалено json без wav: {removed_json}")
    if args.remove_empty:
        print(f"Удалено пустых файлов: {removed_empty}")


if __name__ == "__main__":
    main()
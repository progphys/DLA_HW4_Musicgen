import argparse
import gzip
import json
import os
import random
import shutil
import wave
from pathlib import Path
from typing import Any

from common import coerce_structured_metadata, metadata_to_single_prompt, read_json, write_json


def ensure_dir(path: Path) -> None:
    """Создаёт папку."""
    path.mkdir(parents=True, exist_ok=True)


def save_jsonl_gz(items: list[dict[str, Any]], path: Path) -> None:
    """Пишет jsonl.gz."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(path, "wt", encoding="utf-8") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")


def read_wav_info(path: Path) -> tuple[float, int]:
    """Читает длительность wav."""
    with wave.open(str(path), "rb") as wf:
        sample_rate = int(wf.getframerate())
        n_frames = int(wf.getnframes())

    duration = n_frames / float(sample_rate)
    return float(duration), sample_rate


def safe_remove(path: Path) -> None:
    """Удаляет файл."""
    if path.exists() or path.is_symlink():
        path.unlink()


def place_audio_file(
    src_wav_path: Path,
    dst_wav_path: Path,
    link_mode: str = "symlink",
    overwrite: bool = False,
) -> str:
    """Кладёт wav в split."""
    ensure_dir(dst_wav_path.parent)

    if dst_wav_path.exists() or dst_wav_path.is_symlink():
        if not overwrite:
            return str(dst_wav_path)
        safe_remove(dst_wav_path)

    if link_mode == "symlink":
        os.symlink(src_wav_path.resolve(), dst_wav_path)
    elif link_mode == "copy":
        shutil.copy2(src_wav_path, dst_wav_path)
    else:
        raise ValueError("link_mode должен быть 'symlink' или 'copy'")

    return str(dst_wav_path)


def find_ready_items(wav_dir: Path, metadata_dir: Path) -> list[dict[str, str]]:
    """Ищет готовые элементы."""
    items: list[dict[str, str]] = []

    for wav_path in sorted(wav_dir.glob("*.wav")):
        item_id = wav_path.stem
        meta_path = metadata_dir / f"{item_id}.json"

        if not meta_path.exists():
            continue

        items.append(
            {
                "item_id": item_id,
                "wav_path": str(wav_path),
                "meta_path": str(meta_path),
            }
        )

    return items


def split_items(
    items: list[dict[str, str]],
    train_ratio: float,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Делит на train и valid."""
    items = list(items)
    rnd = random.Random(seed)
    rnd.shuffle(items)

    split_index = int(len(items) * train_ratio)
    train_items = items[:split_index]
    valid_items = items[split_index:]

    return train_items, valid_items


def to_audiocraft_metadata(enriched_meta: dict[str, Any]) -> dict[str, Any]:
    """Приводит metadata к формату AudioCraft."""
    meta = coerce_structured_metadata(enriched_meta)

    description = meta["description"]
    genre_tags = meta["genre_tags"]
    general_mood = meta["general_mood"]
    lead_instrument = meta["lead_instrument"]
    accompaniment = meta["accompaniment"]
    tempo_and_rhythm = meta["tempo_and_rhythm"]
    vocal_presence = meta["vocal_presence"]
    production_quality = meta["production_quality"]

    moods = [general_mood]

    keywords: list[str] = []
    for value in [
        general_mood,
        accompaniment,
        tempo_and_rhythm,
        vocal_presence,
        production_quality,
    ]:
        if value and value != "Unspecified":
            keywords.append(value)

    for tag in genre_tags:
        if tag and tag != "Unspecified":
            keywords.append(tag)

    keywords = list(dict.fromkeys(keywords))
    if not keywords:
        keywords = ["Unspecified"]

    data = {
        "title": None,
        "artist": None,
        "key": None,
        "bpm": None,
        "name": None,
        "description": description,
        "genre": genre_tags[0],
        "moods": moods,
        "instrument": lead_instrument,
        "keywords": keywords,
        "general_mood": general_mood,
        "genre_tags": genre_tags,
        "lead_instrument": lead_instrument,
        "accompaniment": accompaniment,
        "tempo_and_rhythm": tempo_and_rhythm,
        "vocal_presence": vocal_presence,
        "production_quality": production_quality,
    }

    data["structured_prompt"] = metadata_to_single_prompt(meta)
    return data


def prepare_one_item(
    item: dict[str, str],
    split_dir: Path,
    link_mode: str,
    overwrite: bool,
) -> dict[str, Any]:
    """Готовит один элемент."""
    item_id = item["item_id"]
    wav_src_path = Path(item["wav_path"])
    meta_src_path = Path(item["meta_path"])

    wav_dst_path = split_dir / f"{item_id}.wav"
    json_dst_path = split_dir / f"{item_id}.json"

    enriched_meta = read_json(meta_src_path)
    audiocraft_meta = to_audiocraft_metadata(enriched_meta)

    placed_wav_path = place_audio_file(
        src_wav_path=wav_src_path,
        dst_wav_path=wav_dst_path,
        link_mode=link_mode,
        overwrite=overwrite,
    )

    if not json_dst_path.exists() or overwrite:
        write_json(json_dst_path, audiocraft_meta)

    duration, sample_rate = read_wav_info(wav_dst_path.resolve())

    manifest_entry = {
        "path": str(wav_dst_path.resolve()),
        "duration": duration,
        "sample_rate": sample_rate,
    }

    return {
        "item_id": item_id,
        "manifest_entry": manifest_entry,
        "wav_dst_path": placed_wav_path,
        "json_dst_path": str(json_dst_path),
        "structured_prompt": audiocraft_meta["structured_prompt"],
    }


def prepare_split(
    items: list[dict[str, str]],
    split_dir: Path,
    manifest_path: Path,
    link_mode: str,
    overwrite: bool,
) -> list[dict[str, Any]]:
    """Готовит целый split."""
    ensure_dir(split_dir)

    prepared_items: list[dict[str, Any]] = []
    manifest_items: list[dict[str, Any]] = []

    for item in items:
        prepared = prepare_one_item(
            item=item,
            split_dir=split_dir,
            link_mode=link_mode,
            overwrite=overwrite,
        )
        prepared_items.append(prepared)
        manifest_items.append(prepared["manifest_entry"])

    save_jsonl_gz(manifest_items, manifest_path)
    return prepared_items


def parse_args() -> argparse.Namespace:
    """Читает аргументы."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--link-mode", type=str, default="symlink")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Собирает train и valid."""
    args = parse_args()

    train_dir = args.output_root / "train"
    valid_dir = args.output_root / "valid"
    train_manifest = args.output_root / "data.train.jsonl.gz"
    valid_manifest = args.output_root / "data.valid.jsonl.gz"

    items = find_ready_items(args.wav_dir, args.metadata_dir)
    if not items:
        raise RuntimeError("Нет готовых элементов с wav и metadata")

    train_items, valid_items = split_items(
        items=items,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    prepare_split(
        items=train_items,
        split_dir=train_dir,
        manifest_path=train_manifest,
        link_mode=args.link_mode,
        overwrite=args.overwrite,
    )

    prepare_split(
        items=valid_items,
        split_dir=valid_dir,
        manifest_path=valid_manifest,
        link_mode=args.link_mode,
        overwrite=args.overwrite,
    )

    print(f"Всего элементов: {len(items)}")
    print(f"Train: {len(train_items)}")
    print(f"Valid: {len(valid_items)}")
    print(f"Train manifest: {train_manifest}")
    print(f"Valid manifest: {valid_manifest}")


if __name__ == "__main__":
    main()
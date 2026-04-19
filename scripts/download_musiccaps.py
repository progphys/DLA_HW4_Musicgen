import argparse
import csv
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from datasets import load_dataset
from tqdm import tqdm


REQUIRED_COLUMNS = ["ytid", "start_s", "end_s", "caption"]


def ensure_dir(path: Path) -> None:
    """Создаёт папку."""
    path.mkdir(parents=True, exist_ok=True)


def build_item_id(ytid: str, start_s: float, end_s: float) -> str:
    """Строит item_id."""
    return f"{ytid}_{int(float(start_s))}_{int(float(end_s))}"


def build_youtube_url(ytid: str) -> str:
    """Строит ссылку на YouTube."""
    return f"https://www.youtube.com/watch?v={ytid}"


def save_musiccaps_csv(csv_path: Path, split: str = "train") -> None:
    """Скачивает metadata MusicCaps и сохраняет CSV."""
    ensure_dir(csv_path.parent)

    print(f"[1/3] Загружается MusicCaps split={split} через datasets...")
    ds = load_dataset("google/MusicCaps", split=split)

    print(f"[2/3] Сохраняется CSV в {csv_path} ...")
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()

        for row in ds:
            writer.writerow(
                {
                    "ytid": row["ytid"],
                    "start_s": row["start_s"],
                    "end_s": row["end_s"],
                    "caption": row["caption"],
                }
            )

    print(f"[3/3] CSV готов: {csv_path}")


def read_rows(csv_path: Path) -> list[dict]:
    """Читает строки из CSV."""
    with csv_path.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    for column in REQUIRED_COLUMNS:
        if column not in fieldnames:
            raise ValueError(f"Нет колонки в CSV: {column}")

    return rows


def find_downloaded_wav(out_wav_path: Path) -> Optional[Path]:
    """Ищет итоговый wav."""
    if out_wav_path.exists():
        return out_wav_path

    candidates = sorted(out_wav_path.parent.glob(out_wav_path.stem + ".*"))
    for candidate in candidates:
        if candidate.suffix.lower() == ".wav":
            return candidate

    return None


def download_audio_clip(
    ytdlp_bin: str,
    youtube_url: str,
    out_wav_path: Path,
    start_s: float,
    end_s: float,
    timeout_sec: int,
    cookies_from_browser: Optional[str],
    js_runtime: str,
    remote_components: str,
    format_value: str,
) -> None:
    """Качает и вырезает фрагмент через yt-dlp."""
    ensure_dir(out_wav_path.parent)

    section = f"*{float(start_s)}-{float(end_s)}"

    cmd = [
        ytdlp_bin,
        "--no-update",
        "--force-overwrites",
        "--no-playlist",
        "--download-sections",
        section,
        "--js-runtimes",
        js_runtime,
        "--remote-components",
        remote_components,
        "-f",
        format_value,
        "-x",
        "--audio-format",
        "wav",
        "-o",
        str(out_wav_path.with_suffix(".%(ext)s")),
        youtube_url,
    ]

    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )

    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        details = stderr if stderr else stdout
        raise RuntimeError(f"yt-dlp завершился с ошибкой:\n{details}")

    actual_wav = find_downloaded_wav(out_wav_path)
    if actual_wav is None:
        raise RuntimeError(f"После скачивания не найден wav: {out_wav_path}")

    if actual_wav != out_wav_path:
        actual_wav.replace(out_wav_path)


def download_one_item(
    row: dict,
    ytdlp_bin: str,
    wav_dir: Path,
    timeout_sec: int,
    overwrite: bool,
    retry_count: int,
    sleep_sec: float,
    cookies_from_browser: Optional[str],
    js_runtime: str,
    remote_components: str,
    format_value: str,
) -> dict:
    """Качает один элемент."""
    ytid = str(row["ytid"]).strip()
    start_s = float(row["start_s"])
    end_s = float(row["end_s"])

    item_id = build_item_id(ytid, start_s, end_s)
    out_wav_path = wav_dir / f"{item_id}.wav"

    if out_wav_path.exists() and not overwrite:
        return {
            "item_id": item_id,
            "ytid": ytid,
            "wav_path": str(out_wav_path),
            "ok": True,
            "skipped": True,
            "error": None,
        }

    youtube_url = build_youtube_url(ytid)
    last_error = None

    for attempt in range(1, retry_count + 1):
        try:
            download_audio_clip(
                ytdlp_bin=ytdlp_bin,
                youtube_url=youtube_url,
                out_wav_path=out_wav_path,
                start_s=start_s,
                end_s=end_s,
                timeout_sec=timeout_sec,
                cookies_from_browser=cookies_from_browser,
                js_runtime=js_runtime,
                remote_components=remote_components,
                format_value=format_value,
            )

            return {
                "item_id": item_id,
                "ytid": ytid,
                "wav_path": str(out_wav_path),
                "ok": True,
                "skipped": False,
                "error": None,
            }

        except Exception as exc:
            last_error = str(exc)
            if attempt < retry_count:
                time.sleep(sleep_sec)

    return {
        "item_id": item_id,
        "ytid": ytid,
        "wav_path": str(out_wav_path),
        "ok": False,
        "skipped": False,
        "error": last_error,
    }


def save_failures(results: list[dict], output_path: Path) -> None:
    """Сохраняет ошибки скачивания."""
    failed = [
        {
            "item_id": item["item_id"],
            "ytid": item["ytid"],
            "wav_path": item["wav_path"],
            "error": item["error"],
        }
        for item in results
        if not item["ok"]
    ]

    if not failed:
        return

    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(failed, file, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    """Читает аргументы."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", type=Path, required=True)
    parser.add_argument("--wav-dir", type=Path, required=True)
    parser.add_argument("--timeout-sec", type=int, default=180)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--retry-count", type=int, default=3)
    parser.add_argument("--sleep-sec", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--cookies-from-browser", type=str, default="firefox")
    parser.add_argument("--js-runtime", type=str, default="deno")
    parser.add_argument("--remote-components", type=str, default="ejs:github")
    parser.add_argument("--format", type=str, default="18/bestaudio/best")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--yt-dlp-bin", type=str, default=os.getenv("YTDLP_BIN", "yt-dlp"))
    return parser.parse_args()


def main() -> None:
    """Запускает скачивание."""
    args = parse_args()

    if not args.csv_path.exists():
        save_musiccaps_csv(args.csv_path, split=args.split)

    ensure_dir(args.wav_dir)

    print(f"Читается CSV: {args.csv_path}")
    rows = read_rows(args.csv_path)

    if args.limit is not None:
        rows = rows[: args.limit]

    print(f"К скачиванию подготовлено элементов: {len(rows)}")
    print(f"Используется yt-dlp: {args.yt_dlp_bin}")

    results = []

    if args.workers <= 1:
        for row in tqdm(rows, desc="download", unit="item"):
            result = download_one_item(
                row=row,
                ytdlp_bin=args.yt_dlp_bin,
                wav_dir=args.wav_dir,
                timeout_sec=args.timeout_sec,
                overwrite=args.overwrite,
                retry_count=args.retry_count,
                sleep_sec=args.sleep_sec,
                cookies_from_browser=args.cookies_from_browser,
                js_runtime=args.js_runtime,
                remote_components=args.remote_components,
                format_value=args.format,
            )
            results.append(result)
            if not result["ok"]:
                print(f"\nОшибка скачивания: {result['item_id']}\n{result['error'][:500]}\n")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(
                    download_one_item,
                    row,
                    args.yt_dlp_bin,
                    args.wav_dir,
                    args.timeout_sec,
                    args.overwrite,
                    args.retry_count,
                    args.sleep_sec,
                    args.cookies_from_browser,
                    args.js_runtime,
                    args.remote_components,
                    args.format,
                )
                for row in rows
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="download", unit="item"):
                result = future.result()
                results.append(result)
                if not result["ok"]:
                    print(f"\nОшибка скачивания: {result['item_id']}\n{result['error'][:500]}\n")

    ok_count = sum(1 for item in results if item["ok"] and not item["skipped"])
    skipped_count = sum(1 for item in results if item["skipped"])
    fail_count = sum(1 for item in results if not item["ok"])

    failures_path = args.wav_dir.parent / "download_failures.json"
    save_failures(results, failures_path)

    print("\nИтог:")
    print(f"Успешно: {ok_count}")
    print(f"Пропущено: {skipped_count}")
    print(f"Ошибок: {fail_count}")

    if fail_count > 0:
        print(f"Ошибки сохранены в: {failures_path}")
        print("\nПервые ошибки:")
        failed_items = [item for item in results if not item["ok"]]
        for item in failed_items[:3]:
            error_preview = item["error"][:500] if item["error"] else "Неизвестная ошибка"
            print(f"- {item['item_id']}: {error_preview}")


if __name__ == "__main__":
    main()
import argparse
import getpass
import json
from pathlib import Path
from typing import Any, Optional

import soundfile as sf
import torch
from audiocraft.models import MusicGen

from common import coerce_structured_metadata, metadata_to_single_prompt, write_json


def parse_args() -> argparse.Namespace:
    """Читает аргументы."""
    parser = argparse.ArgumentParser()

    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--model-ref", type=str, default=None)
    source_group.add_argument("--xp-id", type=str, default=None)
    source_group.add_argument("--checkpoint-path", type=Path, default=None)

    parser.add_argument("--prompts-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--top-k", type=int, default=250)
    parser.add_argument("--top-p", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--cfg-coef", type=float, default=3.0)
    parser.add_argument("--extend-stride", type=float, default=5.0)
    parser.add_argument("--use-sampling", action="store_true")
    parser.add_argument("--progress", action="store_true")

    return parser.parse_args()


def read_prompts(path: Path) -> list[dict[str, Any]]:
    """Читает JSON с промптами."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Файл с промптами должен содержать список")

    normalized = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Элемент #{index} должен быть объектом")

        metadata = item.get("metadata", item)
        filename = item.get("filename", f"prompt_{index}.wav")

        normalized.append(
            {
                "filename": filename,
                "metadata": coerce_structured_metadata(metadata),
            }
        )

    return normalized


def choose_device(device_arg: Optional[str]) -> str:
    """Выбирает устройство."""
    if device_arg:
        return device_arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def save_audio(path: Path, wav: torch.Tensor, sample_rate: int) -> None:
    """Сохраняет wav."""
    path.parent.mkdir(parents=True, exist_ok=True)

    wav = wav.detach().cpu().float()
    if wav.dim() != 2:
        raise ValueError(f"Неожиданная форма тензора: {tuple(wav.shape)}")

    if wav.shape[0] == 1:
        array = wav.squeeze(0).numpy()
    else:
        array = wav.transpose(0, 1).numpy()

    sf.write(str(path), array, sample_rate)


def get_project_root() -> Path:
    """Возвращает корень проекта."""
    return Path(__file__).resolve().parent.parent


def resolve_dora_candidates(project_root: Path) -> list[Path]:
    """Возвращает возможные папки Dora."""
    import os

    candidates = []

    env_value = os.environ.get("HW4_DORA_DIR", "").strip()
    if env_value:
        candidates.append(Path(env_value).expanduser().resolve())

    candidates.append((project_root / "outputs" / "dora").resolve())

    user_name = getpass.getuser().strip() or "user"
    candidates.append(Path(f"/tmp/audiocraft_{user_name}").resolve())

    unique_candidates = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)

    return unique_candidates


def resolve_checkpoint_from_xp_id(xp_id: str, project_root: Path) -> Path:
    """Ищет checkpoint по xp id."""
    checked_paths = []

    for dora_dir in resolve_dora_candidates(project_root):
        checkpoint_path = dora_dir / "xps" / xp_id / "checkpoint.th"
        checked_paths.append(checkpoint_path)
        if checkpoint_path.exists():
            return checkpoint_path

    checked_text = "\n".join(str(path) for path in checked_paths)
    raise FileNotFoundError(
        "Не найден checkpoint для xp id.\n"
        f"xp_id: {xp_id}\n"
        f"Проверенные пути:\n{checked_text}"
    )


def extract_lm_state_dict(pkg: dict) -> dict:
    """Достаёт state_dict LM из Dora checkpoint."""
    if "best_state" in pkg and isinstance(pkg["best_state"], dict):
        best_state = pkg["best_state"]
        if "model" in best_state and isinstance(best_state["model"], dict):
            return best_state["model"]
        return best_state

    if "model" in pkg and isinstance(pkg["model"], dict):
        return pkg["model"]

    raise ValueError("Не удалось найти state_dict модели в checkpoint")


def build_model_from_checkpoint(
    checkpoint_path: Path,
    device: str,
) -> MusicGen:
    """Собирает MusicGen из Dora checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Не найден checkpoint: {checkpoint_path}")

    model = MusicGen.get_pretrained("facebook/musicgen-small", device=device)

    pkg = torch.load(checkpoint_path, map_location=device)
    state_dict = extract_lm_state_dict(pkg)

    missing, unexpected = model.lm.load_state_dict(state_dict, strict=False)

    if unexpected:
        raise RuntimeError(f"Неожиданные ключи в state_dict: {unexpected[:10]}")

    if missing:
        print(f"Предупреждение: отсутствуют ключи при загрузке: {missing[:10]}")

    return model


def load_model(args: argparse.Namespace, project_root: Path, device: str) -> MusicGen:
    """Загружает модель для генерации."""
    if args.model_ref is not None:
        print(f"Используется базовая модель: {args.model_ref}")
        return MusicGen.get_pretrained(args.model_ref, device=device)

    if args.xp_id is not None:
        checkpoint_path = resolve_checkpoint_from_xp_id(args.xp_id, project_root)
        print(f"Используется checkpoint из xp: {checkpoint_path}")
        return build_model_from_checkpoint(checkpoint_path, device)

    if args.checkpoint_path is not None:
        checkpoint_path = args.checkpoint_path.expanduser().resolve()
        print(f"Используется checkpoint: {checkpoint_path}")
        return build_model_from_checkpoint(checkpoint_path, device)

    raise ValueError("Не указан источник модели")


def main() -> None:
    """Запускает генерацию."""
    args = parse_args()

    project_root = get_project_root()
    device = choose_device(args.device)
    prompts = read_prompts(args.prompts_path.expanduser().resolve())
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args, project_root, device)

    max_duration = float(model.max_duration) if model.max_duration is not None else float(args.duration)
    safe_stride = min(float(args.extend_stride), max(1.0, max_duration - 1.0))

    model.set_generation_params(
        duration=args.duration,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        cfg_coef=args.cfg_coef,
        extend_stride=safe_stride,
        use_sampling=args.use_sampling,
    )

    prompt_texts = [metadata_to_single_prompt(item["metadata"]) for item in prompts]
    generated = model.generate(prompt_texts, progress=args.progress)

    for item, wav in zip(prompts, generated):
        filename = str(item["filename"]).strip()
        if not filename:
            raise ValueError("Пустое имя выходного файла")

        wav_path = output_dir / filename
        json_path = wav_path.with_suffix(".json")
        prompt_path = wav_path.with_suffix(".prompt.txt")

        save_audio(wav_path, wav, model.sample_rate)
        write_json(json_path, item["metadata"])
        prompt_path.write_text(
            metadata_to_single_prompt(item["metadata"]),
            encoding="utf-8",
        )

        print(f"Сохранён файл: {wav_path}")


if __name__ == "__main__":
    main()
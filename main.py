import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional


def load_env(env_path: Path) -> None:
    """Грузит переменные из .env."""
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')

        if key:
            os.environ[key] = value


def run_command(
    cmd: List[str],
    cwd: Optional[Path] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> None:
    """Запускает команду."""
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)

    print("\n>>> " + " ".join(cmd))
    subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=True,
        env=env,
    )


def env_path(name: str, default: str) -> Path:
    """Читает путь из env."""
    return Path(os.getenv(name, default)).expanduser().resolve()


def env_str(name: str, default: str) -> str:
    """Читает строку из env."""
    return os.getenv(name, default)


def ensure_dirs(paths: List[Path]) -> None:
    """Создаёт папки."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def prepare_runtime_env(project_root: Path) -> Dict[str, str]:
    """Готовит переменные окружения."""
    config_dir = env_path("HW4_AUDIOCRAFT_CONFIG_DIR", str(project_root / "configs"))
    dataset_root = env_path("HW4_AUDIOCRAFT_DATASET_ROOT", str(project_root / "data/audiocraft_dataset"))
    dora_dir = env_path("HW4_DORA_DIR", str(project_root / "outputs/dora"))
    wandb_project = env_str("WANDB_PROJECT", "musicproject")
    wandb_api_key = env_str("WANDB_API_KEY", "")
    ytdlp_bin = env_str("YTDLP_BIN", str(project_root / ".tools" / "yt-dlp"))

    env = {
        "HW4_AUDIOCRAFT_CONFIG_DIR": str(config_dir),
        "HW4_AUDIOCRAFT_DATASET_ROOT": str(dataset_root),
        "HW4_DORA_DIR": str(dora_dir),
        "WANDB_PROJECT": wandb_project,
        "YTDLP_BIN": ytdlp_bin,
    }

    if wandb_api_key:
        env["WANDB_API_KEY"] = wandb_api_key

    return env


def run_download(project_root: Path, limit: Optional[int]) -> None:
    """Скачивает аудио."""
    csv_path = env_path("MUSICCAPS_CSV", str(project_root / "data/musiccaps.csv"))
    wav_dir = env_path("WAV_DIR", str(project_root / "data/wav"))

    cookies_file = env_str("COOKIES_FILE", "").strip()
    cookies_from_browser = env_str("COOKIES_FROM_BROWSER", "").strip()
    js_runtime = env_str("JS_RUNTIME", "deno")
    remote_components = env_str("REMOTE_COMPONENTS", "ejs:github")
    format_value = env_str("YTDLP_FORMAT", "18/bestaudio/best")
    workers = env_str("DOWNLOAD_WORKERS", "2")
    retry_count = env_str("DOWNLOAD_RETRY_COUNT", "1")

    ensure_dirs([wav_dir])

    cmd = [
        sys.executable,
        str(project_root / "scripts" / "download_musiccaps.py"),
        "--csv-path",
        str(csv_path),
        "--wav-dir",
        str(wav_dir),
        "--js-runtime",
        js_runtime,
        "--remote-components",
        remote_components,
        "--format",
        format_value,
        "--workers",
        workers,
        "--retry-count",
        retry_count,
    ]

    if cookies_file:
        cmd.extend(["--cookies", cookies_file])
    elif cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])

    if limit is not None:
        cmd.extend(["--limit", str(limit)])

    run_command(cmd, cwd=project_root, extra_env=prepare_runtime_env(project_root))


def run_enrich(project_root: Path, limit: Optional[int]) -> None:
    """Делает enrichment metadata."""
    csv_path = env_path("MUSICCAPS_CSV", str(project_root / "data/musiccaps.csv"))
    wav_dir = env_path("WAV_DIR", str(project_root / "data/wav"))
    metadata_dir = env_path("METADATA_DIR", str(project_root / "data/metadata"))
    prompt_config_path = env_path("PROMPTS_CONFIG_PATH", str(project_root / "prompts/prompts.json"))
    base_url = env_str("OLLAMA_BASE_URL", "http://localhost:11434")
    model = env_str("OLLAMA_MODEL", "llama3.1:8b")

    ensure_dirs([metadata_dir])

    cmd = [
        sys.executable,
        str(project_root / "scripts" / "enrich_metadata.py"),
        "--csv-path",
        str(csv_path),
        "--wav-dir",
        str(wav_dir),
        "--metadata-dir",
        str(metadata_dir),
        "--prompt-config-path",
        str(prompt_config_path),
        "--base-url",
        base_url,
        "--model",
        model,
    ]

    if limit is not None:
        cmd.extend(["--limit", str(limit)])

    run_command(cmd, cwd=project_root, extra_env=prepare_runtime_env(project_root))


def run_build(project_root: Path) -> None:
    """Собирает manifests и train/valid."""
    wav_dir = env_path("WAV_DIR", str(project_root / "data/wav"))
    metadata_dir = env_path("METADATA_DIR", str(project_root / "data/metadata"))
    output_root = env_path("HW4_AUDIOCRAFT_DATASET_ROOT", str(project_root / "data/audiocraft_dataset"))

    ensure_dirs([output_root])

    run_command(
        [
            sys.executable,
            str(project_root / "scripts" / "build_manifest.py"),
            "--wav-dir",
            str(wav_dir),
            "--metadata-dir",
            str(metadata_dir),
            "--output-root",
            str(output_root),
        ],
        cwd=project_root,
        extra_env=prepare_runtime_env(project_root),
    )


def run_train(
    project_root: Path,
    lr: float,
    epochs: int,
    batch_size: int,
    wandb_name: str,
) -> None:
    """Запускает обучение через dora."""
    audiocraft_dir = env_path("AUDIOCRAFT_DIR", str(project_root / "audiocraft"))
    runtime_env = prepare_runtime_env(project_root)
    wandb_project = env_str("WANDB_PROJECT", "musicproject")

    cmd = [
        "dora",
        "run",
        "solver=musicgen/musicgen_base_32khz",
        "conditioner=text2music_structured",
        "dset=audio/musiccaps_structured",
        "continue_from=//pretrained/facebook/musicgen-small",
        "model/lm/model_scale=small",
        "autocast=true",
        f"dataset.batch_size={batch_size}",
        f"optim.lr={lr}",
        "schedule.cosine.warmup=100",
        f"optim.epochs={epochs}",
        "logging.log_tensorboard=true",
        "logging.log_wandb=true",
        "wandb.with_media_logging=true",
        f"wandb.project={wandb_project}",
        f"wandb.name={wandb_name}",
        "tensorboard.name=hw4-finetune",
        "tensorboard.sub_dir=tensorboard",
        "optim.optimizer=adamw",
        "optim.max_norm=3",
        "optim.updates_per_epoch=1000",
        "dataset.segment_duration=10",
    ]

    run_command(cmd, cwd=audiocraft_dir, extra_env=runtime_env)


def run_infer(
    project_root: Path,
    model_ref: Optional[str],
    xp_id: Optional[str],
    checkpoint_path: Optional[Path],
    duration: float,
) -> None:
    """Запускает инференс."""
    prompts_path = env_path("TEST_PROMPTS_PATH", str(project_root / "prompts/test_prompts.json"))
    output_dir = env_path("INFER_OUTPUT_DIR", str(project_root / "outputs/test_generations"))

    ensure_dirs([output_dir])

    cmd = [
        sys.executable,
        str(project_root / "scripts" / "run_inference.py"),
        "--prompts-path",
        str(prompts_path),
        "--output-dir",
        str(output_dir),
        "--duration",
        str(duration),
        "--extend-stride",
        "5",
        "--use-sampling",
    ]

    if model_ref is not None:
        cmd.extend(["--model-ref", model_ref])
    elif xp_id is not None:
        cmd.extend(["--xp-id", xp_id])
    elif checkpoint_path is not None:
        cmd.extend(["--checkpoint-path", str(checkpoint_path)])
    else:
        raise ValueError("Нужно указать --model-ref, --xp-id или --checkpoint-path")

    run_command(
        cmd,
        cwd=project_root,
        extra_env=prepare_runtime_env(project_root),
    )


def parse_args() -> argparse.Namespace:
    """Читает аргументы."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["download", "enrich", "build", "train", "infer", "all"])
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--wandb-name", type=str, default="musicgen-small-finetune")
    parser.add_argument("--model-ref", type=str, default=None)
    parser.add_argument("--xp-id", type=str, default=None)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    """Запускает пайплайн."""
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    load_env(args.env_file)

    if args.action == "download":
        run_download(project_root, args.limit)
        return

    if args.action == "enrich":
        run_enrich(project_root, args.limit)
        return

    if args.action == "build":
        run_build(project_root)
        return

    if args.action == "train":
        run_train(project_root, args.lr, args.epochs, args.batch_size, args.wandb_name)
        return

    if args.action == "infer":
        run_infer(
            project_root=project_root,
            model_ref=args.model_ref,
            xp_id=args.xp_id,
            checkpoint_path=args.checkpoint_path,
            duration=args.duration,
        )
        return

    run_download(project_root, args.limit)
    run_enrich(project_root, args.limit)
    run_build(project_root)
    run_train(project_root, args.lr, args.epochs, args.batch_size, args.wandb_name)
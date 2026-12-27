"""Pre-download RoadVLA pretrained backbones into the Hugging Face cache."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from models.revisions import REVISIONS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--vision", default="google/siglip-base-patch16-224")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--token", default=None, help="Hugging Face token; prefer HF_TOKEN env var")
    parser.add_argument("--qwen-only", action="store_true")
    parser.add_argument("--vision-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError("huggingface_hub is installed with transformers") from error
    token = args.token or os.environ.get("HF_TOKEN")
    models = []
    if not args.vision_only:
        models.append(args.qwen)
    if not args.qwen_only:
        models.append(args.vision)
    for model in models:
        print(f"Downloading {model} ...")
        path = snapshot_download(
            repo_id=model,
            revision=REVISIONS.get(model),
            cache_dir=str(args.cache_dir) if args.cache_dir else None,
            token=token,
        )
        print(f"  cached at {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run `python -m cloud_research --help`. All expensive imports are lazy."""
import argparse
import json
import os
import sys
from pathlib import Path


def main(argv=None):
    # Upstream logs contain Unicode symbols, including on Windows redirected consoles.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="DeepResearch evidence QA: prepare -> SFT -> GRPO -> evaluate -> research")
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="Download model files without training")
    dl.add_argument("--provider", choices=["modelscope", "huggingface"], default="modelscope")
    dl.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    dl.add_argument("--revision", default=None)
    dl.add_argument("--output", required=True)
    prep = sub.add_parser("prepare", help="Download/validate/split HotpotQA and budget prompts")
    prep.add_argument("--source", choices=["modelscope", "huggingface", "local"], default="modelscope")
    prep.add_argument("--revision", default=None)
    prep.add_argument("--raw-cache", default="data/raw")
    prep.add_argument("--model", required=True)
    prep.add_argument("--train-file")
    prep.add_argument("--validation-file")
    prep.add_argument("--output", required=True)
    prep.add_argument("--sizes", type=int, nargs=4, default=[5000, 1000, 500, 500], metavar=("SFT", "GRPO", "DEV", "TEST"))
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--max-prompt-tokens", type=int, default=1536)
    train = sub.add_parser("train", help="Explicitly launch GPU training; not run during development")
    train.add_argument("stage", choices=["sft", "grpo"])
    train.add_argument("--config", default="configs/cloud/default.json")
    train.add_argument("--model", required=True)
    train.add_argument("--data", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--sft-adapter")
    train.add_argument("--resume", help="Full checkpoint directory, e.g. outputs/sft/checkpoint-25")
    train.add_argument("--swanlab-mode", choices=["cloud", "offline"], default="cloud")
    ev = sub.add_parser("evaluate", help="Evaluate one stage on the same held-out test rows")
    ev.add_argument("--model", required=True)
    ev.add_argument("--adapter")
    ev.add_argument("--data", required=True)
    ev.add_argument("--name", required=True, choices=["base", "sft", "grpo"])
    ev.add_argument("--output", required=True)
    ev.add_argument("--limit", type=int)
    ev.add_argument("--max-new-tokens", type=int, default=256)
    ev.add_argument("--swanlab-mode", choices=["cloud", "offline"], default="cloud")
    research = sub.add_parser("research", help="Use upstream DAG + local evidence model")
    research.add_argument("--query", required=True)
    research.add_argument("--model")
    research.add_argument("--adapter")
    research.add_argument("--search", choices=["local", "bocha"], default="local")
    research.add_argument("--corpus", default="examples/corpus.jsonl")
    research.add_argument("--output", default="outputs/research")
    research.add_argument("--max-prompt-tokens", type=int, default=1536)
    research.add_argument("--mock", action="store_true", help="CPU-only wiring demonstration, no real model")
    research.add_argument("--full-agent", action="store_true", help="Enable original memory, compression and Red/Blue modules")
    research.add_argument("--embedding-model")
    exp = sub.add_parser("export", help="Merge adapter into a full base on CPU; needs host RAM")
    exp.add_argument("--model", required=True)
    exp.add_argument("--adapter", required=True)
    exp.add_argument("--output", required=True)
    sub.add_parser("check", help="Check dependency versions, GPU, and config without training")
    args = parser.parse_args(argv)
    if args.command == "download":
        from .io import write_json
        out = Path(args.output)
        if args.provider == "modelscope":
            from modelscope import snapshot_download
            path = snapshot_download(args.model_id, revision=args.revision or "master", local_dir=str(out))
        else:
            from huggingface_hub import snapshot_download
            path = snapshot_download(args.model_id, revision=args.revision, local_dir=str(out))
        write_json(out / "download_source.json", dict(provider=args.provider, model_id=args.model_id,
                                                       requested_revision=args.revision, path=str(path)))
        print(str(Path(path).resolve()))
    elif args.command == "prepare":
        # Tokenization needs no model backend. Avoid importing CUDA PyTorch into
        # memory-limited CPU-only preprocessing containers.
        for variable in ("USE_TORCH", "USE_TF", "USE_FLAX"):
            os.environ[variable] = "0"
        print("Tokenizer-only preprocessing: model backends intentionally disabled; no GPU required.", flush=True)
        from .data import prepare
        prepare(args)
    elif args.command in {"train", "evaluate", "export"}:
        from . import train as training
        getattr(training, args.command)(args)
    elif args.command == "research":
        from .agent import research as run
        run(args)
    elif args.command == "check":
        import importlib.metadata
        import torch
        result = {name: importlib.metadata.version(name) for name in
                  ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "swanlab", "bitsandbytes")}
        result.update(python=sys.version, cuda_available=torch.cuda.is_available(), torch_cuda=torch.version.cuda)
        if torch.cuda.is_available():
            result.update(gpu=torch.cuda.get_device_name(), gpu_gib=torch.cuda.get_device_properties(0).total_memory / 2**30)
        print(json.dumps(result, indent=2))
        if not result["cuda_available"]:
            print("No CUDA: CPU tests/mock are available, GPU training is unavailable.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)

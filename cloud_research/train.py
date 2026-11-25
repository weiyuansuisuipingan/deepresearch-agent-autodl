"""SFT / GRPO entrypoints. Importing this module never starts training."""
import json
import os
from pathlib import Path

from .data import verified_rows
from .io import read_json, sha256, write_json
from .model import load_model, model_identity
from .schema import answer_reward, citation_reward, format_reward


def sft_feature(row, tokenizer, max_length):
    prompt_ids = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)
    all_ids = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=True,
                                            add_generation_prompt=False)
    if all_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat template is not prefix-compatible; refusing incorrect loss masking")
    if len(all_ids) > max_length or len(all_ids) <= len(prompt_ids):
        return None
    return dict(input_ids=all_ids, attention_mask=[1] * len(all_ids),
                labels=[-100] * len(prompt_ids) + all_ids[len(prompt_ids):])


class CompletionCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, features):
        import torch
        length = max(len(f["input_ids"]) for f in features)
        batch = {}
        for key, padding in (("input_ids", self.pad_id), ("attention_mask", 0), ("labels", -100)):
            batch[key] = torch.tensor([f[key] + [padding] * (length - len(f[key])) for f in features], dtype=torch.long)
        return batch


def init_tracking(name, mode="cloud"):
    import swanlab
    # Require an explicit key so unattended jobs cannot hang on an interactive login.
    if mode == "cloud" and not os.environ.get("SWANLAB_API_KEY"):
        raise RuntimeError("Set SWANLAB_API_KEY before running (read -s in README); cloud logging is required by default")
    return swanlab.init(project=os.getenv("SWANLAB_PROJECT", "deepresearch-agent-autodl"),
                        experiment_name=name, mode=mode)


def train(args):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    from swanlab.integration.transformers import SwanLabCallback
    import swanlab

    cfg = read_json(args.config)
    stage = args.stage
    if stage == "grpo" and not args.sft_adapter:
        raise ValueError("GRPO requires --sft-adapter from the completed SFT stage")
    out = Path(args.output)
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError("Output is not empty; use --resume checkpoint-directory or a new --output")
    rows, manifest = verified_rows(args.data, stage)
    dev, _ = verified_rows(args.data, "dev")
    if manifest["max_prompt_tokens"] > cfg["max_prompt_tokens"]:
        raise ValueError("Prepared data prompt budget exceeds config; prepare a new dataset for this profile")
    if manifest["tokenizer_sha256"] != sha256(Path(args.model) / "tokenizer_config.json"):
        raise ValueError("Prepared data tokenizer differs from model tokenizer")
    if args.resume:
        resume = Path(args.resume)
        if not (resume / "trainer_state.json").is_file() or not (resume / "optimizer.pt").is_file():
            raise ValueError("Resume requires a full Trainer checkpoint, not final/ adapter weights")
        previous = read_json(resume / "cloud_metadata.json")
        if previous["stage"] != stage or previous["config"] != cfg or previous["data_manifest"] != manifest:
            raise ValueError("Checkpoint stage/config/dataset differs from this run")
    set_seed(cfg["seed"])
    # For resumed runs load the checkpoint adapter before Trainer restores optimizer/RNG.
    adapter = args.resume or (args.sft_adapter if stage == "grpo" else None)
    model, tokenizer, dtype = load_model(args.model, adapter, trainable=True)
    if adapter is None:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM", bias="none"))
    if not any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("No trainable adapter parameters")
    model.print_trainable_parameters()
    metadata = dict(stage=stage, base_identity=model_identity(args.model), data_manifest=manifest,
                    config=cfg, parent_adapter=str(args.sft_adapter) if args.sft_adapter else None)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "cloud_metadata.json", metadata)

    class CheckpointMetadata(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            write_json(checkpoint / "cloud_metadata.json", metadata)
            tokenizer.save_pretrained(checkpoint)

        def on_log(self, args, state, control, **kwargs):
            swanlab.log({"system/peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                         "system/allocated_gib": torch.cuda.memory_allocated() / 2**30}, step=state.global_step)

    common = dict(output_dir=str(out), per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg[stage]["gradient_accumulation_steps"],
        learning_rate=cfg[stage]["learning_rate"], max_steps=cfg[stage]["max_steps"],
        warmup_ratio=.05, logging_steps=1, save_steps=cfg["save_steps"], save_total_limit=2,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        optim="adamw_torch", report_to="none", seed=cfg["seed"], data_seed=cfg["seed"],
        save_only_model=False, dataloader_num_workers=0)
    init_tracking(f"{stage}-{out.name}", args.swanlab_mode)
    swanlab.config.update({"stage": stage, "profile": cfg, "dataset": manifest["source"]})
    callbacks = [SwanLabCallback(), CheckpointMetadata()]
    try:
        if stage == "sft":
            def encode(samples):
                features = [sft_feature(r, tokenizer, cfg["max_length"]) for r in samples]
                kept = [f for f in features if f is not None]
                print(f"SFT length filter: {len(samples)} -> {len(kept)}")
                if not kept:
                    raise ValueError("No complete SFT targets fit max_length")
                return Dataset.from_list(kept)
            training = SFTConfig(**common, max_length=cfg["max_length"], packing=False,
                completion_only_loss=False, dataset_kwargs={"skip_prepare_dataset": True},
                eval_strategy="steps", eval_steps=cfg["save_steps"])
            trainer = SFTTrainer(model=model, args=training, processing_class=tokenizer,
                train_dataset=encode(rows), eval_dataset=encode(dev),
                data_collator=CompletionCollator(tokenizer.pad_token_id), callbacks=callbacks)
        else:
            # Only prompt is passed into generation. Labels are additional reward-only columns.
            def grpo_dataset(samples):
                return Dataset.from_list([{k: r[k] for k in ("prompt", "answer", "gold_ids", "valid_ids")} for r in samples])
            group = cfg["grpo"]["num_generations"]
            if group < 2 or common["gradient_accumulation_steps"] % group:
                raise ValueError("Single-GPU generation batch must be divisible by num_generations >= 2")
            tokenizer.padding_side = "left"
            training = GRPOConfig(**common, num_generations=group, use_vllm=False,
                max_completion_length=cfg["max_completion_tokens"], beta=0., loss_type="grpo",
                reward_weights=[.6, .3, .1], remove_unused_columns=False,
                eval_strategy="no", temperature=.8, log_completions=False)
            trainer = GRPOTrainer(model=model, args=training, processing_class=tokenizer,
                train_dataset=grpo_dataset(rows), reward_funcs=[answer_reward, citation_reward, format_reward],
                callbacks=callbacks)
        result = trainer.train(resume_from_checkpoint=args.resume or None)
        trainer.save_state()
        trainer.save_model(str(out / "final"))
        tokenizer.save_pretrained(out / "final")
        write_json(out / "final" / "cloud_metadata.json", metadata)
        write_json(out / "train_metrics.json", result.metrics)
        print("Finished. Evaluate final/ with the held-out test split; this is not an automatic quality guarantee.")
    finally:
        swanlab.finish()


def evaluate(args):
    import swanlab
    from .model import EvidenceAnswerer
    from .schema import score_prediction
    rows, manifest = verified_rows(args.data, "test")
    if args.limit:
        rows = rows[:args.limit]
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    answerer = EvidenceAnswerer(args.model, args.adapter, manifest["max_prompt_tokens"], args.max_new_tokens)
    init_tracking(f"eval-{args.name}", args.swanlab_mode)
    predictions, totals = [], {}
    try:
        for index, row in enumerate(rows, 1):
            text = answerer.generate_prompt(row["prompt"])
            scores = score_prediction(text, row["answer"], row["gold_ids"], row["valid_ids"])
            predictions.append(dict(id=row["id"], prediction=text, scores=scores))
            for k, v in scores.items():
                totals[k] = totals.get(k, 0.) + v
            swanlab.log({f"running/{k}": v / index for k, v in totals.items()}, step=index)
        metrics = {k: v / len(rows) for k, v in totals.items()}
        metrics["gold_coverage"] = sum(r["gold_coverage"] for r in rows) / len(rows)
        swanlab.log({f"test/{k}": v for k, v in metrics.items()})
        from .io import write_rows
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        write_rows(output / "predictions.jsonl", predictions)
        write_json(output / "metrics.json", dict(name=args.name, count=len(rows), metrics=metrics,
            manifest_sha256=sha256(Path(args.data) / "manifest.json"),
            adapter=str(args.adapter), max_new_tokens=args.max_new_tokens))
        print(json.dumps(metrics, indent=2))
    finally:
        swanlab.finish()


def export(args):
    """Merge on CPU in full precision, never merge into a quantized base."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from .model import validate_adapter
    metadata = validate_adapter(args.adapter, args.model)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Export output must be empty")
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, device_map="cpu")
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(output, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model, local_files_only=True).save_pretrained(output)
    write_json(output / "cloud_metadata.json", metadata)

"""Local models, validated adapter identity, and identical train/inference prompts."""
import threading
from pathlib import Path

from .io import read_json, sha256
from .schema import fit_evidence, make_prompt, parse_prediction


def model_identity(model_path):
    path = Path(model_path)
    return {name: sha256(path / name) for name in ("config.json", "tokenizer_config.json", "tokenizer.json")}


def validate_adapter(adapter, model_path):
    path = Path(adapter)
    if not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Adapter directory missing adapter_config.json: {path}")
    if not any((path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        raise FileNotFoundError(f"Adapter weights missing: {path}")
    metadata = read_json(path / "cloud_metadata.json")
    if metadata["base_identity"] != model_identity(model_path):
        raise ValueError("Adapter/base model identity mismatch")
    return metadata


def load_model(model_path, adapter=None, trainable=False, quantized=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required; this command never falls back to CPU training")
    if trainable and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This pinned TRL QLoRA path requires BF16 support; use an Ampere-or-newer GPU")
    if adapter:
        validate_adapter(adapter, model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" if not trainable else "right"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kwargs = dict(local_files_only=True, torch_dtype=dtype, device_map={"": torch.cuda.current_device()},
                  attn_implementation="sdpa")
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if trainable:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.config.use_cache = False
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return model, tokenizer, dtype


class EvidenceAnswerer:
    def __init__(self, model_path, adapter=None, max_prompt_tokens=1536, max_new_tokens=256):
        self.model, self.tokenizer, self.dtype = load_model(model_path, adapter)
        self.model.eval()
        self.max_prompt_tokens = max_prompt_tokens
        self.max_new_tokens = max_new_tokens
        # Worker Agents share one GPU; concurrent model.generate is serialized.
        self.lock = threading.Lock()

    def generate_prompt(self, prompt, base=False, budget=None, max_new_tokens=None):
        import torch
        text = self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        if inputs.input_ids.shape[1] > (budget or self.max_prompt_tokens):
            raise ValueError("Prepared prompt exceeds inference budget; do not truncate silently")
        from contextlib import nullcontext
        with self.lock, torch.inference_mode():
            context = self.model.disable_adapter() if base and hasattr(self.model, "disable_adapter") else nullcontext()
            with context:
                output = self.model.generate(**inputs, max_new_tokens=max_new_tokens or self.max_new_tokens,
                                             do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    def answer(self, question, evidence):
        visible = fit_evidence(question, evidence, self.tokenizer, self.max_prompt_tokens)
        if not visible:
            raise ValueError("No evidence fits the configured token budget")
        text = self.generate_prompt(make_prompt(question, visible))
        obj = parse_prediction(text)
        if obj is None:
            raise ValueError(f"Model did not produce the required JSON: {text[:250]}")
        valid = {e["id"] for e in visible}
        if set(obj["citations"]) - valid:
            raise ValueError("Model invented an evidence ID")
        if obj["answer"].strip() and not obj["citations"]:
            raise ValueError("Model returned an answer without citations")
        return {**obj, "evidence": visible, "raw": text}

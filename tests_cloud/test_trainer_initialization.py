"""Construct real trainers with tiny random CPU models; never call train()."""
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="optional CPU torch dependency")


def test_real_sft_and_grpo_initialization_without_training(tmp_path):
    pytest.importorskip("trl")
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    from cloud_research.train import CompletionCollator
    from cloud_research.schema import answer_reward, citation_reward, format_reward

    backend = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "hello": 3, "world": 4}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]")
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=5, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        eos_token_id=2, pad_token_id=1, bos_token_id=2))
    model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    sft = SFTTrainer(model=model, processing_class=tokenizer,
        args=SFTConfig(output_dir=str(tmp_path / "sft"), use_cpu=True, bf16=False, report_to="none",
            dataset_kwargs={"skip_prepare_dataset": True}, completion_only_loss=False),
        train_dataset=Dataset.from_list([{"input_ids": [3, 4, 2], "labels": [-100, 4, 2], "attention_mask": [1, 1, 1]}]),
        data_collator=CompletionCollator(tokenizer.pad_token_id))
    assert sft.train_dataset[0]["labels"] == [-100, 4, 2]
    # Verify PEFT save/load continuation rather than attaching a fresh adapter to the base.
    adapter = tmp_path / "adapter"
    sft.save_model(str(adapter))
    from peft import PeftModel
    continuation = PeftModel.from_pretrained(Qwen2ForCausalLM(model.config), adapter, is_trainable=True)
    grpo = GRPOTrainer(model=continuation, processing_class=tokenizer,
        args=GRPOConfig(output_dir=str(tmp_path / "grpo"), use_cpu=True, bf16=False, report_to="none",
            per_device_train_batch_size=1, gradient_accumulation_steps=4, num_generations=2,
            use_vllm=False, reward_weights=[.6, .3, .1], beta=0., remove_unused_columns=False),
        train_dataset=Dataset.from_list([{"prompt": "hello", "answer": "world", "gold_ids": ["E1"], "valid_ids": ["E1"]}]),
        reward_funcs=[answer_reward, citation_reward, format_reward])
    assert grpo.model is continuation
    assert any(p.requires_grad for p in grpo.model.parameters())
    assert set(grpo.train_dataset.column_names) == {"prompt", "answer", "gold_ids", "valid_ids"}

"""Optional real-library checks: tiny random models, no training or downloads."""
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="optional CPU torch dependency")


def test_pinned_trainers_and_collator_contract(tmp_path):
    pytest.importorskip("trl")
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    from cloud_research.train import CompletionCollator
    assert SFTTrainer and GRPOTrainer
    sft = SFTConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to="none",
                    dataset_kwargs={"skip_prepare_dataset": True}, completion_only_loss=False)
    grpo = GRPOConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to="none",
                      per_device_train_batch_size=1, gradient_accumulation_steps=4,
                      num_generations=2, use_vllm=False, reward_weights=[.6, .3, .1], beta=0.)
    assert sft.dataset_kwargs["skip_prepare_dataset"] and grpo.num_generations == 2
    batch = CompletionCollator(9)([
        {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]},
        {"input_ids": [1], "attention_mask": [1], "labels": [-100]}])
    assert batch["input_ids"].tolist() == [[1, 2], [1, 9]]
    assert batch["labels"].tolist() == [[-100, 2], [-100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1], [1, 0]]

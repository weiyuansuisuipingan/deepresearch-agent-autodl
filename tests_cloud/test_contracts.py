import asyncio
import copy
import json
from itertools import combinations

import pytest

from cloud_research.data import normalize_row, partition, prepare_record, unique_rows, verified_rows
from cloud_research.io import RawJsonRows, sha256, write_json, write_rows
from cloud_research.model import model_identity, validate_adapter
from cloud_research.schema import (answer_f1, answer_reward, citation_reward, fit_evidence,
                                   format_reward, make_prompt, parse_prediction, score_prediction)
from cloud_research.train import sft_feature


def raw(index=0):
    return {"_id": f"id-{index}", "question": f"Which city contains the university of person {index}?",
            "answer": "Northbridge", "context": [["Person", ["Mira studied at Cedar University."]],
                ["University", ["Cedar University is located in Northbridge."]], ["Noise", ["Orion is a star."]]],
            "supporting_facts": [["Person", 0], ["University", 0]]}


class TinyTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        text = "".join(m["role"] + ":" + m["content"] + "|" for m in messages)
        if add_generation_prompt:
            text += "assistant:"
        return list(text.encode()) if tokenize else text


def test_sources_normalize_identically():
    first = raw()
    second = copy.deepcopy(first)
    second["id"] = second.pop("_id")
    second["context"] = {"title": [x[0] for x in first["context"]], "sentences": [x[1] for x in first["context"]]}
    second["supporting_facts"] = {"title": ["Person", "University"], "sent_id": [0, 0]}
    assert normalize_row(first) == normalize_row(second)
    second["context"] = json.dumps(second["context"])
    assert normalize_row(first) == normalize_row(second)


@pytest.mark.parametrize("field", ["answer", "supporting_facts", "context", "_id"])
def test_reject_missing_labels(field):
    value = raw()
    del value[field]
    with pytest.raises((ValueError, TypeError)):
        normalize_row(value)


def test_reject_unresolvable_support():
    value = raw()
    value["supporting_facts"][0][1] = 90
    with pytest.raises(ValueError, match="resolve"):
        normalize_row(value)


def test_blank_sentence_preserves_original_indices():
    value = raw()
    value["context"][0][1].insert(0, "")
    value["supporting_facts"][0][1] = 1
    assert normalize_row(value)["evidence"][0]["sentence_index"] == 1


def test_disjoint_seeded_splits_and_overlap_removal():
    train = [raw(i) for i in range(20)]
    dev = [raw(i) for i in range(18, 26)]
    parts = partition(train + [raw(0)], dev, (5, 3, 2, 3))
    assert parts == partition(train, dev, (5, 3, 2, 3))
    for a, b in combinations(parts.values(), 2):
        assert not {r["id"] for r in a} & {r["id"] for r in b}
        assert not {r["question"] for r in a} & {r["question"] for r in b}
    assert not {r["id"] for name in ("sft", "grpo", "dev") for r in parts[name]} & {r["_id"] for r in dev}
    with pytest.raises(ValueError, match="Insufficient"):
        partition(train, dev)


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_streaming_partition_preserves_original_sampling(seed, tmp_path, monkeypatch):
    import random
    import cloud_research.data as data
    from cloud_research.schema import normalize_answer
    train_raw = [raw(i) for i in range(60)] + [raw(2), raw(8)]
    validation_raw = [raw(i) for i in range(50, 70)] + [raw(51)]
    # Prior algorithm is the reference for exact IDs, order, and normalized content.
    old_train, old_val = unique_rows(train_raw), unique_rows(validation_raw)
    held_ids = {r["id"] for r in old_val}
    held_q = {normalize_answer(r["question"]) for r in old_val}
    old_train = [r for r in old_train if r["id"] not in held_ids and normalize_answer(r["question"]) not in held_q]
    rng = random.Random(seed)
    rng.shuffle(old_train)
    rng.shuffle(old_val)
    expected = dict(sft=old_train[:5], grpo=old_train[5:8], dev=old_train[8:10], test=old_val[:4])
    write_json(tmp_path / "train.json", train_raw)
    write_rows(tmp_path / "validation.jsonl", validation_raw)
    calls = []
    original = data.normalize_row
    def record_normalization(row):
        calls.append(row["_id"])
        return original(row)
    monkeypatch.setattr(data, "normalize_row", record_normalization)
    actual = partition(RawJsonRows(tmp_path / "train.json"), RawJsonRows(tmp_path / "validation.jsonl"), (5, 3, 2, 4), seed)
    assert actual == expected
    assert len(calls) <= 14 + 64  # Only a sampled candidate window expands evidence.
    assert len(calls) < len(train_raw) + len(validation_raw)


def test_raw_json_stream_bom_and_invalid_root(tmp_path):
    path = tmp_path / "rows.json"
    path.write_text(json.dumps([raw(1)]), encoding="utf-8-sig")
    source = RawJsonRows(path)
    assert list(source) == list(source) == [raw(1)]
    path.write_text('{"not":"an array"}', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON array"):
        list(RawJsonRows(path))


def test_partition_rejects_one_shot_iterators():
    with pytest.raises(ValueError, match="replayable"):
        partition(iter([raw(i) for i in range(10)]), [raw(20)], (1, 1, 1, 1))


def test_invalid_annotations_are_audited_and_replaced_deterministically():
    train = [raw(i) for i in range(30)]
    validation = [raw(i) for i in range(40, 50)]
    train[3]["supporting_facts"][0][1] = 999
    validation[2]["supporting_facts"][0][1] = 999
    audit = {}
    parts = partition(train, validation, (5, 3, 2, 4), audit=audit)
    assert {r["id"] for r in audit["rejected_candidates"]} == {"id-3", "id-42"}
    assert [len(parts[k]) for k in ["sft", "grpo", "dev", "test"]] == [5, 3, 2, 4]
    assert not {"id-3", "id-42"} & {r["id"] for rows in parts.values() for r in rows}
    assert parts == partition(train, validation, (5, 3, 2, 4), audit={})
    with pytest.raises(ValueError, match="resolve"):
        partition(train, validation, (5, 3, 2, 4))


def test_prompt_does_not_use_reference_labels():
    row = normalize_row(raw())
    first = prepare_record(row, TinyTokenizer(), 5000)
    row["answer"] = "SECRET_LABEL"
    row["gold_ids"] = ["E3"]
    second = prepare_record(row, TinyTokenizer(), 5000)
    assert first["prompt"] == second["prompt"]
    assert "SECRET_LABEL" not in json.dumps(second["prompt"])
    assert first["completion"] != second["completion"]


def test_budget_selection_is_gold_blind_and_whole_sentence():
    row = normalize_row(raw())
    tok = TinyTokenizer()
    empty_size = len(tok.apply_chat_template(make_prompt(row["question"], []), add_generation_prompt=True))
    selected = fit_evidence(row["question"], row["evidence"], tok, empty_size+85)
    assert selected
    assert all(e in row["evidence"] for e in selected)
    assert len(tok.apply_chat_template(make_prompt(row["question"], selected), add_generation_prompt=True)) <= empty_size+85
    assert prepare_record(row, tok, empty_size+85) is None
    test_row = prepare_record(row, tok, empty_size+85, require_all_gold=False)
    assert test_row is not None and test_row["gold_coverage"] < 1
    with pytest.raises(ValueError, match="budget"):
        fit_evidence(row["question"], row["evidence"], tok, 2)


def test_only_completion_receives_sft_loss():
    row = prepare_record(normalize_row(raw()), TinyTokenizer(), 5000)
    feat = sft_feature(row, TinyTokenizer(), 6000)
    n = len(TinyTokenizer().apply_chat_template(row["prompt"], add_generation_prompt=True))
    assert feat["labels"][:n] == [-100] * n
    assert feat["labels"][n:] == feat["input_ids"][n:]
    assert feat["labels"][n:]
    assert sft_feature(row, TinyTokenizer(), 3) is None


@pytest.mark.parametrize("text", ["not JSON", "[]", '{"answer":1,"citations":[]}',
                                '{"answer":"a","citations":[1]}', '{"answer":"a"}',
                                '```json\n{"answer":"a","citations":[]}\n```'])
def test_invalid_json_scores_zero(text):
    assert parse_prediction(text) is None
    assert score_prediction(text, "a", ["E1"], ["E1"])["reward"] == 0


def test_reward_weights_and_invalid_ids():
    perfect = '{"answer":"Northbridge","citations":["E1","E2"]}'
    assert score_prediction(perfect, "Northbridge", ["E1", "E2"], ["E1", "E2"])["reward"] == pytest.approx(1)
    invalid = '{"answer":"Northbridge","citations":["E999"]}'
    score = score_prediction(invalid, "Northbridge", ["E1"], ["E1"])
    assert score["citation_f1"] == 0 and score["invalid_citations"] == 1
    extra = '{"answer":"Northbridge","citations":["E1","E999"]}'
    assert score_prediction(extra, "Northbridge", ["E1"], ["E1"])["citation_f1"] == pytest.approx(2/3)
    kwargs = dict(completions=[[{"role": "assistant", "content": perfect}]], answer=["Northbridge"],
                  gold_ids=[["E1", "E2"]], valid_ids=[["E1", "E2"]])
    assert answer_reward(**kwargs) == citation_reward(**kwargs) == format_reward(**kwargs) == [1]
    assert answer_f1("yes", "yes no") == 0


def test_data_checksum_rejects_edits(tmp_path):
    path = tmp_path / "sft.jsonl"
    write_rows(path, [{"id": "a"}])
    write_json(tmp_path / "manifest.json", {"splits": {"sft": {"sha256": sha256(path)}}})
    assert verified_rows(tmp_path, "sft")[0] == [{"id": "a"}]
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        verified_rows(tmp_path, "sft")


def test_adapter_paths_and_identity(tmp_path):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        write_json(base / name, {"base": "test"})
    with pytest.raises(FileNotFoundError, match="adapter_config"):
        validate_adapter(adapter, base)
    write_json(adapter / "adapter_config.json", {})
    (adapter / "adapter_model.safetensors").write_bytes(b"test-only")
    write_json(adapter / "cloud_metadata.json", {"base_identity": model_identity(base)})
    validate_adapter(adapter, base)
    write_json(base / "config.json", {"base": "different"})
    with pytest.raises(ValueError, match="mismatch"):
        validate_adapter(adapter, base)


def test_actual_upstream_dag_with_mock_evidence_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    from cloud_research.agent import LocalSearch, MockAnswerer, MockPolicy, run_research
    corpus = tmp_path / "corpus.jsonl"
    write_rows(corpus, [{"title": "Demo", "text": "Mira studied at Cedar University.", "url": "local:demo"}])
    report = asyncio.run(run_research("Where did Mira study?", MockAnswerer(), LocalSearch(corpus), MockPolicy(), tmp_path / "run"))
    assert report.content
    trace = json.loads((tmp_path / "run" / "evidence_trace.json").read_text(encoding="utf-8"))
    assert {r["task_id"] for r in trace} == {"find", "check"}
    assert all("result" in t for t in trace)


def test_inference_rejects_hallucinated_citation(monkeypatch):
    from cloud_research.model import EvidenceAnswerer
    answerer = object.__new__(EvidenceAnswerer)
    answerer.tokenizer, answerer.max_prompt_tokens = TinyTokenizer(), 5000
    answerer.generate_prompt = lambda p: '{"answer":"X","citations":["E999"]}'
    with pytest.raises(ValueError, match="invented"):
        answerer.answer("Question", normalize_row(raw())["evidence"])


def test_full_agent_modules_with_mock_policy_and_embedder(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    pytest.importorskip("networkx")
    from cloud_research.agent import LocalSearch, MockAnswerer, MockPolicy, run_research
    import src.memory.embedder as embedding

    class TestEmbedder:
        dim = 8
        is_available = True

        def __init__(self, model_name=None):
            pass

        def encode(self, text):
            # Testing only. No network model is loaded.
            import hashlib
            values = [n/255 for n in hashlib.sha256(text.encode()).digest()[:8]]
            norm = sum(n*n for n in values) ** .5
            return [n / norm for n in values]

        def encode_batch(self, texts):
            return [self.encode(t) for t in texts]

    monkeypatch.setattr(embedding, "Embedder", TestEmbedder)
    corpus = tmp_path / "corpus.jsonl"
    write_rows(corpus, [{"title": "Demo", "text": "Mira studied at Cedar University in Northbridge.", "url": "local:demo"}])
    asyncio.run(run_research("Where did Mira study?", MockAnswerer(), LocalSearch(corpus), MockPolicy(),
                            tmp_path / "run", full_agent=True, embedding_model=str(tmp_path)))
    review = json.loads((tmp_path / "run" / "adversarial_history.json").read_text(encoding="utf-8"))
    assert review and review[0]["overall_score"] == 9
    assert (tmp_path / "run" / "memory.sqlite").is_file()

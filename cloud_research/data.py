"""Explicit-source HotpotQA conversion and reproducible, disjoint splits."""
import json
import random
from pathlib import Path

from .io import RawJsonRows, read_rows, sha256, write_json, write_rows
from .schema import fit_evidence, make_prompt, normalize_answer


def decode(value):
    return json.loads(value) if isinstance(value, str) else value


def normalize_row(raw):
    rid = raw.get("id", raw.get("_id"))
    question, answer = raw.get("question"), raw.get("answer")
    if not isinstance(rid, str) or not rid:
        raise ValueError("Missing HotpotQA id/_id")
    if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"{rid}: missing question/answer (unlabelled test data is not supported)")
    context, support = decode(raw.get("context")), decode(raw.get("supporting_facts"))
    if isinstance(context, dict):
        context = list(zip(context["title"], context["sentences"], strict=True))
    if isinstance(support, dict):
        support = list(zip(support["title"], support["sent_id"], strict=True))
    if not isinstance(context, list) or not isinstance(support, list) or not support:
        raise ValueError(f"{rid}: malformed context/supporting_facts")
    evidence, lookup = [], {}
    for title, sentences in context:
        if not isinstance(title, str) or not isinstance(sentences, list):
            raise ValueError(f"{rid}: malformed context document")
        for index, text in enumerate(sentences):
            if not isinstance(text, str) or (title, index) in lookup:
                raise ValueError(f"{rid}: malformed or duplicate sentence")
            if not text.strip():
                continue
            eid = f"E{len(evidence) + 1}"
            lookup[title, index] = eid
            evidence.append(dict(id=eid, title=title, sentence_index=index, text=text))
    try:
        gold = sorted({lookup[title, int(index)] for title, index in support}, key=lambda x: int(x[1:]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{rid}: supporting fact does not resolve to context") from error
    return dict(id=rid, question=question, answer=answer, evidence=evidence, gold_ids=gold)


def unique_rows(rows):
    ids, questions, result = set(), set(), []
    for raw in rows:
        row = normalize_row(raw)
        q = normalize_answer(row["question"])
        if row["id"] in ids or q in questions:
            continue
        ids.add(row["id"])
        questions.add(q)
        result.append(row)
    return result


def partition(train, validation, sizes=(5000, 1000, 500, 500), seed=42, audit=None):
    def index_unique(rows, label):
        if iter(rows) is rows:
            raise ValueError("Data source must be replayable; use RawJsonRows or a sequence")
        ids, questions, index = set(), set(), []
        for offset, raw in enumerate(rows):
            rid, question, answer = raw.get("id", raw.get("_id")), raw.get("question"), raw.get("answer")
            if not isinstance(rid, str) or not rid:
                raise ValueError("Missing HotpotQA id/_id")
            if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"{rid}: missing question/answer (unlabelled test data is not supported)")
            q = normalize_answer(question)
            if rid not in ids and q not in questions:
                ids.add(rid)
                questions.add(q)
                index.append(dict(id=rid, question=q, offset=offset))
            if (offset + 1) % 10000 == 0:
                print(f"Scanning {label}: {offset + 1} rows", flush=True)
        print(f"Indexed {label}: {len(index)} unique labelled questions", flush=True)
        return index

    # Keep only IDs/question keys in memory. Expand evidence only after sampling.
    train_source, validation_source = train, validation
    validation = index_unique(validation_source, "validation")
    train = index_unique(train_source, "train")
    # Official validation is held out; remove overlaps from the training pool.
    held_ids = {r["id"] for r in validation}
    held_questions = {r["question"] for r in validation}
    train = [r for r in train if r["id"] not in held_ids and r["question"] not in held_questions]
    rng = random.Random(seed)
    rng.shuffle(train)
    rng.shuffle(validation)
    if any(n <= 0 for n in sizes) or len(train) < sum(sizes[:3]) or len(validation) < sizes[3]:
        raise ValueError(f"Insufficient unique labelled rows: train={len(train)}, validation={len(validation)}, requested={sizes}")
    a, b, c, d = sizes
    def materialize(source, candidates, needed, label):
        found, cursor = {}, 0
        while True:
            # A small reserve lets malformed public annotations be replaced in
            # the same seeded candidate order without another full-file scan.
            end = min(len(candidates), max(needed + 32, cursor + 32))
            batch = {r["offset"]: r for r in candidates[cursor:end]}
            last = max(batch)
            seen = set()
            for offset, raw in enumerate(source):
                if offset in batch:
                    item = batch[offset]
                    if raw.get("id", raw.get("_id")) != item["id"] or normalize_answer(raw["question"]) != item["question"]:
                        raise ValueError("Raw dataset changed between indexing and sampling")
                    seen.add(offset)
                    try:
                        found[offset] = normalize_row(raw)
                    except (ValueError, KeyError, TypeError) as error:
                        if audit is None:
                            raise
                        audit.setdefault("rejected_candidates", []).append(
                            dict(pool=label, id=item["id"], reason=str(error)))
                        print(f"Rejected invalid {label} annotation {item['id']}: {error}", flush=True)
                if offset >= last:
                    break
            if len(seen) != len(batch):
                raise ValueError("Raw dataset changed between indexing and sampling")
            cursor = end
            rows = [found[r["offset"]] for r in candidates[:cursor] if r["offset"] in found]
            if len(rows) >= needed:
                return rows[:needed]
            if cursor == len(candidates):
                raise ValueError(f"Insufficient valid {label} annotations: need={needed}, found={len(rows)}")
    selected = materialize(train_source, train, a+b+c, "train")
    test = materialize(validation_source, validation, d, "validation")
    return dict(sft=selected[:a], grpo=selected[a:a+b], dev=selected[a+b:a+b+c], test=test)


def prepare_record(row, tokenizer, max_prompt_tokens, require_all_gold=True):
    evidence = fit_evidence(row["question"], row["evidence"], tokenizer, max_prompt_tokens)
    visible = [e["id"] for e in evidence]
    coverage = len(set(visible) & set(row["gold_ids"])) / len(row["gold_ids"])
    if not evidence or (require_all_gold and coverage < 1):
        return None
    target = json.dumps(dict(answer=row["answer"], citations=row["gold_ids"]), ensure_ascii=False)
    return {**row, "evidence": evidence, "valid_ids": visible, "gold_coverage": coverage,
            "prompt": make_prompt(row["question"], evidence),
            "completion": [{"role": "assistant", "content": target}]}


def load_source(args):
    if args.source == "local":
        if not args.train_file or not args.validation_file:
            raise ValueError("local requires --train-file and --validation-file")
        return RawJsonRows(args.train_file), RawJsonRows(args.validation_file), {
            "source": "local", "train_sha256": sha256(args.train_file),
            "validation_sha256": sha256(args.validation_file)}
    if args.source == "huggingface":
        from datasets import load_dataset
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", revision=args.revision)
        return ds["train"], ds["validation"], {
            "source": "huggingface", "dataset": "hotpotqa/hotpot_qa", "subset": "distractor",
            "requested_revision": args.revision,
            "fingerprints": {k: v._fingerprint for k, v in ds.items()}}
    # Download verified raw files: this mirror's viewer subset does not expose train.
    import requests
    revision = "8f4804ba8c47c8d911bdf8d5fb6dabb23535f544"
    if args.revision and args.revision != revision:
        raise ValueError(f"ModelScope raw-file checksums are pinned to {revision}; omit --revision")
    files = [("hotpot_train_v1.1.json", "26650cf50234ef5fb2e664ed70bbecdfd87815e6bffc257e068efea5cf7cd316"),
             ("hotpot_dev_distractor_v1.json", "4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea")]
    paths = []
    for filename, digest in files:
        path = Path(args.raw_cache) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or sha256(path) != digest:
            temporary = path.with_suffix(".partial")
            url = "https://modelscope.cn/api/v1/datasets/OpenDataLab/HotpotQA/repo"
            print(f"Downloading ModelScope raw/{filename} ...", flush=True)
            with requests.get(url, params={"Revision": revision, "FilePath": f"raw/{filename}"},
                              stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with temporary.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            if sha256(temporary) != digest:
                raise ValueError(f"{filename}: ModelScope SHA256 mismatch; refusing unverified data")
            temporary.replace(path)
        paths.append(path)
    return RawJsonRows(paths[0]), RawJsonRows(paths[1]), {
        "source": "modelscope", "dataset": "OpenDataLab/HotpotQA", "revision": revision,
        "train_sha256": files[0][1], "validation_sha256": files[1][1]}


def prepare(args):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    train, validation, provenance = load_source(args)
    print("Indexing raw questions and selecting disjoint splits...", flush=True)
    annotation_audit = {"rejected_candidates": []}
    partitions = partition(train, validation, tuple(args.sizes), args.seed, audit=annotation_audit)
    out = Path(args.output)
    if (out / "manifest.json").exists():
        raise FileExistsError("Prepared dataset already exists; use a new --output to preserve provenance")
    manifest = dict(source=provenance, seed=args.seed, max_prompt_tokens=args.max_prompt_tokens,
                    model=str(Path(args.model).resolve()), tokenizer_sha256=sha256(Path(args.model) / "tokenizer_config.json"),
                    license="CC-BY-SA-4.0", annotation_audit=annotation_audit, splits={})
    for name, rows in partitions.items():
        kept = []
        for index, row in enumerate(rows, 1):
            processed = prepare_record(row, tokenizer, args.max_prompt_tokens, name in {"sft", "grpo"})
            if processed is not None:
                kept.append(processed)
            if index % 250 == 0 or index == len(rows):
                print(f"Preparing {name}: {index}/{len(rows)}, kept={len(kept)}", flush=True)
        if not kept:
            raise ValueError(f"{name}: no usable samples; increase prompt budget")
        path = out / f"{name}.jsonl"
        write_rows(path, kept)
        manifest["splits"][name] = dict(selected=len(rows), kept=len(kept),
            dropped=len(rows)-len(kept), sha256=sha256(path),
            mean_gold_coverage=sum(r["gold_coverage"] for r in kept)/len(kept),
            selected_ids=[r["id"] for r in rows])
    write_json(out / "manifest.json", manifest)
    print(json.dumps({k: {x: v[x] for x in ("selected", "kept", "dropped")} for k, v in manifest["splits"].items()}, indent=2))


def verified_rows(directory, split):
    from .io import read_json
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    path = directory / f"{split}.jsonl"
    if sha256(path) != manifest["splits"][split]["sha256"]:
        raise ValueError(f"{split}: checksum mismatch; regenerate data in a new directory")
    return read_rows(path), manifest

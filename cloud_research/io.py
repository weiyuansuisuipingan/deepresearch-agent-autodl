"""Small, dependency-free IO helpers. No credentials are serialized."""
import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_rows(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    value = read_json(path)
    if not isinstance(value, list):
        raise ValueError(f"{path}: expected a JSON array or JSONL file")
    return value


class RawJsonRows:
    """Replayable raw JSON/JSONL source without materializing an entire dataset."""
    def __init__(self, path):
        self.path = Path(path)

    def __iter__(self):
        if self.path.suffix == ".jsonl":
            with self.path.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
            return
        import ijson
        with self.path.open("rb") as stream:
            # utf-8-sig is accepted by read_rows as well; skip a BOM if present.
            prefix = stream.read(3)
            if prefix != b"\xef\xbb\xbf":
                stream.seek(0)
            first = next((bytes([b]) for chunk in iter(lambda: stream.read(4096), b"")
                          for b in chunk if not chr(b).isspace()), None)
            if first != b"[":
                raise ValueError(f"{self.path}: expected a JSON array")
            stream.seek(3 if prefix == b"\xef\xbb\xbf" else 0)
            yield from ijson.items(stream, "item", use_float=True)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

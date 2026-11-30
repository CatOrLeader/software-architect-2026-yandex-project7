"""Собирает снимок FAISS из документов knowledge_base/."""

import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import faiss

from retrieval import DIMENSION, INDEX_PATH, MODEL_ID, REVISION, ROOT, Encoder


def passages(text, title, encoder):
    # Сначала пытаемся сохранить всю карточку. Длинные тексты делим по
    # границам абзацев и предложений с учётом префикса и заголовка E5.
    words = list(re.finditer(r"\S+", text))
    first = 0
    while first < len(words):
        last = min(first + 250, len(words))
        start = words[first].start()
        while last > first:
            end = words[last - 1].end()
            passage = f"passage: {title}\n{text[start:end]}"
            if len(encoder.tokenizer.encode(passage).ids) <= 512:
                break
            last -= 1
        else:
            raise ValueError(f"Слишком длинное слово в {title}")
        if last < len(words):
            for boundary in range(last, first + (last - first) // 2, -1):
                prev, following = words[boundary - 1], words[boundary]
                if "\n\n" in text[prev.end():following.start()] or prev.group().endswith((".", "!", "?")):
                    last = boundary
                    break
        end = words[last - 1].end()
        yield start, end, text[start:end]
        first = last


def main():
    encoder = Encoder()
    started = perf_counter()
    chunks = []
    paths = sorted(
        p for p in (ROOT / "knowledge_base").rglob("*")
        if p.suffix.lower() in {".md", ".txt"} and p.is_file()
    )
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        header = raw.splitlines()[0] if raw.strip() else ""
        title = header.removeprefix("# ").strip() if header.startswith("# ") else path.stem
        source = path.relative_to(ROOT).as_posix()
        for number, (start, end, text) in enumerate(passages(raw, title, encoder), 1):
            chunks.append(dict(chunk_id=f"{source}#{number}", source=source,
                               title=title, start=start, end=end, text=text))
    if not chunks:
        raise ValueError("В knowledge_base/ нет текста для индексации")

    index = faiss.IndexFlatIP(DIMENSION)
    for start in range(0, len(chunks), 4):
        batch = chunks[start:start + 4]
        index.add(encoder.encode([f"passage: {c['title']}\n{c['text']}" for c in batch]))

    metadata = {"model": MODEL_ID, "revision": REVISION, "chunks": chunks}
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Один снимок хранит векторы и тексты в одинаковом порядке.
    with NamedTemporaryFile(dir=INDEX_PATH.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED) as store:
            store.writestr("faiss.index", faiss.serialize_index(index).tobytes())
            store.writestr("chunks.json", json.dumps(metadata, ensure_ascii=False))
        temporary.replace(INDEX_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{len(paths)} документов, {index.ntotal} фрагментов, "
          f"{index.d} координаты, {perf_counter() - started:.2f} с")


if __name__ == "__main__":
    main()

"""Small local vector store: normalized character embeddings and exact cosine search in SQLite."""
import hashlib
from collections import Counter
import json
import math
import re
import sqlite3
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import sqlite_vec

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / ".cache" / "reference-chat"
DOCS = ROOT / "docs"


def read_text(path):
    return after_read(path.read_text(encoding="utf-8"))


def after_read(value):
    # All reads cross this boundary. Raw external strings never enter the JSONL writer.
    if not isinstance(value, str) or "\x00" in value or len(value) > 100_000:
        raise ValueError("Недопустимый текст источника")
    if re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?:\+7|8)[ (\-]*\d{3}[ )\-]*\d{3}[ -]*\d{2}[ -]*\d{2}", value):
        raise ValueError("Контактные данные во внешнем тексте")
    return value


def chunks():
    for path in sorted(DOCS.glob("*.md")):
        header, *parts = read_text(path).strip().split("\n## ")
        source, version, status = header.strip("# \n").split(" | ")
        for part in parts:
            heading, body = part.strip().split("\n", 1)
            key, title = heading.split(" | ")
            prose, _, row = body.partition("\n{")
            yield dict(id=key, title=title, text=prose, source=source, version=version,
                       status=status, row=json.loads("{"+row) if row else None)


def embed(text):
    # Character shingles share coordinates for Russian inflections without a model download.
    vector = np.zeros(2048, dtype=np.float32)
    for word in re.findall(r"[а-яёa-z]+", text.lower()):
        token = "^" + word + "$"
        for i in range(len(token)-2):
            digest = hashlib.blake2s(token[i:i+3].encode(), digest_size=4).digest()
            vector[int.from_bytes(digest, "little") % len(vector)] += 1
    return vector / max(np.linalg.norm(vector), 1e-12)


def select_passage(query, candidates):
    """Local extractive language model: query likelihood under smoothed document unigrams."""
    def tokens(text):
        return [w[:5] for w in re.findall(r"[а-яёa-z]+", text.lower()) if len(w) > 2]

    counts = [Counter(tokens(r["title"] + " " + r["text"])) for r in candidates]
    collection = sum(counts, Counter())
    query_terms = [w for w in tokens(query) if w in collection]
    def likelihood(i):
        bag = counts[i]
        # Dirichlet smoothing gives missing terms a nonzero collection probability.
        return sum(math.log((bag[w] + 20 * collection[w] / collection.total()) / (bag.total() + 20))
                   for w in query_terms)
    return candidates[max(range(len(candidates)), key=likelihood)]


@contextmanager
def vector_db(path):
    db = sqlite3.connect(path)
    try:
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        db.enable_load_extension(False)
        with db:
            yield db
    finally:
        db.close()


def build_index(path=None):
    path = Path(path or CACHE / "corpus.sqlite")
    path.parent.mkdir(parents=True, exist_ok=True)
    records = list(chunks())
    with vector_db(path) as db:
        db.execute("CREATE TABLE IF NOT EXISTS fragments(id TEXT PRIMARY KEY, doc TEXT)")
        db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS embeddings USING vec0(vector float[2048] distance_metric=cosine)")
        db.execute("DELETE FROM fragments")
        db.execute("DELETE FROM embeddings")
        for r in records:
            vector = embed(r["title"] + " " + r["title"] + " " + r["text"])
            record = db.execute("INSERT INTO fragments VALUES(?,?)", (r["id"], json.dumps(r, ensure_ascii=False)))
            db.execute("INSERT INTO embeddings(rowid, vector) VALUES (?,?)", (record.lastrowid, vector.tobytes()))
    return path


def search(query, path, threshold=0.15, limit=7):
    query_vector = embed(query)
    with vector_db(path) as db:
        rows = db.execute(
            "WITH hits AS (SELECT rowid, distance FROM embeddings WHERE vector MATCH ? AND k=?) "
            "SELECT doc, 1-distance FROM hits JOIN fragments ON fragments.rowid=hits.rowid "
            "WHERE 1-distance>=? ORDER BY distance, id",
            (query_vector.tobytes(), limit, threshold)).fetchall()
    return [dict(json.loads(after_read(doc)), score=score) for doc, score in rows]

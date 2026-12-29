from functools import lru_cache

"""Shortlist pasangan target dalam satu audit. Tidak mengubah registry."""

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import re

from assessment import digest

MODEL = "intfloat/multilingual-e5-small"
REFERENCE_RE = re.compile(
    r"\b(keduanya|ketiganya|hal tersebut|hal ini|proses tersebut|strategi tersebut|"
    r"kegiatan tersebut|cara tersebut|di atas|both of them)\b",
    re.I,
)


def embed(claims):

    model = encoder()
    texts = ["query: " + claim for claim in claims]
    tokens = model.tokenizer(texts, truncation=False)["input_ids"]
    if any(len(ids) > model.max_seq_length for ids in tokens):
        raise ValueError("Klaim melebihi batas model. Periksa dahulu.")
    return model.encode(texts, normalize_embeddings=True, batch_size=16).tolist()


def shortlist(rows, vectors, k, min_cosine=0.80):
    if k < 1 or len(vectors) != len(rows):
        raise ValueError("Periksa k dan jumlah embedding")
    import numpy as np

    if not rows:
        return []
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Embedding tidak valid")
    pairs = {}
    # Batasi memori kerja. Urutan seri mengikuti indeks target asli.
    for start in range(0, len(rows), 128):
        block = x[start : start + 128] @ x.T
        for i, scores in enumerate(block, start):
            scores[i] = -np.inf
            candidates = np.flatnonzero(scores >= min_cosine)
            for j in candidates[np.argsort(-scores[candidates], kind="stable")[:k]]:
                a, b = sorted((i, int(j)))
                pairs[a, b] = dict(left=a + 1, right=b + 1, cosine=round(float(scores[j]), 6))
    return sorted(pairs.values(), key=lambda p: -p["cosine"])


def _expand_start(text, a):
    start = text.rfind("\n\n", 0, a)
    start = start + 2 if start >= 0 else 0
    if a - start < 40 and start >= 2:
        prev = text.rfind("\n\n", 0, start - 2)
        start = prev + 2 if prev >= 0 else 0
    return start


def inspect_targets(report, data, k=3, encode=embed, min_cosine=0.80):
    scope = report["scope"]
    rows = report["targets"]
    if scope["source_sha256"] != data["source_sha256"]:
        raise ValueError("Versi PDF berbeda")
    if digest([scope, report["processed"], rows, report["invalid"]]) != report["snapshot"]:
        raise ValueError("Isi audit berubah")
    index = {c["chunk_id"]: c["text"] for c in data["chunks"]}
    results = []
    for i, row in enumerate(rows, 1):
        flags = list(row["risk_flags"])
        contexts = []
        for e in row["evidence"]:
            text = index[e["chunk_id"]]
            a, b = e["start"], e["end"]
            if not 0 <= a < b <= len(text) or text[a:b] != e["quote"]:
                raise ValueError("Bukti berbeda dari teks sumber")
            if REFERENCE_RE.search(e["quote"]):
                flags.append("reference_context")
                start = _expand_start(text, a)
                contexts.append(dict(chunk_id=e["chunk_id"], start=start, end=b, text=text[start:b]))
        if row["category"] == "sequence" and re.search(
            r"\b(unsur|komponen|elements|components)\b", row["claim"], re.I
        ):
            flags.append("check_component_vs_sequence")
        results.append(
            dict(
                number=i,
                target_id=row["target_id"],
                claim=row["claim"],
                category=row["category"],
                flags=flags,
                contexts=contexts,
            )
        )
    pairs = []
    if len(rows) > 1 and encode is not None:
        pairs = shortlist(rows, encode([r["claim"] for r in rows]), k, min_cosine=min_cosine)
    return dict(
        snapshot=report["snapshot"],
        scope=scope,
        model=MODEL,
        top_k=k,
        min_cosine=min_cosine,
        targets=results,
        pairs=pairs,
    )


from assessment import read
from document import save_json


@lru_cache(maxsize=1)
def encoder():
    try:
        from sentence_transformers import SentenceTransformer

        try:
            return SentenceTransformer(MODEL, local_files_only=True)
        except (OSError, ValueError):
            return SentenceTransformer(MODEL)
    except Exception as exc:
        raise RuntimeError(
            f"Gagal memuat model E5 ({MODEL}). Jika error terkait Keras 3, jalankan "
            f"`python -m pip install tf-keras` atau pastikan PyTorch terpasang. Detail: {exc}"
        ) from exc


def vectors(texts, folder):
    path = folder / (digest([MODEL, texts]) + ".json")
    if not path.exists():
        model = encoder()
        tokens = model.tokenizer(texts, truncation=False)["input_ids"]
        if any(len(ids) > model.max_seq_length for ids in tokens):
            raise ValueError("Teks melebihi batas E5")
        save_json(path, model.encode(texts, normalize_embeddings=True).tolist())
    return read(path)


def context_lookup(data, folder, enabled):
    """Ambil dua potongan terdekat di bab yang sama. Bukan bukti utama."""
    chunks = data["chunks"]
    if enabled:
        import numpy as np

        matrix = np.asarray(
            vectors(["passage: " + c.get("context_text", c["text"]) for c in chunks], folder)
        )

    def lookup(targets):
        if not enabled:
            return []
        used = {e["chunk_id"] for t in targets for e in t["evidence"]}
        query = embed([t["claim"] for t in targets])
        scores = (matrix @ np.asarray(query).T).mean(axis=1)
        roots = [t["heading_ids"][:1] for t in targets]
        matches = [
            chunks[i]
            for i in np.argsort(-scores)
            if chunks[i]["chunk_id"] not in used and chunks[i]["heading_ids"][:1] in roots
        ]
        return [dict(chunk_id=c["chunk_id"], text=c["text"]) for c in matches[:2]]

    return lookup

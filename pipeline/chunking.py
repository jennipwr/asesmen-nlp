"""Chunking berbasis heading untuk KG dan retrieval dengan tokenizer E5."""

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import re
from statistics import mean, median

MODEL = "intfloat/multilingual-e5-small"
MODEL_LIMIT = 512
MAX_TOKENS = 380
DEFAULT_EXCLUDED_SECTIONS = ("References", "Daftar Pustaka", "Referensi", "Kepustakaan")


def heading_title(block):
    return re.sub(r"^#+\s*", "", block["text"]).strip()


def sections(blocks, exclude_reviewed=False, exclude_sections=()):
    """Kelompokkan isi langsung di bawah heading terakhir, tanpa duplikasi."""
    path, body, result, excluded = [], [], [], []
    names = {name.casefold() for name in exclude_sections}
    for block in blocks:
        if exclude_reviewed and block.get("needs_review"):
            excluded.append(block["block_id"])
            continue
        if block["type"] == "heading":
            if body:
                result.append((path.copy(), body))
                body = []
            level = block["level"]
            while path and path[-1]["level"] >= level:
                path.pop()
            path.append(block)
        if any(heading_title(h).casefold() in names for h in path):
            excluded.append(block["block_id"])
        elif block["type"] != "heading" and block["text"].strip():
            body.append(block)
    if body:
        result.append((path.copy(), body))
    return result, excluded


def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False, verbose=False))


def context_text(path, text):
    prefix = " > ".join(heading_title(h) for h in path)
    return prefix + "\n\n" + text if prefix else text


def split_block(block, fits, tokenizer, max_tokens, preferred=()):
    """Pertahankan blok utuh bila muat; pecah di batas kalimat/list dahulu."""
    text = block["text"]
    start = 0
    while start < len(text):
        rest = text[start:]
        if fits(rest):
            end = len(text)
        else:
            # Coba batas blok dulu, lalu batas kalimat atau baris terpanjang.
            sentence_ends = [start + match.end() for match in re.finditer(r"(?<=[.!?…])\s+|\n+", rest)]
            candidates = list(reversed(preferred))
            candidates.extend(reversed(sentence_ends))
            end = None
            for candidate in candidates:
                if candidate > start and fits(text[start:candidate]):
                    end = candidate
                    break
            if end is None:
                # Satu kalimat terlalu panjang: gunakan offset tokenizer asli.
                offsets = tokenizer(
                    rest,
                    add_special_tokens=False,
                    truncation=False,
                    verbose=False,
                    return_offsets_mapping=True,
                )["offset_mapping"]
                ends = sorted({b for a, b in offsets[:max_tokens] if b > 0}, reverse=True)
                for token_end in ends:
                    candidate = start + token_end
                    if fits(text[start:candidate]):
                        end = candidate
                        break
                if end is None:
                    raise ValueError(f"Tidak bisa memecah {block['block_id']}: heading terlalu panjang.")
        # Offset mempertahankan teks asli, termasuk whitespace pada batas split.
        yield {
            "block_id": block["block_id"],
            "start": start,
            "end": end,
            "text": text[start:end],
            "pages": block["pages"],
        }
        start = end


def build_chunks(
    data,
    tokenizer,
    max_tokens=MAX_TOKENS,
    exclude_reviewed=False,
    exclude_sections=DEFAULT_EXCLUDED_SECTIONS,
):
    if not 1 <= max_tokens <= MODEL_LIMIT:
        raise ValueError(f"Batas token harus 1–{MODEL_LIMIT}.")
    groups, excluded = sections(data["blocks"], exclude_reviewed, exclude_sections)
    chunks = []
    for path, blocks in groups:
        parts = []

        def body_text(items):
            return "\n\n".join(p["text"] for p in items)

        def fits(text):
            return count_tokens(tokenizer, "passage: " + context_text(path, text)) <= max_tokens

        def save_chunk():
            if not parts:
                return
            text = body_text(parts)
            context = context_text(path, text)
            embedding_text = "passage: " + context
            chunks.append(
                {
                    "chunk_id": f"p{len(chunks) + 1:04d}",
                    "heading_path": [heading_title(h) for h in path],
                    "heading_ids": [h["block_id"] for h in path],
                    "block_ids": list(dict.fromkeys(p["block_id"] for p in parts)),
                    "pages": sorted({page for p in parts for page in p["pages"]}),
                    "text": text,
                    "context_text": context,
                    "embedding_text": embedding_text,
                    "token_count": count_tokens(tokenizer, embedding_text),
                    "spans": [{k: p[k] for k in ("block_id", "start", "end")} for p in parts],
                }
            )
            parts.clear()

        for block in blocks:
            for part in split_block(block, fits, tokenizer, max_tokens):
                if parts and not fits(body_text(parts + [part])):
                    save_chunk()
                parts.append(part)
        save_chunk()

    if not chunks:
        raise ValueError("Tidak ada isi materi untuk chunking.")
    counts = [c["token_count"] for c in chunks]
    assert max(counts) <= max_tokens
    # Pastikan setiap karakter blok isi yang disertakan terwakili tepat satu kali.
    spans = {}
    for chunk in chunks:
        for span in chunk["spans"]:
            spans.setdefault(span["block_id"], []).append((span["start"], span["end"]))
    for _, blocks in groups:
        for block in blocks:
            ranges = spans[block["block_id"]]
            assert ranges[0][0] == 0 and ranges[-1][1] == len(block["text"])
            assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))

    return {
        **{k: v for k, v in data.items() if k != "blocks"},
        "method": "structural_parent_only_e5_v1",
        "tokenizer": MODEL,
        "model_limit": MODEL_LIMIT,
        "max_tokens": max_tokens,
        "overlap": 0,
        "excluded_block_ids": excluded,
        "stats": {
            "sections": len(groups),
            "chunks": len(chunks),
            "min_tokens": min(counts),
            "max_tokens": max(counts),
            "mean_tokens": round(mean(counts), 2),
            "median_tokens": median(counts),
            "under_64_tokens": sum(n < 64 for n in counts),
            "included_body_blocks": len(spans),
            "excluded_blocks": len(excluded),
        },
        "chunks": chunks,
    }

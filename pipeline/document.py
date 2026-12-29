"""Ekstraksi PDF teks menggunakan OpenDataLoader Local."""

import json
import re
import unicodedata
import warnings
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

STORAGE = Path(__file__).resolve().parent / "storage"
SENTENCE_END = re.compile(r"[.!?…:;][\"'”’*)\]]*$")
SECTION = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+(.+)$")
CAPTION = re.compile(r"^(?:fig(?:ure)?\.?|gambar|table|tabel)\s+\d+(?:[.-]\d+)*\b", re.I)
LIGATURES = str.maketrans({c: unicodedata.normalize("NFKC", c) for c in "ﬀﬁﬂﬃﬄﬅﬆ"})


def clean(text):
    # NFC + ligature saja: tidak mengubah superscript atau simbol matematika.
    return " ".join(unicodedata.normalize("NFC", text).translate(LIGATURES).split())


def extract_pdf(path):
    import opendataloader_pdf

    with TemporaryDirectory() as folder:
        opendataloader_pdf.convert(
            input_path=str(path), output_dir=folder, format="json", image_output="off", hybrid="off"
        )
        return json.loads((Path(folder) / f"{path.stem}.json").read_text(encoding="utf-8-sig"))


def render(node):
    """Teks dan halaman; list/tabel bertingkat tetap dipertahankan."""
    kind = node["type"]
    if kind == "image":
        return "", set()
    pages = {node["page number"]} if "page number" in node else set()
    if kind == "list":
        lines = []
        for item in node["list items"]:
            text, item_pages = render(item)
            pages.update(item_pages)
            if text:
                # Jangan menggandakan bullet asli.
                text = re.sub(r"^[•●▪]\s*", "", text)
                lines.append("- " + text.replace("\n", "\n  "))
        return "\n".join(lines), pages
    if kind == "table":
        lines, has_text = [], False
        for row in node["rows"]:
            cells = []
            for cell in row["cells"]:
                text, cell_pages = render(cell)
                pages.update(cell_pages)
                has_text |= bool(text.strip())
                label = f"Kolom {cell['column number']}"
                span = (cell.get("row span", 1), cell.get("column span", 1))
                if span != (1, 1):
                    label += f" (rentang {span[0]} baris × {span[1]} kolom)"
                cells.append(f"{label}: {clean(text)}")
            lines.append(f"Baris {row['row number']}: " + " | ".join(cells))
        return ("\n".join(lines) if has_text else ""), pages
    unknown = kind not in ("heading", "paragraph", "caption", "list item", "table cell")
    if unknown:
        warnings.warn(f"Tipe ODL {kind!r}: mencoba content dan kids.")
    parts = [clean(node.get("content", ""))]
    for child in node.get("kids", []):
        text, child_pages = render(child)
        parts.append(text)
        pages.update(child_pages)
    text = "\n".join(filter(None, parts))
    if unknown and not text and kind not in ("line", "separator", "shape"):
        raise ValueError(f"Tipe ODL {kind!r} tidak memiliki teks yang dapat dibaca.")
    return text, pages


def join_paragraph(left, right, words):
    if left.endswith("\u00ad") and right[0].islower():
        return left[:-1] + right
    tail = re.search(r"([^\W\d_]+)-$", left)
    head = re.match(r"[^\W\d_]+", right)
    if tail and head and right[0].islower():
        a, b = tail[1].casefold(), head[0].casefold()
        if a + b in words and a + "-" + b not in words:
            return left[:-1] + right
        return left + right
    return left + " " + right


def compact(text):
    """Pencocokan judul saja, bukan untuk mengubah teks materi."""
    return re.sub(r"\s+", "", clean(text)).casefold()


def get_outline(path):
    """Bookmark opsional sebagai referensi judul, bukan parser kedua."""
    try:
        from pypdf import PdfReader

        titles = {}

        def visit(items):
            for item in items:
                if isinstance(item, list):
                    visit(item)
                elif match := SECTION.match(clean(item.title)):
                    number, title = match[1], clean(item.title)
                    titles[number] = title if titles.get(number, title) == title else None

        visit(PdfReader(path).outline)
        return titles
    except Exception as exc:
        warnings.warn(f"Bookmark tidak tersedia: {exc}")
        return {}


def split_by_title(text, title):
    """Pisahkan hanya jika prefix cocok dengan judul referensi (abaikan spasi)."""
    if not title:
        return None
    target = compact(title)
    for match in re.finditer(r"\S+(?=\s|$)", text):
        end = match.end()
        prefix = compact(text[:end])
        if prefix == target:
            return text[:end], text[end:].strip()
        if not target.startswith(prefix):
            return None
    return None


def make_blocks(data, outline, audit):
    """Ubah node ODL menjadi blok; jangan menebak batas judul."""
    nodes = data["kids"]
    sizes = Counter()
    for node in nodes:
        if node["type"] == "paragraph" and node.get("font size"):
            sizes[round(node["font size"], 1)] += len(node.get("content", "").split())
    body_size = sizes.most_common(1)[0][0] if sizes else 0
    blocks = []
    for node in nodes:
        text, pages = render(node)
        kind = node["type"]
        if not text:
            if kind == "table":
                audit.append({"reason": "empty_table", "raw_id": node.get("id")})
            continue
        if not pages:
            raise ValueError("Blok tidak mempunyai metadata halaman.")
        single = kind == "list" and len(node["list items"]) == 1
        meta = node["list items"][0] if single else node
        plain = clean(meta.get("content", ""))
        size = meta.get("font size", 0)
        small = bool(size and body_size and size < body_size * 0.9)
        block = {"type": kind, "text": text, "pages": sorted(pages), "raw_ids": [node.get("id")]}
        if size:
            block["font_size"] = size
        if meta.get("font"):
            block["font"] = meta["font"]
        # Pindahkan list hanya jika seluruh item adalah caption pendek berfont kecil.
        caption_list = (
            kind == "list"
            and bool(node["list items"])
            and all(
                CAPTION.match(clean(item.get("content", "")))
                and len(clean(item.get("content", "")).split()) <= 35
                and 0 < item.get("font size", 0) < body_size * 0.9
                and all(child["type"] == "image" for child in item.get("kids", []))
                for item in node["list items"]
            )
        )
        if kind == "caption" or caption_list:
            audit.append({**block, "reason": "caption"})
            continue
        if kind == "heading":
            block["level"] = int(node["heading level"])
            if block["level"] < 1:
                raise ValueError("Level heading tidak valid.")
            if small and not SECTION.match(text):
                block.update(type="paragraph", needs_review=True, review_reason="small_heading")
                block.pop("level")
        elif single and (match := SECTION.match(plain)) and not meta.get("kids"):
            number = match[1]
            split = split_by_title(plain, outline.get(number))
            if split and not small:
                title, rest = split
                blocks.append(
                    {**block, "type": "heading", "text": title, "level": len(number.split("."))}
                )
                if rest:
                    blocks.append({**block, "type": "paragraph", "text": rest})
                continue
            block.update(needs_review=True, review_reason="numbered_list_or_header")
        elif kind == "paragraph" and small:
            block.update(needs_review=True, review_reason="small_text")
        blocks.append(block)
    return blocks


def recover_embedded_headings(blocks, outline):
    """Pulihkan judul pada batas baris dengan bookmark yang cocok unik."""
    existing = Counter(compact(b["text"]) for b in blocks if b["type"] == "heading")
    candidates = []
    for i, block in enumerate(blocks):
        if block["type"] not in ("list", "paragraph"):
            continue
        for j, line in enumerate(block["text"].splitlines(keepends=True)):
            plain = re.sub(r"^(?:[-•●▪]\s+)+", "", line.strip())
            match = SECTION.match(plain)
            if not match:
                continue
            title = outline.get(match[1])
            if title and compact(plain) == compact(title):
                candidates.append((i, j, match[1], plain))
    counts = Counter(compact(c[3]) for c in candidates)
    selected = {
        (i, j): (number, title)
        for i, j, number, title in candidates
        if counts[compact(title)] == 1 and not existing[compact(title)]
    }
    result = []
    for i, block in enumerate(blocks):
        if not any(k[0] == i for k in selected):
            result.append(block)
            continue
        pending = []

        def flush():
            if pending and "".join(pending).strip():
                result.append({**block, "text": "".join(pending).strip()})
            pending.clear()

        for j, line in enumerate(block["text"].splitlines(keepends=True)):
            if (i, j) not in selected:
                pending.append(line)
                continue
            flush()
            number, title = selected[i, j]
            heading = {
                **block,
                "type": "heading",
                "text": title,
                "level": len(number.split(".")),
                "recovered_heading": True,
            }
            heading.pop("needs_review", None)
            heading.pop("review_reason", None)
            result.append(heading)
        flush()
    return result


def normalize_headings(blocks, title):
    """Nomor bab memperbaiki level; heading tanpa nomor memakai level ODL."""
    if len(blocks) >= 2:
        a, b = blocks[:2]
        num, label = (a, b) if a["text"].isdigit() else (b, a)
        if (
            a["type"] == b["type"] == "heading"
            and a["pages"] == b["pages"]
            and num["text"].isdigit()
            and compact(num["text"] + " " + label["text"]) == compact(title)
        ):
            blocks[:2] = [
                {
                    **label,
                    "text": title,
                    "level": 1,
                    "raw_ids": a["raw_ids"] + b["raw_ids"],
                    "chapter_root": True,
                }
            ]
    numbered = [(b, SECTION.match(b["text"])) for b in blocks if b["type"] == "heading"]
    offsets = Counter(
        b["level"] - len(m[1].split(".")) for b, m in numbered if m and not b.get("recovered_heading")
    )
    offset = offsets.most_common(1)[0][0] if offsets else 0
    root = bool(blocks and blocks[0].get("chapter_root"))
    for b, m in numbered:
        if m:
            b["level"] = max(1, len(m[1].split(".")) + (0 if root else offset))
            b["section_number"] = m[1]
        elif root and not b.get("chapter_root"):
            b["level"] = max(1, b["level"] - offset)
        b["text"] = "#" * b["level"] + " " + b["text"]


def merge_paragraphs(blocks):
    """Sambungkan paragraf lintas halaman bila terlihat terpotong."""
    words = set(re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", " ".join(b["text"] for b in blocks).casefold()))
    result = []
    for block in blocks:
        prev = result[-1] if result else None
        text = block["text"]
        if (
            prev
            and prev["type"] == block["type"] == "paragraph"
            and not prev.get("needs_review")
            and not block.get("needs_review")
            and block["pages"][0] == prev["pages"][-1] + 1
            and not SENTENCE_END.search(prev["text"])
            and text[0].islower()
        ):
            prev["text"] = join_paragraph(prev["text"], text, words)
            prev["pages"] = prev["pages"] + block["pages"]
            prev["raw_ids"] = prev["raw_ids"] + block["raw_ids"]
        else:
            result.append(block)
    return result


def build_pdf_blocks(data, outline=None, audit=None):
    audit = audit if audit is not None else []
    blocks = make_blocks(data, outline or {}, audit)
    blocks = recover_embedded_headings(blocks, outline or {})
    normalize_headings(blocks, clean(data.get("title") or ""))
    blocks = merge_paragraphs(blocks)
    if not blocks:
        raise ValueError("Tidak ada teks yang dapat diproses.")
    for i, block in enumerate(blocks, 1):
        block["block_id"] = f"b{i:04d}"
    return blocks


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)


def process_pdf(file_path, name=None, reextract=False):
    path = Path(file_path).resolve()
    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise ValueError(f"PDF tidak ditemukan atau format salah: {path}")
    name = name or path.stem
    if name in (".", "..") or any(c in name for c in "/\\:"):
        raise ValueError("Nama output tidak valid.")
    digest = sha256(path.read_bytes()).hexdigest()
    parser_version = version("opendataloader-pdf")
    source = {
        "source_id": path.name,
        "source_sha256": digest,
        "parser": "opendataloader-local",
        "parser_version": parser_version,
    }
    raw_path = STORAGE / "raw_odl" / f"{digest}.{parser_version}.json"
    output = STORAGE / "blocks" / f"{name}.json"
    if output.exists():
        old = json.loads(output.read_text(encoding="utf-8-sig"))
        if old.get("source_sha256") != digest:
            raise ValueError("Nama output sudah dipakai versi/sumber lain. Gunakan --name.")
    if raw_path.exists() and not reextract:
        raw = json.loads(raw_path.read_text(encoding="utf-8-sig"))
        print("Memakai cache ekstraksi ODL.")
    else:
        raw = extract_pdf(path)
        save_json(raw_path, raw)
    audit = []
    outline = get_outline(path)
    blocks = build_pdf_blocks(raw, outline, audit)
    save_json(output, {**source, "blocks": blocks})
    audit_path = STORAGE / "audit" / f"{name}.json"
    review = [b for b in blocks if b.get("needs_review")]
    found = {compact(b["text"].lstrip("# ")) for b in blocks if b["type"] == "heading"}
    missing = [t for t in outline.values() if t and compact(t) not in found]
    save_json(
        audit_path,
        {
            **source,
            "excluded": audit,
            "review": review,
            "outline_count": len(outline),
            "missing_outline_titles": missing,
            "recovered_headings": [b for b in blocks if b.get("recovered_heading")],
        },
    )
    print(f"{raw['number of pages']} halaman -> {len(blocks)} blocks")
    print(f"Bookmark bernomor: {len(outline)} | Dikeluarkan: {len(audit)} | Review: {len(review)}")
    print(f"Raw: {raw_path}\nBlocks: {output}\nAudit: {audit_path}")
    return blocks

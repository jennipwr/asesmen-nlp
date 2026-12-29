"""Tahap 2A. Ekstraksi target, pemeriksaan bukti, dan penerbitan registry."""

import json
import re
import uuid
from collections import Counter
from hashlib import sha256
from pathlib import Path

from document import save_json

CATEGORIES = (
    "definition objective mechanism benefit risk condition comparison "
    "sequence other characteristic component relationship example"
).split()
GROUPS = {
    "possibility": "dapat|bisa|mungkin|berpotensi|may|might|can|could",
    "condition": "jika|apabila|ketika|if|when",
    "negative": "tidak|bukan|tanpa|never|not|without|no",
    "limit": "hanya|only",
    "frequency": "biasanya|cenderung|usually|often",
    "absolute": "selalu|pasti|always",
    "exception": "kecuali|unless|except",
    "obligation": "wajib|harus|must",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(data):
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False)
    return sha256(raw.encode()).hexdigest()


def validate_source(data):
    if not re.fullmatch(r"[a-f0-9]{64}", data["source_sha256"]):
        raise ValueError("SHA-256 sumber tidak valid")
    chunks = data["chunks"]
    if not chunks or len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise ValueError("Chunk kosong atau ID berulang")
    for c in chunks:
        if not c["text"].strip() or len(c["heading_ids"]) != len(c["heading_path"]):
            raise ValueError(f"Periksa isi dan heading {c['chunk_id']}")


def resolve_evidence(item, index):
    """Offset lama relatif terhadap segmen. Offset baru relatif terhadap chunk."""
    ref = item.get("id") or item.get("chunk_id")
    cid, sep, number = ref.partition(":")
    chunk = index[cid]
    text = chunk["text"]
    base = 0
    segment = text
    if sep:
        parts = text.split("\n\n")
        if not number.isdecimal() or int(number) >= len(parts):
            raise ValueError("Segmen tidak ditemukan")
        segment = parts[int(number)]
        base = sum(len(p) + 2 for p in parts[: int(number)])
    quote = item["quote"]
    if not isinstance(quote, str) or not quote.strip():
        raise ValueError("Kutipan kosong")
    if "start" in item or "end" in item:
        start, end = item["start"], item["end"]
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(segment)
            or segment[start:end] != quote
        ):
            raise ValueError("Offset tidak cocok")
    else:
        start = segment.find(quote)
        if start < 0 or segment.find(quote, start + 1) >= 0:
            raise ValueError("Kutipan hilang atau ambigu")
        end = start + len(quote)
    return dict(chunk_id=cid, start=base + start, end=base + end, quote=quote, pages=chunk["pages"])


def detect_risks(claim, evidence):
    source = " ".join(e["quote"] for e in evidence)
    flags = []
    for name, words in GROUPS.items():
        pattern = re.compile(r"\b(" + words + r")\b", re.I)
        if bool(pattern.search(source)) != bool(pattern.search(claim)):
            flags.append(name)
    numbers = r"\d+(?:[.,]\d+)?%?"
    if sorted(re.findall(numbers, source)) != sorted(re.findall(numbers, claim)):
        flags.append("number")
    if re.search(r"\b(dan|serta|sekaligus|sehingga|and|also)\b", claim, re.I):
        flags.append("atomicity")
    return flags


def build_target(row, index, scope):
    concept, claim = row["concept"].strip(), row["claim"].strip()
    if not concept or not claim or row["category"] not in CATEGORIES:
        raise ValueError("Konsep, klaim atau kategori tidak valid")
    if not isinstance(row["evidence"], list) or not row["evidence"]:
        raise ValueError("Bukti wajib ada")
    evidence = [resolve_evidence(e, index) for e in row["evidence"]]
    chunk = index[evidence[0]["chunk_id"]]
    headings = chunk["heading_ids"]
    if any(index[e["chunk_id"]]["heading_ids"] != headings for e in evidence):
        raise ValueError("Bukti lintas subtopik perlu diperiksa")
    normalized = " ".join(claim.casefold().split())
    uid = uuid.uuid5(uuid.NAMESPACE_URL, digest([scope, headings, normalized]))
    flags = detect_risks(claim, evidence)
    if row.get("status") == "needs_review":
        flags.append("legacy_review")
    result = dict(
        target_id=str(uid),
        concept=concept,
        category=row["category"],
        claim=claim,
        heading_ids=headings,
        heading_path=chunk["heading_path"],
        evidence=evidence,
        risk_flags=flags,
        revision=1,
        legacy_ids=row.get("legacy_ids", []) + ([row["id"]] if "id" in row else []),
    )
    result["review_key"] = digest(result)
    return result


def audit(rows, index, scope):
    targets, rejected = [], []
    for row in rows:
        try:
            targets.append(build_target(row, index, scope))
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            rejected.append({"reason": str(exc), "input": row})
    counts = Counter(t["target_id"] for t in targets)
    for t in targets:
        if counts[t["target_id"]] > 1:
            t["risk_flags"].append("duplicate")
            t["review_key"] = digest([t["review_key"], "duplicate"])
        t["status"] = "needs_review" if t["risk_flags"] else "candidate"
    return targets, rejected


def publish(folder, report, decisions):
    if decisions.get("snapshot") != report["snapshot"]:
        raise ValueError("Review berasal dari versi berbeda")
    votes = []
    if len(decisions["items"]) != len(report["targets"]):
        raise ValueError("Jumlah target berubah")
    for entry, original in zip(decisions["items"], report["targets"]):
        decision = entry["decision"]
        if entry["target"] != original or decision not in ("pending", "approve", "reject"):
            raise ValueError("Hanya ubah decision menjadi approve, reject atau pending")
        votes.append(decision)
    eligible, pending = [], []
    seen = set()
    for t, entry in zip(report["targets"], decisions["items"]):
        if entry["decision"] == "approve":
            if t["target_id"] in seen:
                raise ValueError("Dua persetujuan untuk target duplikat")
            seen.add(t["target_id"])
            eligible.append({**t, "status": "eligible"})
        else:
            pending.append({**t, "decision": entry["decision"]})
    version = digest([report["snapshot"], votes, [t["review_key"] for t in eligible]])
    dest = folder / version[:20]
    save_json(dest / "quarantine.json", {"pending": pending, "invalid": report["invalid"]})
    save_json(
        dest / "registry.json",
        dict(
            schema_version=1,
            registry_version=version,
            **report["scope"],
            targets=[{**report["scope"], **t} for t in eligible],
        ),
    )
    print(f"Eligible: {len(eligible)}. Registry: {dest / 'registry.json'}")
    return dest / "registry.json"

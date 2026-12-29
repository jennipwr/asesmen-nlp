"""Graph hierarkis satu versi materi. Mode pilot tidak mengubah keputusan."""

import json
from hashlib import sha256


def build(scope, targets):
    nodes, children, evidence = {}, {}, {}

    def add(kind, key, label, parent=None):
        raw = json.dumps([scope, key], sort_keys=True, ensure_ascii=False)
        uid = kind + ":" + sha256(raw.encode()).hexdigest()[:24]
        item = dict(kind=kind, label=label, parent=parent)
        if uid in nodes and nodes[uid] != item:
            raise ValueError("Identitas node bertentangan")
        if uid not in nodes:
            nodes[uid] = item
            children[uid] = []
            if parent:
                children[parent].append(uid)
        return uid

    root = add("material", scope, scope["material_id"])
    for t in targets:
        parent = root
        if len(t["heading_ids"]) != len(t["heading_path"]):
            raise ValueError("Heading tidak cocok")
        for key, label in zip(t["heading_ids"], t["heading_path"]):
            parent = add("heading", key, label, parent)
        label = " ".join(t["concept"].split())
        concept = add("concept", [parent, label.casefold()], label.casefold(), parent)
        key = t["target_id"]
        if key in evidence or not t["evidence"]:
            raise ValueError("ID berulang atau bukti kosong")
        uid = add("target", key, t["claim"], concept)
        nodes[uid].update(target_id=key, category=t["category"])
        evidence[key] = t["evidence"]
    return dict(scope=scope, nodes=nodes, children=children, evidence=evidence)


def distractor_candidates(graph, target_ids, limit=6):
    """Ambil kandidat konsep & 1 klaim ringkas pengecoh dari sibling dan cousin Concept Graph."""
    nodes = graph["nodes"]
    children = graph["children"]
    used_targets = set(target_ids)
    target_nodes = [
        n for n in nodes.values() if n["kind"] == "target" and n["target_id"] in used_targets
    ]
    used_concepts = {n["parent"] for n in target_nodes}
    headings = []
    for n in target_nodes:
        h = nodes[n["parent"]]["parent"]
        if h not in headings:
            headings.append(h)

    seen_concepts = set(used_concepts)
    ordered_concepts = []

    for h in headings:
        for cid in children.get(h, []):
            if nodes[cid]["kind"] == "concept" and cid not in seen_concepts:
                seen_concepts.add(cid)
                ordered_concepts.append((cid, "sibling"))

    for h in headings:
        parent_h = nodes[h].get("parent")
        if parent_h and nodes[parent_h]["kind"] == "heading":
            for cid in children.get(parent_h, []):
                if nodes[cid]["kind"] == "concept" and cid not in seen_concepts:
                    seen_concepts.add(cid)
                    ordered_concepts.append((cid, "parent_concept"))
            for sib_h in children.get(parent_h, []):
                if sib_h != h and nodes[sib_h]["kind"] == "heading":
                    for cid in children.get(sib_h, []):
                        if nodes[cid]["kind"] == "concept" and cid not in seen_concepts:
                            seen_concepts.add(cid)
                            ordered_concepts.append((cid, "cousin"))

    pool = []
    categories = {n["category"] for n in target_nodes}

    def priority(cid):
        return not any(nodes[t].get("category") in categories for t in children.get(cid, []))

    for cid, relation in sorted(ordered_concepts, key=lambda pair: priority(pair[0])):
        claims = [
            dict(category=nodes[tid]["category"], claim=nodes[tid]["label"])
            for tid in children.get(cid, [])
            if nodes[tid]["kind"] == "target" and nodes[tid]["target_id"] not in used_targets
        ]
        if claims:
            claims.sort(key=lambda c: c["category"] not in categories)
            pool.append(dict(concept=nodes[cid]["label"], relation=relation, claims=claims[:1]))
        if len(pool) >= limit:
            break
    return pool

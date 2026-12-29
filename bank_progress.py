"""Read-only progress from the generation checkpoint; never imports the pipeline."""
import json
from collections import Counter
from pathlib import Path


def checkpoint_progress(store, job):
    if job.get('kind') != 'generate':
        return None
    quota = job['payload']['quota']
    folder = Path(store).parent / 'generations' / job['id']
    paths = list(folder.glob('*/bank.json'))
    # Multiple versions cannot safely be combined.
    if len(paths) != 1:
        return None
    try:
        bank = json.loads(paths[0].read_text(encoding='utf-8'))
        counts = Counter()
        seen = set()
        for row in bank['accepted']:
            cell = f"{row['ref_topik']}|{row['bloom']}"
            identity = row['question_id']
            if cell in quota and identity not in seen:
                counts[cell] += 1
                seen.add(identity)
        return {cell: min(counts[cell], amount) for cell, amount in quota.items()}
    except (OSError, ValueError, KeyError, TypeError):
        return None

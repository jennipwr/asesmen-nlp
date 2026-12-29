"""Kontrak JSON Gemini yang ketat untuk batch review, generasi soal, evaluasi, dan grading."""

from assessment import CATEGORIES

S = {"type": "STRING"}
I = {"type": "INTEGER"}
B = {"type": "BOOLEAN"}


def enum(values):
    return dict(type="STRING", enum=list(values))


def array(item):
    return dict(type="ARRAY", items=item)


def obj(**fields):
    return dict(type="OBJECT", properties=fields, required=list(fields))


BATCH = obj(
    targets=array(
        obj(
            id=I,
            category=enum(CATEGORIES),
            reason=S,
            action=enum("KEEP EXPAND RECLASSIFY SPLIT REWRITE REVIEW REJECT".split()),
        )
    ),
    pairs=array(
        obj(
            left=I,
            right=I,
            reason=S,
            relation=enum("DISTINCT EQUIVALENT OVERLAP REVIEW".split()),
        )
    ),
)


PG = obj(stem=S, options=array(S), key=enum("ABCD"), explanation=S)
ESSAY = obj(
    stem=S,
    expected_answer=S,
    alternative_answers=S,
    explanation=S,
    rubric=array(obj(criterion=S, weight=I, full=S, partial=S, zero=S)),
)
CHECK = obj(
    layak=B,
    bloom=enum("C1 C2 C3 C4 C5 C6".split()),
    jawaban=enum(["A", "B", "C", "D", "X", "ESSAY"]),
    alasan=S,
    required_ids=array(S),
    supported=B,
    consistent=B,
    quality=B,
)
GATE = obj(layak=B, bloom=enum("C1 C2 C3 C4 C5 C6".split()), jawaban=enum("ABCDX"), alasan=S)

C3 = obj(**PG["properties"], condition=S, replacement=S)
C4 = obj(**PG["properties"], observations=array(S))
PROBE = obj(possible=array(enum("ABCD")), reason=S)

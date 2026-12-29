"""Uji offline dengan respons model simulasi."""
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import service
import questions as q


RAW = dict(
    stem="Pesanan benar sebelum ekspor. Hanya berkas yang melewati konverter lama berisi kode ganda. Di mana sumber masalah paling mungkin?",
    diagnosis="Konverter lama menggandakan kode saat ekspor.",
    pengecoh=["Operator memasukkan baris dua kali.", "Aplikasi tujuan menyalin kode.", "Pemindai lokal membaca kode dua kali."],
    explanation="Kesalahan baru muncul pada hasil ekspor melalui konverter lama.",
)


class Diagnosis(unittest.TestCase):
    def setUp(self):
        self.item = q.assemble(RAW)
        self.evidence = {"x": [], "y": []}
        key = self.item["key"]
        self.review = dict(
            reused_example=False, bloom="C4", jawaban=key, alasan="uji",
            supported=True, consistent=True, quality=True, required_ids=["x", "y"],
            operasi="ANALISIS_RELASI", hubungan="Bandingkan titik perubahan dan jalur.",
            audit_opsi={
                k: dict(alasan="uji", status="TERKUAT" if k == key else "KALAH_KASUS")
                for k in "ABCD"
            },
        )

    def finish(self):
        exam = q.review_task("C4", self.evidence, self.item)[1]
        return q.finish("C4", self.evidence, self.item, ("w", "r", ""), exam, self.review)

    def test_blind(self):
        exam = q.review_task("C4", self.evidence, self.item)[1]
        self.assertEqual(set(exam["question"]), {"stem", "options"})
        self.assertEqual(exam["question"]["options"][self.item["key"]], RAW["diagnosis"])

    def test_wrong_key(self):
        self.review["jawaban"] = "X"
        self.assertRaises(q.Reject, self.finish)

    def test_one_source(self):
        self.review["required_ids"] = ["x"]
        self.assertRaises(q.Reject, self.finish)

    def test_two_classifications(self):
        self.review["operasi"] = "DUA_IDENTIFIKASI"
        self.assertRaises(q.Reject, self.finish)

    def test_distractors(self):
        other = next(k for k in "ABCD" if k != self.item["key"])
        for status in ("SETARA", "LEMAH_TEORI", "TERKUAT"):
            self.review["audit_opsi"][other]["status"] = status
            self.assertRaises(q.Reject, self.finish)

    def test_three_options(self):
        self.assertRaises(q.Reject, q.assemble, dict(RAW, pengecoh=["satu", "dua"]))

    def test_duplicate(self):
        item = q.assemble(dict(RAW, pengecoh=["T", "T", "U"]))
        self.assertRaises(q.Reject, q.validate, item, True, set(), "C4")

    def test_shuffle(self):
        for seed in range(50):
            bank = dict(accepted=[dict(self.finish(), question_id="a")])
            public, private = q.deliver(bank, seed)
            self.assertNotIn("key", public[0])
            i = "ABCD".index(private[0]["display_key"])
            self.assertEqual(public[0]["options"][i], RAW["diagnosis"])

    @patch.dict(q.os.environ, ASTRA_GENERATOR_MODEL="gemini-test", ASTRA_REVIEW_MODEL="gemini-check", ASTRA_FINAL_MODEL="", ASTRA_C4_PLANS="2", ASTRA_PG_BATCH="2")
    def test_stock(self):
        claims = [
            "Keluaran tahap awal menjadi masukan tahap berikutnya.",
            "Perubahan data dapat dilacak dengan membandingkan masukan dan keluaran.",
        ]
        heading = dict(heading_ids=["h"], heading_path=["Alur data"])
        scope = dict(material_id="demo", source_sha256="a" * 64)
        chunk = dict(chunk_id="p", text=" ".join(claims), pages=[1], **heading)
        data = dict(chunks=[chunk], **scope)
        targets = []
        for key, text in zip("xy", claims):
            ref = q.resolve_evidence(dict(chunk_id="p", quote=text), {"p": chunk})
            targets.append(dict(target_id=key, status="eligible", concept=key, claim=text,
                                category="relationship", evidence=[ref], **scope, **heading))
        registry = dict(targets=targets, registry_version="t", **scope)
        replies = [dict(raw=json.dumps(x)) for x in (RAW, self.review)]
        self.assertIs(service.generate_stock, q.generate_stock)
        with tempfile.TemporaryDirectory() as folder, patch.object(q.llm, "request", side_effect=replies) as api:
            for _ in range(2):
                result = q.generate_stock(registry, data, {"C4": 1}, Path(folder), "gemini-test", e5=False)
                self.assertEqual(result["shortfall"], 0)
            self.assertEqual(api.call_count, 2)

    def test_schema_decision(self):
        schema = q.review_task("C4", self.evidence, self.item)[2]
        self.assertNotIn("layak", schema["properties"])
        self.assertTrue(self.finish()["review"]["layak"])

    def test_source_copy(self):
        self.review["reused_example"] = True
        self.assertRaisesRegex(q.Reject, "contoh sumber", self.finish)

    def test_length_boundary(self):
        for k in range(4):
            opts = ["kata " * 10] * 4
            opts[k] = "kata " * 14
            item = dict(options=opts, key="ABCD"[k])
            self.assertFalse(q.long_key(item))
            opts[k] += "lebih"
            self.assertTrue(q.long_key(item))

    def test_long_key_c4_only(self):
        self.item["options"]["ABCD".index(self.item["key"])] += " ekstra" * 12
        self.assertRaisesRegex(q.Reject, "panjang", q.validate, self.item, True, set(), "C4")
        q.validate(self.item, True, set(), "C2")

    def test_quality_veto(self):
        for field in ("supported", "consistent", "quality"):
            self.review[field] = False
            self.assertRaises(q.Reject, self.finish)
            self.review[field] = True

    @patch.dict(q.os.environ, ASTRA_GENERATOR_MODEL="gemini-test", ASTRA_REVIEW_MODEL="gemini-check",
                ASTRA_FINAL_MODEL="", ASTRA_C4_PLANS="2", ASTRA_PG_BATCH="2")
    def test_batch_replacement(self):
        scope = dict(material_id="demo", source_sha256="b" * 64)
        heading = dict(heading_ids=["h"], heading_path=["Data"])
        claims = [f"Syarat ke-{i} memengaruhi cara data dikirimkan." for i in range(6)]
        chunk = dict(chunk_id="p", text=" ".join(claims), pages=[1], **heading)
        targets = []
        for i, text in enumerate(claims):
            ref = q.resolve_evidence(dict(chunk_id="p", quote=text), {"p": chunk})
            targets.append(dict(target_id=str(i), status="eligible", concept=str(i), claim=text,
                                category="condition", evidence=[ref], **scope, **heading))
        registry = dict(targets=targets, registry_version="demo", **scope)
        data = dict(chunks=[chunk], **scope)
        first = dict(bloom="C3", question=self.item, assessed_target_ids=["0"], evidence={"0": targets[0]["evidence"]})
        second = dict(bloom="C3", question=dict(self.item, stem="Apa tindakan berikutnya?"),
                      assessed_target_ids=["2"], evidence={"2": targets[2]["evidence"]})
        with tempfile.TemporaryDirectory() as folder, patch.object(
            q, "pg_batch", return_value=[first, q.Reject("gagal")]
        ), patch.object(q, "draft", side_effect=[q.Reject("gagal"), second]) as draft:
            result = q.generate_stock(registry, data, {"C3": 2}, Path(folder), "gemini-test", e5=False)
            bank = q.read(result["bank_path"])
            self.assertEqual(bank["done"]["C3"], 2)
            self.assertEqual(bank["attempted"]["C3"], 3)
            self.assertEqual(result["shortfall"], 0)
            self.assertEqual(draft.call_count, 2)
        with tempfile.TemporaryDirectory() as folder, patch.object(
            q, "draft", side_effect=q.Reject("gagal")
        ) as draft:
            for _ in range(2):
                result = q.generate_stock(registry, data, {"C4": 1}, Path(folder), "gemini-test", e5=False)
            self.assertEqual(result["shortfall"], 1)
            self.assertEqual(draft.call_count, 2)

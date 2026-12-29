# ProBisa NLP | Kandidat integrasi RC1

17 modul Python untuk Proses Bisnis. Pasang berdampingan dalam direktori import
worker. Pertahankan adapter Flask milik Jennifer. Gunakan lingkungan Python 3.12
yang telah berhasil membaca PDF, Java untuk OpenDataLoader, dan model
intfloat/multilingual-e5-small. requirements.txt berisi dependensi langsung dan
versi parser hasil pengujian awal. Versi pustaka lain belum dikunci. Jalankan
python -m pip check dan python -c "import service; print(service.__file__)".
Pastikan storage, folder job, dan catatan privat tidak bisa diakses publik.
Hentikan job lama sebelum berpindah versi. Simpan cadangan kode dan snapshot.
Perubahan questions.py mengubah identitas bank. Jangan mencampur hasil antarversi.

## Konfigurasi proses uji

Masukkan kunci lewat environment worker. Jangan mencatat nilainya.
- GEMINI_31_API_KEY untuk ekstraksi gemini-3.1-flash-lite.
- GEMINI_35_API_KEY untuk review gemini-3.5-flash-lite.
- ASTRA_COMPAT_URL=https://api.deepseek.com/v1
- ASTRA_COMPAT_KEY berisi kunci resmi DeepSeek untuk host tersebut.
  Hanya runner penelitian yang menyalin DEEPSEEK_API_KEY ke variabel ini.
- ASTRA_GENERATOR_MODEL=compat:deepseek-flash
- ASTRA_REVIEW_MODEL=gemini-3.5-flash-lite
- ASTRA_GRADING_MODEL=compat:deepseek-flash
- ASTRA_JSON_MODE=0
- ASTRA_REASONING_EFFORT=low
- ASTRA_COMPAT_MAX_TOKENS=16384
- ASTRA_GATEWAY_TIMEOUT=180
- ASTRA_PG_BATCH=2
- ASTRA_C4_PLANS=4
- ASTRA_FINAL_MODEL kosong.

Model grading dari environment didahulukan atas argumen model. Sesuaikan izin
pengiriman materi ke provider. Gunakan jawaban sintetis untuk uji.

## Empat fungsi service

1. ingest_material(path, material_id, model, folder, auto_approve=True, max_calls=150)
   untuk dokumen penuh. Simpan data, registry, topik, audit_path dan registry_path.
   Jika registry None, jangan ajukan generasi. kapasitas_bloom menghitung kandidat
   per level dan bisa saling tumpang tindih. Selalu periksa hasil aktual.
2. generate_stock(registry, data, {"C1": 1}, folder, model, max_calls=12).
   Gunakan ref_topik|C1 untuk satu sel. Hindari kuota topik dan global pada level
   yang sama. Pada mode="tambahan" isi existing_stems dan exclude_plan_ids dari
   stok lama. Simpan masukan, seed, folder dan konfigurasi untuk resume. Hasil
   preview_only dapat memiliki shortfall. items boleh ditampilkan ke mahasiswa.
   private_items, kunci, bukti, dan rubrik disimpan server berdasarkan question_id.
   display_key mengikuti urutan items.options. question.key mengikuti opsi asli.
   Jika diacak lagi, petakan ulang kunci dan kunci snapshot saat ujian dimulai.
3. score_essay(private_item, answer, max_calls=6) untuk C5/C6. Simpan total_score,
   normalized_score, criteria_scores, feedback dan status_penilaian. Penilaian PG,
   CBM, mastery dan distribusi adaptif dikelola Laravel.
4. review_report(payload, model, max_calls=3) membutuhkan soal_dilaporkan dan
   sumber. Sertakan soal_terkini, kategori serta alasan_laporan. Pertahankan
   keselarasan opsi dan kunci tiap versi. Rekomendasi untuk keputusan admin/dosen.
   Riwayat nilai dan snapshot lama tetap utuh.

Tangkap llm.ModelResponseError sebelum ValueError input. Pisahkan kesalahan
konfigurasi dan gangguan sementara api_pacing.ApiPaused. Catat alasan dan batasi
retry. budget.BudgetExceededError berarti batas sesi. Kegagalan tidak bernilai nol.
SQLite mengunci penulis per jalur bank lokal. Pemanggil menangani duplikasi antarjob.

## Alur untuk menjelaskan metode

document dan chunking membaca blok, struktur heading dan posisi teks. pipeline
meminta klaim per chunk. assessment memeriksa kutipan. retrieval menyaring pasangan
dengan E5. batches memisahkan penilaian individual dan relasi. validation memilih
wakil duplikat langsung dengan mempertimbangkan kelayakan. Registry menyimpan target
eligible. concept_graph menyediakan konsep pembanding. questions memilih kandidat,
mengambil konteks, membuat draf, memvalidasi, lalu mengacak opsi. C3 menguji
perubahan kondisi. C4 memakai audit diagnosis dan pesaing oleh reviewer dalam satu
permintaan, tanpa masking eksperimental. C5 mengevaluasi pilihan, C6 merancang
solusi. grading memeriksa kutipan jawaban dan menghitung poin rubrik.

RC1 memperjelas instruksi diagnosis C4 serta konsistensi serah terima esai.
Tidak menambah tahap API. Reviewer masih dapat salah. Hasil live versi lama tidak
membuktikan mutu RC1. Uji offline hanya memverifikasi logika dan replay. Uji
worker, dependensi baru dan beban kelas tetap diperlukan.

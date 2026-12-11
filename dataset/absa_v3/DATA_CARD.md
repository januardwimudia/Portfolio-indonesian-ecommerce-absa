# ABSA Dataset v3 — aspek per klausa (Indonesian e-commerce reviews)

Dibangun dari `absa_silver_v2_dataset.zip` (5.400 review, 6.223 baris) dengan penstrukturan
ulang ke level klausa, pelabelan sentimen 3 kelas per aspek, dan penambahan data sintetis
untuk sel yang masih tipis.

## Tugas yang didukung

1. **Deteksi aspek**: satu review utuh -> 5 label biner
   (Pengiriman, Produk / Barang, Penjual / Toko, Packaging, Kesesuaian Produk).
2. **Sentimen per potongan review**: satu klausa yang memuat satu aspek -> Positive / Negative / Neutral.

Setiap baris sentimen memuat `clause` yang **verbatim** di dalam `review` (100%, dicek
`src/validate.py`), sehingga klausa itu sendiri adalah target span/ekstraksi.

## Berkas

| Berkas | Isi |
|---|---|
| `aspect_sentiment_train.csv` | real (silver v2, distruktur ulang) + sintetis |
| `aspect_sentiment_val.csv` | real saja (validasi) |
| `aspect_sentiment_test.csv` | **real saja, dibekukan** — dipakai untuk semua angka metrik |
| `aspect_sentiment_challenge_test.csv` | sintetis dari keluarga template yang dikecualikan dari training |
| `aspect_detection_{train,val,test,challenge_test}.csv` | deteksi aspek level review |
| `review_clauses_ambiguous.csv` | klausa dengan polaritas bertentangan, dikeluarkan dari training |
| `gold_annotation_batch.csv` | 360 baris real (24 per sel) untuk verifikasi manusia |
| `manifest.json` | jumlah per sel, hash sha256-16 tiap berkas, seed, konfigurasi |

## Kolom sentimen

`review_id, review, aspect, clause, span_start, span_end, label, label_rule, split, source,
generator, template_id, n_words, cross_aspect`

- `label_rule` — aturan yang menetapkan label: `polarity_cue`, `contrast_right`,
  `weak_positive`, `negated_negative_exception`, `mild_hedge`, `factual_no_polarity`,
  `no_polarity`, `template_by_construction`. Gunakan untuk audit dan filter.
- `source` — `real_silver_v2` atau `synthetic`; `generator=template_v1` untuk sintetis,
  dengan `template_id` agar keluarganya bisa dikecualikan/ditimbang.

## Kebijakan label Neutral

Neutral dipakai hanya bila klausa **tidak memuat polaritas** dan salah satu:
pernyataan faktual/deskriptif tentang aspek (`factual_no_polarity`), evaluasi loyo
(`mild_hedge`: "lumayan", "biasa aja", "cukup", "standar"), atau aspek disebut tanpa
penilaian apa pun (`no_polarity`). Ini berbeda dari v2 yang memakai Neutral sebagai
sisa kelas (64% baris Neutral v2 tidak punya sinyal polaritas sama sekali, dan 3.503 span
v2 terpotong di tengah kalimat).

## Split

Dibagi **per review_id**, stratified menurut aspek pertama + sentimen keseluruhan:
train 70% / val 15% / test 15%. Review dengan teks identik dibuang sebelum split
(112 duplikat). Sintetis hanya masuk train/challenge; `test` 100% real.

## Batasan yang harus dibaca

- Label real tetap **silver berbasis aturan**, bukan gold. `baseline_rule_labeler_v3`
  mencetak 1.000 pada test karena test dilabeli oleh aturan yang sama — itu plafon, bukan
  bukti kualitas. Untuk itu tersedia `gold_annotation_batch.csv`.
- 129 klausa pendek (11,4% baris test) teksnya juga muncul di train karena review asli
  memang mengulang frasa; metrik tanpa baris itu dilaporkan terpisah
  (`frozen_test_excluding_train_clause_overlap`).
- Sintetis dibuat dari bank template + leksikon, jadi mudah bagi model leksikal
  (challenge F1 ~0,998). Nilainya adalah cakupan sel/kelas dan contoh Neutral, bukan
  generalisasi bahasa bebas.
- Tidak ada data Netral dari sumber asli untuk Packaging (72 baris v2); sel itu sekarang
  terisi ±540 baris, sebagian besar sintetis.

## Membangun ulang

```bash
python3 src/audit_v2.py        # audit dataset masuk -> metrics/audit_v2.json
python3 src/build_dataset.py   # -> data/*.csv + data/manifest.json (seed 20261201)
python3 src/validate.py        # cek skema, span, split, kontaminasi -> metrics/validation.json
python3 src/eval_baseline.py   # baseline TF-IDF+LR -> metrics/baseline_report.json
```

Konfigurasi: `config.yaml` (seed, target per sel, rasio split, tingkat noise).

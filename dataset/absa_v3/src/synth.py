"""Seeded synthetic review generator (template bank, aspect-scoped clauses).

Every generated review is assembled from clauses that are verbatim substrings,
so the clause text itself is the span target. Labels are fixed by construction
(the predicate decides the polarity); a post-check drops rows where the rule
labeler finds a different label, which would signal a build bug.
"""
from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

import lexicon as L

# entity = subject that any combinable predicate may follow ("{E} {P}")
# pos/neg = combinable predicates; full_pos/full_neg = standalone clauses
# neu_full = standalone factual/mediocre clause; neu_pred = combinable neutral predicate
BANK = {
    "Pengiriman": {
        "entity": ["pengiriman", "kurir", "ekspedisi", "paket", "resi", "proses kirim",
                   "pengantaran"],
        "pos": ["sangat cepat", "cepat banget", "cepat sekali", "tepat waktu",
                "sesuai jadwal", "lancar", "aman", "tidak telat", "ontime", "rapi",
                "sigap", "profesional", "cepat", "mulus"],
        "neg": ["sangat lambat", "lambat banget", "lama sekali", "telat", "berantakan",
                "sangat lama", "macet di gudang", "tidak jelas", "sangat lelet"],
        "full_pos": ["kurirnya ramah", "kurirnya sopan", "sampai lebih cepat dari estimasi",
                     "diantar dengan hati-hati", "tracking jelas", "resi cepat update",
                     "paket sampai dengan selamat", "pengirimannya sangat memuaskan",
                     "sampai sehari setelah pesan", "dikirim dengan rapi"],
        "full_neg": ["kurirnya kasar", "kurirnya tidak ramah", "paket dilempar",
                     "belum sampai sampai sekarang", "paketnya hilang", "paket nyasar",
                     "salah alamat", "tracking tidak update", "resi tidak bergerak",
                     "telat 3 hari", "telat seminggu", "diantar malam", "paket tertahan di gudang"],
        "neu_full": ["dikirim pakai JNE", "dikirim pakai J&T", "dikirim lewat SiCepat",
                     "estimasi 2 sampai 4 hari", "paket tiba hari kamis", "ongkir 15 ribu",
                     "resi sudah terupdate", "diantar oleh kurir langganan",
                     "paket dikirim dari Jakarta", "sudah diterima hari ini",
                     "pengiriman lewat ekspedisi biasa", "paket datang pagi",
                     "dikirim dengan COD", "paket sampai dalam 3 hari", "dikirim hari senin"],
        "neu_pred": ["biasa aja", "lumayan", "standar", "cukup", "oke lah",
                     "standar lah", "tidak terlalu cepat tidak terlalu lambat"],
        "pos_adj": ["cepat", "mulus", "lancar", "aman"],
        "neg_adj": ["lama", "lambat"],
    },
    "Produk / Barang": {
        "entity": ["produk", "barang", "kualitas", "bahan", "material", "mutu", "isi"],
        "pos": ["bagus banget", "sangat bagus", "berkualitas", "awet", "tahan lama",
                "kokoh", "kuat", "rapi", "mulus", "sesuai harga", "original", "tebal",
                "lembut", "nyaman dipakai", "tajam", "bersih", "wangi", "empuk"],
        "neg": ["jelek", "buruk", "mudah rusak", "cepat rusak", "tipis", "bocor", "retak",
                "bau", "murahan", "tidak awet", "cepat panas", "kasar", "pudar", "kempes",
                "mengelupas", "sangat tipis", "gampang rusak", "berjamur"],
        "full_pos": ["berfungsi dengan baik", "tidak mudah rusak", "awet dipakai",
                     "jahitannya rapi", "kualitasnya top", "tidak mengecewakan",
                     "bahannya tebal dan adem", "warnanya tidak mudah pudar",
                     "tombolnya berfungsi normal tapi empuk", "sangat memuaskan",
                     "tidak ada cacat sama sekali"],
        "full_neg": ["mengecewakan", "tidak berfungsi", "mati total", "cacat",
                     "jahitannya lepas", "tombolnya macet", "kualitasnya menurun",
                     "bau aneh", "warnanya pudar", "sudah rusak saat diterima",
                     "tidak bisa menyala", "baterainya cepat habis"],
        "neu_full": ["berukuran 30x40 cm", "bahannya katun", "warnanya hitam",
                     "isinya 2 pcs", "beratnya 500 gram", "memiliki 3 tombol",
                     "dibuat dari plastik", "ada lampu indikator", "berisi 1 unit",
                     "ukurannya sedang"],
        "neu_pred": ["berfungsi normal", "masih berfungsi", "biasa aja", "lumayan",
                     "standar", "cukup", "standar lah", "pas pasan", "oke lah"],
        "pos_adj": ["bagus", "awet", "kuat", "tebal"],
        "neg_adj": ["tipis", "jelek", "rapuh", "murahan"],
    },
    "Penjual / Toko": {
        "entity": ["penjual", "seller", "admin", "toko", "pelayanan", "respon", "cs",
                   "komunikasi"],
        "pos": ["sangat ramah", "ramah banget", "responsif", "sopan", "sabar", "teliti",
                "cepat", "informatif", "solutif", "amanah", "komunikatif", "sigap",
                "profesional", "sangat membantu"],
        "neg": ["slow respon", "jutek", "cuek", "kasar", "ketus", "lambat",
                "tidak informatif", "tidak profesional", "sangat lambat", "berbelit"],
        "full_pos": ["fast respon", "membalas chat dengan cepat", "menjawab semua pertanyaan",
                     "kooperatif sekali", "dibantu sampai barang diterima",
                     "mau ganti barang yang rusak", "sangat kooperatif"],
        "full_neg": ["tidak membalas chat", "dipersulit saat komplain",
                     "menyalahkan pembeli", "membalas dengan singkat", "jarang online",
                     "tidak tanggung jawab", "tidak mau mengganti barang rusak",
                     "chat tidak dibalas sama sekali"],
        "neu_full": ["membalas chat di jam kerja", "menggunakan bahasa formal",
                     "membalas via chat", "ada auto reply", "membalas dalam 1 hari",
                     "memakai template balasan", "aktif jam 9 sampai 5"],
        "neu_pred": ["biasa aja", "lumayan", "standar", "cukup", "standar lah", "oke lah"],
        "pos_adj": ["ramah", "cepat", "sopan"],
        "neg_adj": ["lambat", "jutek", "kasar"],
    },
    "Packaging": {
        "entity": ["packaging", "packing", "kemasan", "bungkus", "dus", "kardus", "box",
                   "plastik", "bubble wrap"],
        "pos": ["sangat rapi", "rapi banget", "aman", "sangat aman", "tebal", "rapat",
                "kuat", "kokoh", "kedap air", "protektif", "rapi", "bersih", "wangi"],
        "neg": ["rusak", "penyok", "robek", "bocor", "basah", "kotor", "kurang rapi",
                "tipis", "sangat tipis", "hancur", "penuh penyok", "berbau", "kotor"],
        "full_pos": ["dilapisi bubble wrap", "tidak ada penyok", "double packing",
                     "dilakban rapi", "tidak ada kerusakan", "aman sampai tujuan",
                     "dikemas dengan hati-hati", "isi tidak tergores",
                     "sangat rapi dan aman", "dilapisi bubble wrap dua lapis",
                     "dilakban rapat sekali", "dikemas rapi dan aman",
                     "bubble wrap tebal dan rapat", "tidak ada lecet sama sekali"],
        "full_neg": ["hanya pakai plastik", "tidak ada bubble wrap", "segel rusak",
                     "lakban lepas", "isi berhamburan", "penyok di sudut",
                     "kemasan sudah penyok saat diterima",
                     "barang lecet karena packing minim", "kardus sudah basah",
                     "tidak dilapisi apa pun", "kemasan sobek di tengah",
                     "bubble wrap cuma satu lapis tipis"],
        "neu_full": ["pakai bubble wrap", "pakai kardus", "pakai plastik", "dilakban",
                     "ada segel", "dikemas dalam dus", "pakai kertas",
                     "dikirim dalam box", "ada bubble wrap satu lapis",
                     "dibungkus dua lapis", "pakai kardus bekas", "ada stiker fragile",
                     "dikirim pakai dus kecil", "dilapisi kertas koran",
                     "pakai kantong plastik", "dikemas dalam plastik bening"],
        "neu_pred": ["biasa aja", "standar", "lumayan", "cukup", "standar lah", "oke lah",
                     "sama seperti toko lain", "standar packing online shop"],
        "pos_adj": ["rapi", "aman", "tebal", "kuat"],
        "neg_adj": ["tipis", "rusak", "penyok"],
    },
    "Kesesuaian Produk": {
        "entity": ["produk", "barang", "ukuran", "warna", "model", "spesifikasi",
                   "isi paket", "dimensi", "motif", "tipe", "varian", "bahan"],
        "pos": ["sesuai", "pas", "tepat", "sama persis", "sesuai banget", "cocok",
                "identik", "sesuai sekali"],
        "neg": ["tidak sesuai", "beda", "meleset", "tidak pas", "tidak cocok",
                "berbeda", "jauh beda"],
        "full_pos": ["sesuai deskripsi", "sesuai foto", "sesuai gambar", "sesuai pesanan",
                     "sesuai ekspektasi", "sesuai ukuran", "persis seperti di foto",
                     "tidak ada beda", "cocok dengan deskripsi", "sesuai spesifikasi",
                     "tepat seperti yang dijelaskan", "sesuai harapan",
                     "sama persis dengan gambar", "sesuai keterangan varian",
                     "ukurannya pas seperti di deskripsi", "warnanya persis seperti foto",
                     "modelnya sama dengan gambar", "tidak ada selisih ukuran"],
        "full_neg": ["tidak sesuai deskripsi", "tidak sesuai foto", "beda dengan foto",
                     "jauh lebih kecil", "salah warna", "salah ukuran", "beda model",
                     "tidak seperti gambar", "meleset dari deskripsi",
                     "tidak sesuai pesanan", "ukurannya tidak sesuai",
                     "warnanya berbeda", "lebih kecil dari foto",
                     "tidak sesuai ekspektasi", "motifnya beda dengan gambar",
                     "ukurannya meleset 2 cm", "isinya kurang dari deskripsi",
                     "warna yang dikirim tidak cocok"],
        "neu_full": ["ukuran sama dengan yang di deskripsi", "warna sama dengan yang di foto",
                     "model sama dengan yang di gambar", "ukurannya 30x40 cm",
                     "beratnya 500 gram", "spesifikasi sama dengan yang tercantum",
                     "dimensinya 30x40 cm", "warna sesuai kolom varian",
                     "ukuran sama seperti yang di gambar", "isinya 2 pcs"],
        "neu_pred": ["sesuai harga", "sesuai harganya", "biasa aja", "lumayan sesuai",
                     "agak sesuai", "mirip foto", "cukup sesuai", "standar",
                     "tidak terlalu mirip", "mirip sama foto", "mirip gambar",
                     "hampir sama", "sama aja", "lumayan mirip"],
        "pos_adj": ["sesuai", "pas", "tepat"],
        "neg_adj": ["beda", "meleset"],
    },
}

TPL_POS = ["{E} {P}", "{E} {P} banget", "{E} {P} sekali", "jujur {E} {P}",
           "menurut saya {E} {P}", "{E} memang {P}", "{E} {P} dan {P2}",
           "{E} {P}, mantap", "{F}", "menurut saya {F}", "jujur {F}", "{F} banget"]
TPL_NEG = ["{E} {P}", "{E} {P} banget", "{E} {P} sekali", "sayangnya {E} {P}",
           "jujur {E} {P}", "{E} {P} dan {P2}", "{E} {P}, kapok",
           "menurut saya {E} {P}", "{E} kurang {A}", "{F}", "sayangnya {F}",
           "jujur {F}", "{F} banget"]
TPL_NEU = ["{F}", "{F}", "menurut saya {F}", "{E} {P}", "jujur {E} {P}",
           "menurut saya {E} {P}", "{E} {P} ya kak", "kalau soal {E}, {P}",
           "soal {E} {P}", "{E} {P} sih", "{F}, tidak lebih"]

NEU_ADJ = {"Pengiriman": ["cepat", "lama"], "Produk / Barang": ["bagus", "tebal"],
           "Penjual / Toko": ["ramah", "cepat"], "Packaging": ["rapi", "tebal"],
           "Kesesuaian Produk": ["sesuai", "pas"]}

FILLER_HEAD = ["", "", "", "", "Alhamdulillah ", "Makasih kak ", "Terima kasih kak, ",
               "Mantap, ", "Oke banget, "]
FILLER_TAIL = ["", "", "", ". Terima kasih.", ". Sukses terus.", ". Next order lagi.",
               ". Puas!", ". Recommended!"]

NOASPECT = {
    "Positive": ["Mantap, puas banget!", "Puas, recommended!", "Top banget, sip!",
                 "Mantap, tidak mengecewakan.", "Oke banget, suka!", "Puas, terima kasih.",
                 "Keren, worth it banget.", "Sip, mantap, terima kasih."],
    "Negative": ["Kapok beli di sini.", "Nyesel, buang uang.", "Kecewa, tidak sesuai harapan.",
                 "Buruk, jangan beli.", "Kapok, nyesel banget.", "Percuma, buang buang uang.",
                 "Jelek, tidak akan beli lagi."],
    "Neutral": ["B aja.", "Lumayan lah.", "Standar.", "Oke lah.", "Biasa aja.",
                "Cukup, tidak ada yang istimewa.", "Lumayan, standar lah.",
                "B aja sih, tidak ada yang istimewa."],
}

SLANG = {"tidak": "gak", "banget": "bgt", "yang": "yg", "dengan": "dgn", "sudah": "udah",
         "belum": "belom", "untuk": "utk", "sekali": "bgt", "sangat": "bener",
         "saya": "aku", "tapi": "tp", "memang": "emang", "menurut": "menurut"}
PROTECTED = (set(L.POLARITY_WORDS) | set(L.NEGATORS) | set(L.DOWNTONERS)
             | set(L.INTENSIFIERS) | {p for p in L.NEUTRAL_PHRASES}
             | {w for ws in L.ANCHORS.values() for w in ws}
             | {w for b in BANK.values() for k in ("entity", "neu_full", "neu_pred")
                for w in b[k]})


@dataclass
class SynthRow:
    review_id: str
    review: str
    aspect: str
    clause: str
    label: str
    template_id: str
    holdout: bool


def _tid(aspect: str, label: str, tpl: str) -> str:
    return f"{aspect}|{label}|{hashlib.sha1(tpl.encode()).hexdigest()[:6]}"


def _is_holdout(tid: str, share: float) -> bool:
    return (int(hashlib.sha1(tid.encode()).hexdigest()[:8], 16) % 10000) < share * 10000


def _noise(text: str, rng: random.Random, cfg: dict) -> str:
    out = []
    for w in text.split(" "):
        lw = re.sub(r"[^a-zA-Z]", "", w).lower()
        if rng.random() < cfg.get("slang_rate", 0.0) and lw in SLANG:
            w = SLANG[lw]
            lw = re.sub(r"[^a-zA-Z]", "", w).lower()
        if (rng.random() < cfg.get("typo_rate", 0.0) and len(lw) >= 5
                and lw not in PROTECTED):
            i = rng.randrange(1, len(lw) - 1)
            w = lw[:i] + lw[i + 1:]
        out.append(w)
    text = " ".join(out)
    if rng.random() < cfg.get("caps_rate", 0.0):
        text = text.upper()
    return text


def _fill(tpl: str, aspect: str, label: str, rng: random.Random) -> str:
    b = BANK[aspect]
    pool = {"Positive": b["pos"] + [None], "Negative": b["neg"] + [None],
            "Neutral": b["neu_pred"]}[label]
    p = rng.choice(pool)
    p2 = rng.choice(pool)
    while p2 == p and len(pool) > 2:
        p2 = rng.choice(pool)
    full_pool = {"Positive": b["full_pos"], "Negative": b["full_neg"],
                 "Neutral": b["neu_full"]}[label]
    f = rng.choice(full_pool)
    return tpl.format(E=rng.choice(b["entity"]), P=p or p2, P2=p2 or p,
                      F=f, A=rng.choice(b["pos_adj"]),
                      A2=rng.choice(NEU_ADJ[aspect]))


def _make_clause(level: str, aspect: str, rng: random.Random, seen: set[str],
                 noise_cfg: dict) -> tuple[str, str] | None:
    tpls = {"Positive": TPL_POS, "Negative": TPL_NEG, "Neutral": TPL_NEU}[level]
    for _ in range(60):
        tpl = rng.choice(tpls)
        text = re.sub(r"\s+", " ", _fill(tpl, aspect, level, rng)).strip()
        text = re.sub(r"\s+", " ", text)
        if rng.random() < 0.5:
            text = _noise(text, rng, noise_cfg)
        if text in seen or len(text.split()) < 2:
            continue
        if not _label_ok(text, level):
            continue
        seen.add(text)
        return text, _tid(aspect, level, tpl)
    return None


def _label_ok(clause: str, label: str) -> bool:
    got = L.classify(clause).label
    return got == label


def _join(texts: list[str], labels: list[str], rng: random.Random) -> str:
    out = texts[0]
    for i in range(1, len(texts)):
        if labels[i - 1] != labels[i]:
            sep = rng.choice([". Tapi ", ". Sayangnya ", ", tapi "])
        else:
            sep = rng.choice([". ", ". ", ", ", " dan ", ". "])
        out += sep + texts[i]
    out = out.strip()
    return out[0].upper() + out[1:] if out else out


def generate(target_per_cell: dict[tuple[str, str], int], seed: int, cfg: dict,
             n_reviews: int, n_no_aspect: int) -> tuple[list[SynthRow], list[dict]]:
    rng = random.Random(seed)
    noise_cfg = cfg["noise"]
    holdout_share = cfg["template_holdout_share"]

    cells: dict[tuple[str, str], list[tuple[str, str]]] = {}
    exhausted: dict[str, int] = {}
    global_seen: set[str] = set()
    for (aspect, label), need in target_per_cell.items():
        got: list[tuple[str, str]] = []
        for _ in range(max(0, need)):
            c = _make_clause(label, aspect, rng, global_seen, noise_cfg)
            if c is None:
                exhausted[f"{aspect}|{label}"] = need - len(got)
                break
            got.append(c)
        cells[(aspect, label)] = got

    bags: dict[tuple[str, str], list[tuple[str, str]]] = {}
    remaining: dict[tuple[str, str], int] = {}
    for key, items in cells.items():
        bag = items[:]
        rng.shuffle(bag)
        bags[key] = bag
        remaining[key] = len(bag)

    rows: list[SynthRow] = []
    reviews: list[dict] = []

    def take(cell: tuple[str, str]) -> tuple[str, str]:
        remaining[cell] -= 1
        return bags[cell].pop()

    guard = 0
    while any(v > 0 for v in remaining.values()) and guard < 400000:
        guard += 1
        live = [c for c, n in remaining.items() if n > 0]
        if not live:
            break
        k = min(rng.choices([1, 2, 3, 4], weights=[0.42, 0.30, 0.19, 0.09])[0], len(live))
        weights = [remaining[c] for c in live]
        chosen: list[tuple[str, str]] = []
        for _ in range(k * 8):
            if len(chosen) >= k:
                break
            c = rng.choices(live, weights=weights)[0]
            if any(c[0] == x[0] for x in chosen):
                continue
            chosen.append(c)
        if not chosen:
            break
        picked = [take(c) for c in chosen]
        asp_list = [c[0] for c in chosen]
        lab_list = [c[1] for c in chosen]

        head = rng.choice(FILLER_HEAD)
        tail = rng.choice(FILLER_TAIL)
        body = _join([c for c, _ in picked], lab_list, rng)
        first = picked[0][0]
        if head and sum(ch.isupper() for ch in first) > 3:
            head = ""            # keep an all-caps clause verbatim at the start
        if head:
            picked[0] = (first[0].lower() + first[1:], picked[0][1])
            review = (head + body[0].lower() + body[1:] + tail).strip()
        else:
            picked[0] = (first[0].upper() + first[1:], picked[0][1])
            review = (body + tail).strip()
        review = re.sub(r"\s+", " ", review)
        rid = f"SYN-{len(reviews) + 1:05d}"
        reviews.append({"review_id": rid, "review": review,
                        "aspects": sorted(set(asp_list)), "labels": lab_list,
                        "source": "synthetic", "generator": cfg.get("generator", "template_v1")})
        for asp, lab, (text, tid) in zip(asp_list, lab_list, picked):
            rows.append(SynthRow(rid, review, asp, text, lab, tid,
                                 _is_holdout(tid, holdout_share)))

    # exact duplicate review text would double-count one review in detection
    keep: dict[str, str] = {}
    drop: set[str] = set()
    for r in reviews:
        if r["review"] in keep:
            drop.add(r["review_id"])
        else:
            keep[r["review"]] = r["review_id"]
    if drop:
        rows = [r for r in rows if r.review_id not in drop]
        reviews = [r for r in reviews if r["review_id"] not in drop]
        renum = {r["review_id"]: f"SYN-{i + 1:05d}" for i, r in enumerate(reviews)}
        for r in reviews:
            r["review_id"] = renum[r["review_id"]]
        rows = [SynthRow(renum[r.review_id], r.review, r.aspect, r.clause, r.label,
                         r.template_id, r.holdout) for r in rows]

    # aspect-free reviews: negatives for the detection task
    used_texts = {r["review"] for r in reviews}
    neg_pool = [s for v in NOASPECT.values() for s in v]
    made = 0
    attempts = 0
    while made < n_no_aspect and attempts < n_no_aspect * 40:
        attempts += 1
        a = rng.choice(neg_pool)
        text = a if rng.random() < 0.4 else f"{a} {rng.choice(neg_pool)}"
        text = _noise(text, rng, noise_cfg)
        if text in used_texts:
            continue
        if any(L.assign_aspect(c.text)[0] for c in L.segment(text)):
            continue
        used_texts.add(text)
        rid = f"SYN-{len(reviews) + 1:05d}"
        reviews.append({"review_id": rid, "review": text, "aspects": [], "labels": [],
                        "source": "synthetic", "generator": cfg.get("generator", "template_v1")})
        made += 1
    reviews_info = {"exhausted": exhausted, "no_aspect_made": made}
    return rows, reviews, reviews_info

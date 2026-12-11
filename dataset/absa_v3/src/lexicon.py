"""Clause segmentation, aspect anchoring and aspect-scoped sentiment scoring."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

ASPECTS = ["Pengiriman", "Produk / Barang", "Penjual / Toko", "Packaging", "Kesesuaian Produk"]
LABELS = ["Positive", "Negative", "Neutral"]

# --- aspect anchors (word-level, Indonesian e-commerce review domain) --------
ANCHORS = {
    "Pengiriman": [
        "pengiriman", "pengirim", "dikirim", "mengirim", "kirim", "kurir", "ekspedisi",
        "resi", "ongkir", "ongkos kirim", "antar", "diantar", "diterima", "sampai",
        "paket", "jne", "jnt", "sicepat", "anteraja", "pos indonesia", "grab", "gosend",
        "wahana", "ninja", "spx", "paxel", "estimasi", "tracking", "lacak", "alamat",
        "cod", "tiba", "pengantaran", "delay",
    ],
    "Produk / Barang": [
        "produk", "barang", "kualitas", "mutu", "bahan", "material", "ukuran", "warna",
        "fungsi", "berfungsi", "rusak", "kerusakan", "cacat", "pecah", "retak", "bocor",
        "macet", "awet", "ketahanan", "jahitan", "tekstur", "fitur", "suara", "baterai",
        "layar", "mesin", "pointer", "mouse", "keyboard", "original", "ori", "orisinil",
        "palsu", "kw", "tiruan", "ketebalan", "kotak", "isi", "gagang", "kabel", "adaptor",
        "sensor", "kamera", "speaker", "volume", "tombol", "lampu", "bau", "wangi",
    ],
    "Penjual / Toko": [
        "penjual", "seller", "seler", "toko", "admin", "pelayanan", "pelayan",
        "respon", "respons", "responsif", "fast respon", "slow respon", "ramah", "jutek",
        "chat", "balas", "membalas", "komunikasi", "cs", "customer service", "dilayani",
        "sopan", "kasar", "cuek", "ketus", "informasi", "dijawab",
    ],
    "Packaging": [
        "packaging", "packing", "kemasan", "bungkus", "bubble wrap", "bubble", "dus",
        "kardus", "plastik", "lakban", "segel", "pelindung", "box", "pack", "bubel",
        "wrapping", "kertas", "karet", "styrofoam", "kantong",
    ],
    "Kesesuaian Produk": [
        "tidak sesuai", "kurang sesuai", "sesuai", "ketidaksesuaian", "beda", "berbeda",
        "deskripsi", "foto", "gambar", "ekspektasi", "spesifikasi", "varian", "model",
        "replika", "meleset", "salah warna", "salah ukuran", "beda warna", "beda ukuran",
        "beda model",
    ],
}

ANCHOR_RE = {
    a: re.compile(r"\b(?:" + "|".join(sorted((re.escape(w) for w in ws), key=len, reverse=True)) + r")(?:nya)?\b", re.I)
    for a, ws in ANCHORS.items()
}

# anchors that are too generic on their own to prove the aspect
WEAK = {
    "Pengiriman": {"sampai", "diterima", "paket", "kirim", "estimasi", "tiba", "alamat", "cod"},
    "Produk / Barang": {"ukuran", "warna", "isi", "kotak", "bau", "suara", "model", "fungsi"},
    "Penjual / Toko": {"informasi"},
    "Packaging": {"kertas", "plastik", "karet", "kantong"},
    "Kesesuaian Produk": {"foto", "gambar", "model", "deskripsi", "varian", "spesifikasi"},
}

# --- polarity lexicons ------------------------------------------------------
POS_PHRASES = [
    "bagus banget", "bagus sekali", "sangat bagus", "sangat memuaskan", "tidak mengecewakan",
    "tidak murahan", "sesuai deskripsi", "sesuai foto", "sesuai gambar", "sesuai pesanan",
    "sesuai ekspektasi", "sesuai harapan", "sesuai ukuran", "tidak ada masalah",
    "tepat waktu", "on time", "fast respon", "tahan lama", "anti air", "berfungsi dengan baik",
    "bagus", "baik", "mantap", "mantul", "puas", "memuaskan", "sesuai", "awet", "cepat",
    "ramah", "responsif", "aman", "mulus", "tebal", "kokoh", "kuat", "original", "ori",
    "orisinil", "elegan", "mewah", "terbaik", "rapi", "rapih", "amanah", "recommended",
    "rekomen", "worth", "murah", "terjangkau", "bersih", "wangi", "lengkap", "jelas",
    "teliti", "sopan", "sabar", "sigap", "gesit", "solutif", "membantu", "informatif",
    "cakep", "keren", "presisi", "halus", "lembut", "empuk", "tajam", "kedap", "rapat",
    "nyaman", "senang", "suka", "top", "sip", "bener", "benar", "asli", "berkualitas",
    "bermutu", "proaktif", "memuaskan",
]

# positive words that only state "it works" -> weak, never enough alone for Positive
WEAK_POS = {"berfungsi", "oke", "bisa dipakai", "jalan"}

NEG_PHRASES = [
    "kurang bagus", "tidak bagus", "kurang rapi", "tidak rapi", "tidak berfungsi",
    "tidak bisa", "tidak menyala", "tidak nyala", "tidak sesuai", "kurang sesuai",
    "salah kirim", "kurang kirim", "belum sampai", "tidak sampai", "salah alamat",
    "tidak tepat waktu", "tidak ramah", "slow respon", "lama banget", "mahal banget",
    "cepat rusak", "mudah rusak", "gampang rusak", "tidak memuaskan", "sangat kecewa",
    "buruk", "jelek", "jlek", "kecewa", "mengecewakan", "lambat", "telat", "lama",
    "terlambat", "rusak", "cacat", "pecah", "retak", "bocor", "macet", "error", "gagal",
    "mati", "tipis", "robek", "penyok", "penyet", "lecet", "kotor", "berjamur", "bau",
    "palsu", "kw", "tiruan", "beda", "berbeda", "meleset", "hilang", "jutek", "kasar",
    "cuek", "ketus", "lelet", "ribet", "mahal", "kemahalan", "boros", "parah", "kapok",
    "nyesel", "menyesal", "dibohongi", "berisik", "bising", "panas", "lembek", "getar",
    "buram", "dangkal", "murahan", "kekecilan", "kebesaran", "keriput", "kempes",
    "rembes", "seret", "pincang", "mengelupas", "luntur", "sempit", "longgar",
]

DOWNTONERS = ["agak", "sedikit", "lumayan", "cukup", "sekadar", "sekedar", "relatif", "masih"]
INTENSIFIERS = ["sangat", "banget", "bgt", "sekali", "super", "amat", "paling", "bener"]
NEGATORS = ["tidak", "tak", "bukan", "belum", "kurang", "gak", "enggak", "nggak", "ga", "ngga",
            "tdk", "gk", "jangan", "tanpa"]
# words that can sit between a negator and the polarity word it governs
NEG_SKIP = {"begitu", "terlalu", "sangat", "banget", "bisa", "ada", "pernah", "juga",
            "masih", "sama", "sekali", "lantas", "pernah"}

# phrases whose negative word is actually praise
NEG_EXCEPTIONS = ["tidak mengecewakan", "tidak murahan", "tidak buruk", "tidak jelek",
                  "belum pernah kecewa", "tidak pernah kecewa", "tidak ada masalah",
                  "gak ada masalah", "nggak ada masalah", "tidak menyesal"]

# explicit neutral / mild cues: mediocre or flat evaluation
NEUTRAL_PHRASES = [
    "biasa aja", "biasa saja", "standar", "sewajarnya", "lumayan", "cukup", "oke lah",
    "cukup baik", "sesuai harga", "sesuai harganya", "masih wajar", "asal jalan",
    "asal nyala", "sama seperti yang lain", "biasa", "sedang", "menengah", "pas pasan",
    "fungsi normal", "normal", "tetap berfungsi", "masih berfungsi", "sesuai standar",
    "lumayan lah", "not bad", "boleh lah", "cukup lah",
]

# descriptive cues: the clause states a fact about the aspect, no evaluation
FACT_CUES = ["pakai", "menggunakan", "dengan", "via", "lewat", "berisi", "isinya",
             "berupa", "terbuat", "ukuran", "warna", "jumlah", "berat", "pcs", "hari",
             "langsung", "sudah", "dari"]

CONTRAST_RE = re.compile(
    r"\b(tapi|tetapi|namun|sedangkan|padahal|walaupun|meskipun|tp|sayangnya|minusnya|"
    r"kekurangannya|soalnya|untungnya|untung)\b", re.I)
SPLIT_WORD_RE = re.compile(r"\b(dan|serta|juga|lalu|kemudian)\b", re.I)
BOUNDARY_RE = re.compile(r"[.!?;\n|]+|,(?=\s)")
SENTENCE_END_RE = re.compile(r"[.!?;\n]")

POS_SET = sorted(POS_PHRASES, key=len, reverse=True)
NEG_SET = sorted(NEG_PHRASES, key=len, reverse=True)
NEU_SET = sorted(NEUTRAL_PHRASES, key=len, reverse=True)


def _phrase_re(phrases: Iterable[str]) -> re.Pattern:
    return re.compile(r"(?<![a-z])(" + "|".join(re.escape(p) for p in phrases) + r")(?![a-z])", re.I)


POS_RE, NEG_RE, NEU_RE = _phrase_re(POS_SET), _phrase_re(NEG_SET), _phrase_re(NEU_SET)
TOKEN_RE = re.compile(r"[a-z]+")
POLARITY_WORDS = {w for p in POS_PHRASES + NEG_PHRASES for w in p.split()}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


# --- clause segmentation ----------------------------------------------------
@dataclass(frozen=True)
class Clause:
    start: int
    end: int
    text: str

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def _trim(text: str, a: int, b: int) -> tuple[int, int]:
    while a < b and (text[a].isspace() or text[a] in ".,;:!?|"):
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    while b > a and text[b - 1] in ".,;:!?|":
        b -= 1
        while b > a and text[b - 1].isspace():
            b -= 1
    return a, b


def _split_points(text: str, a: int, b: int) -> list[int]:
    pts = [m.start() for m in BOUNDARY_RE.finditer(text, a, b)]
    pts += [m.start() for m in CONTRAST_RE.finditer(text, a, b)]
    pts += [m.start() for m in SPLIT_WORD_RE.finditer(text, a, b)]
    return sorted({p for p in pts if a < p < b})


def aspect_hits(text: str) -> dict[str, int]:
    hits = {}
    for asp, rx in ANCHOR_RE.items():
        n = len(rx.findall(text))
        if n:
            hits[asp] = n
    return hits


def _clauses(text: str, a: int, b: int, depth: int = 0) -> list[Clause]:
    a2, b2 = _trim(text, a, b)
    if b2 <= a2:
        return []
    seg = text[a2:b2]
    if len(seg.split()) <= 1:
        return [Clause(a2, b2, seg)]

    hits = aspect_hits(seg)
    need_split = len(hits) > 1 or bool(CONTRAST_RE.search(seg)) or len(seg.split()) > 45
    if need_split and depth < 4:
        pts = [p for p in _split_points(text, a2, b2)
               if text[a2:p].strip() and text[p:b2].strip()]
        if pts:
            best, best_score = None, -1.0
            for p in pts:
                left, right = text[a2:p], text[p:b2]
                lh, rh = aspect_hits(left), aspect_hits(right)
                score = float(len(lh) > 0) + float(len(rh) > 0) + (len(lh) + len(rh) - len(hits))
                if CONTRAST_RE.match(right.strip()):
                    score += 0.5
                if score > best_score:
                    best, best_score = p, score
            if best is not None and best_score > 0:
                return _clauses(text, a2, best, depth + 1) + _clauses(text, best, b2, depth + 1)
    return [Clause(a2, b2, seg)]


def segment(text: str) -> list[Clause]:
    text = str(text)
    raw: list[Clause] = []
    for m in re.finditer(r"[^.!?;\n]+[.!?;]*", text):
        raw.extend(_clauses(text, m.start(), m.end()))

    # a 1-3 word fragment without any cue ("dan foto") belongs to the clause before it
    merged: list[Clause] = []
    for c in raw:
        if (merged and c.n_words <= 3 and not _has_cue(c.text)
                and not SENTENCE_END_RE.search(text[merged[-1].end:c.start])):
            prev = merged.pop()
            a, b = _trim(text, prev.start, c.end)
            merged.append(Clause(a, b, text[a:b]))
        else:
            merged.append(c)
    return [c for c in merged if c.text.strip()]


# --- sentiment scoring ------------------------------------------------------
@dataclass
class SentimentResult:
    label: str          # Positive | Negative | Neutral | Unknown
    rule: str
    pos_score: float
    neg_score: float


def _prep(text: str) -> tuple[str, int]:
    """Lowercase and mask praise-exceptions ("tidak mengecewakan")."""
    low = norm(text)
    n_exc = 0
    for exc in NEG_EXCEPTIONS:
        if exc in low:
            n_exc += low.count(exc)
            low = low.replace(exc, "x" * len(exc))
    return low, n_exc


def _tokens(low: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(low)]


def _negated_positions(low: str, tokens, neg_spans) -> set[int]:
    """Token indices negated by a negator, one polarity head per negator."""
    out: set[int] = set()
    for i, (tok, s, e) in enumerate(tokens):
        if tok not in NEGATORS:
            continue
        if any(np_s == s and e <= np_e for np_s, np_e in neg_spans):
            continue  # this negator belongs to a fixed negative phrase ("kurang bagus")
        for j in (i + 1, i + 2):
            if j >= len(tokens):
                break
            tj = tokens[j][0]
            if tj in POLARITY_WORDS:
                out.add(j)
                break
            if tj in NEG_SKIP:
                continue
            break
    return out


def _inside(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    return any(s <= span[0] and span[1] <= e for s, e in spans)


def _score(low: str) -> tuple[float, float, int, int]:
    """(pos, neg, strong_pos, strong_neg); strong = not downtoned and not weak."""
    tokens = _tokens(low)
    pos_spans = [m.span() for m in POS_RE.finditer(low)]
    neg_spans = [m.span() for m in NEG_RE.finditer(low)]
    negated_idx = _negated_positions(low, tokens, neg_spans)

    def ctx(start: int, end: int):
        idx = [i for i, (_t, s, e) in enumerate(tokens) if s < end and e > start]
        overlap = any(i in negated_idx for i in idx)
        before = [tokens[i][0] for i in idx[:1]]
        pre = [tokens[i][0] for i in range(max(0, (idx[0] if idx else 0) - 2),
                                        (idx[0] if idx else 0))]
        intense = any(t in INTENSIFIERS for t in pre)
        down = any(t in DOWNTONERS for t in pre)
        return overlap, intense, down

    pos = neg = 0.0
    strong_pos = strong_neg = 0
    for m in POS_RE.finditer(low):
        if _inside(m.span(), neg_spans):
            continue
        negated, intense, down = ctx(*m.span())
        weight = 2.0 if intense else 1.0
        weak = m.group().lower() in WEAK_POS
        if weak:
            weight *= 0.5
        if down:
            weight *= 0.4
        if negated:
            neg += weight
            strong_neg += int(not down)
        else:
            pos += weight
            strong_pos += int(not down and not weak)
    for m in NEG_RE.finditer(low):
        if _inside(m.span(), pos_spans):
            continue
        negated, intense, down = ctx(*m.span())
        weight = 2.0 if intense else 1.0
        if down:
            weight *= 0.5
        if negated:
            pos += weight * 0.5
            strong_pos += int(not down)
        else:
            neg += weight
            strong_neg += int(not down)
    return pos, neg, strong_pos, strong_neg


def classify(clause: str) -> SentimentResult:
    """Three-way aspect sentiment for one clause.

    Contrast: when a clause both praises and criticises, the part after the
    contrast marker carries the operative judgement about that aspect.
    """
    low, n_exc = _prep(clause)
    pos, neg, sp, sn = _score(low)
    used_rule = "polarity_cue"

    if pos > 0 and neg > 0:
        m = CONTRAST_RE.search(low)
        if m and len(low[m.end():].split()) >= 2:
            rp, rn, rsp, rsn = _score(low[m.end():])
            if rp != rn:
                pos, neg, sp, sn = rp, rn, rsp, rsn
                used_rule = "contrast_right"

    has_neutral = bool(NEU_RE.search(low))
    if has_neutral and sp == 0 and sn == 0:
        return SentimentResult("Neutral", "mild_hedge", pos, neg)
    if pos > 0 and neg == 0:
        return SentimentResult("Positive", used_rule if sp else "weak_positive", pos, neg)
    if neg > 0 and pos == 0:
        return SentimentResult("Negative", used_rule if sn else "weak_negative", pos, neg)
    if pos > 0 and neg > 0:
        return SentimentResult("Neutral", "mixed_conflict", pos, neg)
    if n_exc:
        return SentimentResult("Positive", "negated_negative_exception", 0.0, 0.0)
    if has_neutral:
        return SentimentResult("Neutral", "mild_hedge", 0.0, 0.0)
    if any(re.search(r"\b" + re.escape(f) + r"\b", low) for f in FACT_CUES):
        return SentimentResult("Neutral", "factual_no_polarity", 0.0, 0.0)
    # aspect mentioned with no evaluation at all: neutral by ABSA convention
    return SentimentResult("Neutral", "no_polarity", 0.0, 0.0)


def _has_cue(text: str) -> bool:
    low, n_exc = _prep(text)
    p, n, _, _ = _score(low)
    return bool(n_exc or NEU_RE.search(low) or p or n)


def assign_aspect(clause: str) -> tuple[str | None, dict[str, int]]:
    """Pick the aspect a clause mainly talks about; weak anchors alone do not count."""
    hits = aspect_hits(clause)
    if not hits:
        return None, {}
    low = norm(clause)
    strong = {}
    for asp, n in hits.items():
        found = {w.lower() for w in ANCHOR_RE[asp].findall(low)}
        if n == 1 and found and found <= WEAK.get(asp, set()):
            continue
        strong[asp] = n
    pool = strong or hits
    first = {}
    for asp in pool:
        m = ANCHOR_RE[asp].search(low)
        first[asp] = m.start() if m else 10 ** 6
    best = max(pool, key=lambda a: (pool[a], -first[a]))
    return best, hits

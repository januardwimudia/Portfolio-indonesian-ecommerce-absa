import os
import re
from pathlib import Path


# ============================================================
# Project Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

REPORTS_DIR = PROJECT_DIR / "output" / "reports"
SAMPLE_REVIEW_DIR = PROJECT_DIR / "sample review"


# ============================================================
# API Configuration
# ============================================================

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://localhost:8000",
).rstrip("/")

HEALTH_ENDPOINT = f"{API_BASE_URL}/health"
ABSA_PREDICT_ENDPOINT = f"{API_BASE_URL}/absa/predict"
ABSA_PREDICT_BULK_ENDPOINT = f"{API_BASE_URL}/absa/predict/bulk"
ABSA_CSV_ENDPOINT = f"{API_BASE_URL}/absa/predict/csv"

HEALTH_TIMEOUT = 5
HEALTH_CACHE_TTL = 10
REQUEST_TIMEOUT = 600
ABSA_DETECTION_BATCH_SIZE = 32  # reviews per detection forward
ABSA_SENTIMENT_BATCH_SIZE = 64  # (review, aspect) pairs per sentiment forward
ABSA_FIXTURE_PATH = PROJECT_DIR / "test" / "fixtures" / "absa_response.json"


# ============================================================
# Input Validation Limits (Shared by API & Dashboard)
# ============================================================

MAX_CSV_SIZE = 5 * 1024 * 1024  # 5 MiB
MAX_MULTILINE_SIZE = 5 * 1024 * 1024  # 5 MiB UTF-8 request-body limit
MAX_REVIEWS = 3000
MAX_REVIEW_CHARS = 600

# Dashboard progress bar: reviews per POST /absa/predict/bulk chunk (option B).
try:
    CSV_CHUNK_SIZE = max(1, int(os.getenv("ABSA_CSV_CHUNK_SIZE", "100")))
except ValueError:
    CSV_CHUNK_SIZE = 100

ABSA_ASPECT_NAMES = [
    "Pengiriman",
    "Produk / Barang",
    "Penjual / Toko",
    "Packaging",
    "Kesesuaian Produk",
]


# ============================================================
# Word Cloud Stopwords (Pure Python; NLTK/Sastrawi loaded lazily in UI)
# ============================================================
# Curated to preserve informative polarity/speed cues ("mantap", "oke", "lama").
MANUAL_STOPWORDS = {
    "yg", "dgn", "klo", "kalo", "utk", "krn", "karna", "dr", "dlm", "pd",
    "gak", "gk", "ga", "nggak", "enggak", "engga", "ngga", "nggaak", "gaa", "ndak",
    "tdk", "tak", "bkn", "blm", "belom", "udh", "udah", "sdh", "dah", "aja",
    "aj", "jg", "juga", "jd", "jadi", "bgt", "banget", "amat", "sangat", "sekali",
    "lbh", "lebih", "krg", "kurang", "sm", "sama", "dpt", "dapet", "dapat", "bisa",
    "bs", "blh", "boleh", "msh", "masih", "lg", "lagi", "kembali", "balik", "tetep",
    "tetap", "ttp", "kaya", "kayak", "kek", "gitu", "gini", "begitu", "begini", "gmn",
    "gimana", "gmna", "bagaimana", "knp", "kenapa", "mengapa", "dimana", "dmn", "kapan", "siapa",
    "sih", "deh", "dong", "nih", "tuh", "mah", "lah", "kah", "pun", "kan",
    "kok", "yah", "ya", "iya", "iyah", "oh", "ooo", "owh", "nah", "loh",
    "lho", "wkwk", "wkwkwk", "haha", "hahaha", "hehe", "hehehe", "hihi", "huh", "hmm",
    "hmmm", "eh", "ah", "aduh", "waduh", "duh", "wah", "wow", "cie", "wew",
    "aku", "saya", "kami", "kita", "kamu", "anda", "dia", "mereka", "beliau", "kalian",
    "gue", "gua", "gw", "lu", "loe", "elo", "ane", "ente", "diriku", "dirinya",
    "nya", "ku", "mu", "kau", "ia", "si", "sang", "para", "seseorang", "sesuatu",
    "adalah", "ialah", "merupakan", "yaitu", "yakni", "tersebut", "berikut", "demikian", "ada", "buat",
    "bikin", "membuat", "melakukan", "dilakukan", "terjadi", "terasa", "terlihat", "diberi", "memberi", "dikasih",
    "kasih", "ambil", "mengambil", "pakai", "memakai", "gunakan", "menggunakan", "punya", "mempunyai", "miliki",
    "memiliki", "dapatkan", "mendapat", "mendapatkan", "terima", "menerima", "di", "ke", "dari", "pada",
    "kepada", "oleh", "dalam", "luar", "antara", "atas", "bawah", "depan", "belakang", "samping",
    "dekat", "sekitar", "sejak", "hingga", "sampai", "selama", "sebelum", "sesudah", "setelah", "ketika",
    "waktu", "saat", "sewaktu", "karena", "sebab", "agar", "supaya", "jika", "kalau", "bila",
    "apabila", "meski", "meskipun", "walau", "walaupun", "sedangkan", "sementara", "tetapi", "tapi", "namun",
    "melainkan", "dan", "atau", "serta", "maupun", "bahkan", "hanya", "cuma", "doang", "kecuali",
    "tanpa", "beserta", "bersama", "semua", "seluruh", "setiap", "tiap", "masing", "masing-masing", "beberapa",
    "banyak", "sedikit", "sebagian", "sejumlah", "seluruhnya", "semuanya", "kebanyakan", "mayoritas", "minoritas", "banyaknya",
    "jumlah", "total", "cukup", "lumayan", "agak", "rada", "terlalu", "paling", "bener", "benar",
    "betul", "memang", "emang", "kayaknya", "sepertinya", "rasanya", "sekarang", "skrg", "tadi", "kemarin",
    "besok", "lusa", "nanti", "dulu", "dahulu", "awal", "akhir", "akhirnya", "awalnya", "kemudian",
    "lalu", "setelahnya", "sebelumnya", "barusan", "baru", "sebentar", "sering", "jarang", "kadang",
    "kadang-kadang", "biasanya", "umumnya", "langsung", "segera", "produk", "barang", "item", "pesanan", "order",
    "transaksi", "review", "ulasan", "rating", "bintang", "seller", "penjual", "toko", "marketplace", "aplikasi",
    "aplikasinya", "online", "offline", "checkout", "check", "admin", "customer", "pelanggan", "pembeli", "buyer",
    "reseller", "dropship", "market", "shop", "store", "shopee", "tokopedia", "lazada", "tiktok", "official",
    "officialnya", "link", "voucher", "promo", "diskon", "paket", "paketnya", "packing", "packaging", "kemasan",
    "bungkus", "kardus", "dus", "plastik", "bubble", "bubblewrap", "lakban", "resi", "nomor", "no",
    "cod", "kurir", "ekspedisi", "ongkir", "pengiriman", "pengantaran", "antar", "diantar", "dikirim", "kirim",
    "mengirim", "sampenya", "datang", "kedatangan", "the", "of", "to", "a", "an", "is",
    "it", "with", "for", "on", "in", "my", "very", "and", "or", "but",
    "this", "that", "these", "those", "was", "were", "are", "am", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "not", "yes", "you",
    "your", "we", "our", "they", "their", "he", "she", "them", "his", "her",
    "from", "by", "as", "at", "if", "so", "too", "can", "could", "will",
    "would", "should", "just", "about", "also", "really", "much", "more", "most", "some",
    "any", "all", "org", "orang", "orng", "hrg", "harga", "brg", "bgtu", "gtu",
    "gni", "krna", "trus", "terus", "trs", "trima", "terimakasih", "makasih", "mksh", "thanks",
    "thank", "thx", "tq", "min", "kak",
    "gan", "sis", "bro", "pak", "bu", "mbak", "mas", "bang",
}


# ============================================================
# Word Cloud Text Cleaning
# ============================================================

WORDCLOUD_TEXT_PATTERN = re.compile(r"[^a-zA-ZÀ-ÿ\s]")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


# ============================================================
# Word Cloud Display Settings
# ============================================================

WORDCLOUD_WIDTH = 1000
WORDCLOUD_HEIGHT = 500
WORDCLOUD_BACKGROUND = "white"
WORDCLOUD_MIN_FONT_SIZE = 10
WORDCLOUD_MAX_WORDS = 100
WORDCLOUD_RANDOM_STATE = 42

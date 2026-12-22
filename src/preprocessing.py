"""
Aturan preprocessing yang DIPAKAI BERSAMA oleh tahap offline dan online.

Aturan disimpan sebagai dict (lihat DEFAULT_RULES_V1 / V2) dan ikut disimpan ke
models/<versi>/preprocessing_rules.json, sehingga aplikasi online memakai aturan
yang persis sama dengan saat model dilatih (tidak ada fit ulang pada input user).

v1 = aturan UTS tanpa perubahan (case folding, cleaning, stopword dasar + Sastrawi,
     filter token <= 2 huruf, stemming Sastrawi).
v2 = v1 + normalisasi slang/singkatan (hasil tindak lanjut umpan balik online).
"""
from __future__ import annotations

import re
from functools import lru_cache

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    SASTRAWI_AVAILABLE = True
except ImportError:  # pragma: no cover
    SASTRAWI_AVAILABLE = False

# Stopword dasar persis seperti di UTS (notebooks/uts_nlp_pipeline.py)
BASIC_STOPWORDS_UTS = [
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada",
    "adalah", "oleh", "atau", "juga", "akan", "sudah", "bisa", "ada", "tidak",
    "ya", "dong", "nih", "banget", "bgt", "sih", "kok", "lah", "pun", "kan",
    "saya", "aku", "kamu", "dia", "mereka", "kami", "kita", "anda",
    "tolong", "mohon", "hai", "pls", "tlg", "frustasi", "kecewa",
]

# Kamus slang/singkatan -> bentuk baku (ditambahkan di v2 dari analisis log & umpan balik)
SLANG_MAP_V2 = {
    # singkatan/slang yang muncul di log demo v1 (logs/log_demo.csv) dan gagal dikenali
    "gk": "gak", "ga": "gak", "bs": "bisa", "udh": "udah", "blm": "belum", "dr": "dari",
    "kmrn": "kemarin", "mnt": "menit", "dpt": "dapat", "tp": "tapi", "trs": "terus",
    "mulu": "terus", "byr": "bayar", "pake": "pakai", "pesen": "pesan", "dateng": "datang",
    "bales": "balas", "lemot": "lambat", "ny": "", "nya": "",
    # variasi penyebutan entitas domain (log demo + typo pada data UTS)
    "apk": "aplikasi", "app": "aplikasi", "aplikasinya": "aplikasi", "apliksi": "aplikasi",
    "drvr": "driver", "drivernya": "driver", "pengemudi": "driver", "sopir": "driver",
    "ojol": "driver", "orderan": "order", "promonya": "promo",
}

DEFAULT_RULES_V1 = {
    "version": "v1",
    "lowercase": True,
    "remove_url_mention_hashtag": True,
    "keep_only_letters": True,
    "min_token_len": 3,
    "extra_stopwords": BASIC_STOPWORDS_UTS,
    "use_sastrawi_stopwords": True,
    "use_stemming": True,
    "slang_map": {},
    "description": "Aturan UTS tanpa perubahan",
}

DEFAULT_RULES_V2 = dict(DEFAULT_RULES_V1)
DEFAULT_RULES_V2.update({
    "version": "v2",
    "slang_map": SLANG_MAP_V2,
    "description": "Aturan UTS + normalisasi slang/singkatan (tindak lanjut umpan balik)",
})


class Preprocessor:
    """Preprocessor deterministik yang dibangun dari dict aturan (tidak belajar dari data)."""

    def __init__(self, rules: dict):
        self.rules = rules
        stop = set(rules.get("extra_stopwords", []))
        self._stemmer = None
        if SASTRAWI_AVAILABLE:
            if rules.get("use_sastrawi_stopwords", True):
                stop |= set(StopWordRemoverFactory().get_stop_words())
            if rules.get("use_stemming", True):
                self._stemmer = StemmerFactory().create_stemmer()
        self.stopwords = stop
        self.slang = rules.get("slang_map", {}) or {}
        self.min_len = int(rules.get("min_token_len", 3))
        self._stem_cached = lru_cache(maxsize=20000)(self._stem_word)

    def _stem_word(self, w: str) -> str:
        return self._stemmer.stem(w) if self._stemmer else w

    def clean(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        if self.rules.get("lowercase", True):
            text = text.lower()
        if self.rules.get("remove_url_mention_hashtag", True):
            text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
            text = re.sub(r"@\w+|#\w+", " ", text)
        if self.rules.get("keep_only_letters", True):
            text = re.sub(r"[^a-z\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def normalize(self, tokens: list[str]) -> list[str]:
        if not self.slang:
            return tokens
        out = []
        for t in tokens:
            rep = self.slang.get(t, t)
            out.extend(rep.split())
        return out

    def __call__(self, text: str) -> str:
        tokens = self.clean(text).split()
        tokens = self.normalize(tokens)
        tokens = [t for t in tokens if t not in self.stopwords and len(t) >= self.min_len]
        tokens = [self._stem_cached(t) for t in tokens]
        return " ".join(tokens)

    def transform(self, texts):
        return [self(t) for t in texts]


# ---------------------------------------------------------------------------
# Kunci near-duplicate untuk mencegah teks serupa melintasi split
# ---------------------------------------------------------------------------
# Dataset UTS dibangkitkan dari 120 kalimat dasar (template) + prefix/suffix/typo.
# Kunci ini membuang prefix/suffix dan menyamakan variasi typo sehingga teks yang
# berasal dari kalimat dasar yang sama mendapat kunci (grup) yang sama.
_PREFIX = ["baru aja", "hari ini", "hai", "tolong", "mohon", "kenapa", "lagi", "udah", "barusan"]
_SUFFIX = ["tolong dibantu", "tlg dibantu", "kapan dibenerin", "frustasi banget", "frustasi bgt",
           "dong", "ya", "banget", "bgt", "nih", "pls", "kecewa"]


def near_duplicate_key(text: str) -> str:
    t = text.lower().strip()
    t = t.replace("apliksi", "aplikasi").replace("drivernya", "driver")
    t = re.sub(r"\bga\b", "gak", t).replace("bgt", "banget").replace("tlg", "tolong")
    changed = True
    while changed:
        changed = False
        for p in sorted(_PREFIX, key=len, reverse=True):
            if t.startswith(p + " "):
                t = t[len(p) + 1:]
                changed = True
        for s in sorted(_SUFFIX, key=len, reverse=True):
            s2 = s.replace("bgt", "banget").replace("tlg", "tolong")
            if t.endswith(" " + s2):
                t = t[: -(len(s2) + 1)]
                changed = True
                break
    return re.sub(r"\s+", " ", t).strip()

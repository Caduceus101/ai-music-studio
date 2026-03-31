from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Iterable, Optional
import difflib, re, unicodedata
from functools import lru_cache

# ---------------------------
# KANONİK ETİKETLER VE EŞ ANLAMLILAR
# ---------------------------

_CANON: Dict[str, List[str]] = {
    # --- GENRES (TÜRLER) - Mix Master ile Uyumlu ---
    # Rock Motoru için:
    "rock": ["rock", "hard rock", "metal", "heavy metal", "distortion", "punk", "grunge", "aggressive"],

    # Electronic Motoru için (Synthwave buraya dahil):
    "electronic": ["electronic", "techno", "house", "edm", "trance", "dance", "synthwave", "cyberpunk", "retrowave",
                   "synth"],

    # Jazz Motoru için:
    "jazz": ["jazz", "blues", "swing", "bebop", "smooth jazz", "lounge", "cafe"],

    # Lofi Motoru için:
    "lofi": ["lofi", "lo-fi", "chillhop", "hiphop", "study beat", "relaxing beat"],

    # Cinematic (Pad ağırlıklı) için:
    "cinematic": ["cinematic", "epic", "orchestral", "film score", "soundtrack", "movie", "trailer"],

    # Varsayılan Pop:
    "pop": ["pop", "radio", "happy", "commercial", "k-pop"],

    # --- MOOD (DUYGU DURUMU) ---
    "energetic": ["energetic", "energy", "fast", "hizli", "upbeat", "powerful", "intense"],
    "dark": ["dark", "karanlik", "creepy", "ominous", "mystery"],
    "happy": ["happy", "cheerful", "joy", "positive", "bright"],
    "sad": ["sad", "huzunlu", "emotional", "melancholic", "drama"],
    "relaxed": ["relaxed", "chill", "calm", "soft", "ambient"],

    # --- ARPEJ KOMUTLARI ---
    "arp_up": ["arp_up", "arpeggio", "arpej", "ascending"],

    # --- ENSTRÜMANLAR (Negatif Prompt için Kritik) ---
    "piano": ["piano", "keys", "grand piano"],
    "guitar": ["guitar", "electric guitar", "acoustic guitar", "distortion"],
    "drums": ["drums", "percussion", "beat", "kick", "snare"],
    "bass": ["bass", "808", "bassline"],
    "strings": ["strings", "violin", "cello", "orchestra", "pad"],
}

# Kategori Haritası (Hangi kelime ne işe yarar?)
_CATEGORY: Dict[str, str] = {
    "rock": "genre", "electronic": "genre", "jazz": "genre",
    "lofi": "genre", "cinematic": "genre", "pop": "genre",

    "energetic": "mood", "dark": "mood", "happy": "mood", "sad": "mood", "relaxed": "mood",

    "arp_up": "arpeggio",

    "piano": "instrument", "guitar": "instrument", "drums": "instrument",
    "bass": "instrument", "strings": "instrument"
}

# Tempo Bias (Türe göre BPM'i otomatik kaydırır)
# Örn: Rock seçilirse BPM otomatik +15 artar.
_MOOD_TEMPO_BIAS = {
    "energetic": +15,
    "rock": +15,
    "electronic": +20,  # Techno hızlıdır
    "happy": +5,
    "pop": +5,

    "jazz": 0,  # Nötr

    "sad": -10,
    "cinematic": -10,
    "relaxed": -15,
    "lofi": -20  # Lofi yavaştır
}


# ---------------------------
# NORMALİZASYON YARDIMCILARI
# ---------------------------

def _strip_diacritics(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


def _norm_text(s: str) -> str:
    s = _strip_diacritics(s.casefold())
    s = re.sub(r"[^a-z0-9\- ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _stepwise_prefix_similarity(a: str, b: str) -> float:
    a, b = _norm_text(a), _norm_text(b)
    pref = 0
    for i in range(min(len(a), len(b))):
        if a[i] == b[i]:
            pref += 1
        else:
            break
    ratio = difflib.SequenceMatcher(a=a, b=b).ratio()
    subseq = 0
    j = 0
    for ch in a:
        pos = b.find(ch, j)
        if pos >= 0:
            subseq += 1
            j = pos + 1
    return 0.5 * ratio + 0.35 * (pref / max(1, len(b))) + 0.15 * (subseq / max(1, len(b)))


@lru_cache(maxsize=1024)
def _best_match(span: str, vocab: Iterable[str]) -> Tuple[str, float]:
    best, sc = "", 0.0
    for v in vocab:
        cur = _stepwise_prefix_similarity(span, v)
        if cur > sc:
            best, sc = v, cur
    return best, sc


def _ngrams(tokens: List[str], n: int) -> List[str]:
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def _extract_tags(text: str) -> List[Tuple[str, str, float]]:
    text_n = _norm_text(text)
    toks = text_n.split()
    grams = toks + _ngrams(toks, 2) + _ngrams(toks, 3)  # 3 kelimeye kadar tarama (örn: "heavy metal")

    results: List[Tuple[str, str, float]] = []
    for span in grams:
        for tag, variants in _CANON.items():
            best_variant, sc = _best_match(span, tuple(variants))
            if sc >= 0.60:  # Eşik değeri (Benzerlik %60+)
                results.append((tag, _CATEGORY.get(tag, "misc"), sc))
    return results


# ---------------------------
# VERİ YAPISI
# ---------------------------

@dataclass
class PromptTags:
    mood: str = ""
    genre: str = "pop"
    arpeggio: str = "none"
    tempo_bias: int = 0
    inst_hints: Optional[List[str]] = None
    banned_insts: Optional[List[str]] = None

    def dict(self) -> Dict:
        d = asdict(self)
        d["inst_hints"] = self.inst_hints or []
        d["banned_insts"] = self.banned_insts or []
        return d


# ---------------------------
# ANA FONKSİYON
# ---------------------------

def normalize_prompt(pos: str, neg: str = "") -> PromptTags:
    tags = PromptTags(inst_hints=[], banned_insts=[])

    pos_hits = _extract_tags(pos or "")
    neg_hits = _extract_tags(neg or "")

    # Negatifte geçenleri bul (Ban Listesi)
    banned = []
    for tag, cat, _ in neg_hits:
        if cat == "instrument" or tag in ["piano", "guitar", "drums", "bass", "strings"]:
            banned.append(tag)
    tags.banned_insts = banned

    # Negatifte geçen kelimeleri pozitiften ele
    neg_block_keys = {t for (t, _, _) in neg_hits}

    # 1. Genre (Tür) - En yüksek skorlu olanı seç
    genre_best = ("pop", 0.0)
    for tag, cat, sc in pos_hits:
        if cat == "genre" and tag not in neg_block_keys:
            if sc > genre_best[1]:
                genre_best = (tag, sc)
    tags.genre = genre_best[0]

    # 2. Mood
    mood_best = ("", 0.0)
    for tag, cat, sc in pos_hits:
        if cat == "mood" and tag not in neg_block_keys:
            if sc > mood_best[1]:
                mood_best = (tag, sc)
    tags.mood = mood_best[0]

    # 3. Arpeggio
    arp_best = ("", 0.0)
    for tag, cat, sc in pos_hits:
        if cat == "arpeggio" and tag not in neg_block_keys:
            if sc > arp_best[1]:
                arp_best = (tag, sc)
    tags.arpeggio = arp_best[0] if arp_best[0] else "none"

    # 4. Enstrüman İpuçları
    inst_seen = set()
    for tag, cat, sc in sorted(pos_hits, key=lambda x: x[2], reverse=True):
        if cat == "instrument" and tag not in neg_block_keys and tag not in inst_seen:
            inst_seen.add(tag)
    tags.inst_hints = list(inst_seen)

    # 5. Tempo Bias Hesaplama (Genre öncelikli)
    # Eğer Genre varsa onun hızını al, yoksa Mood'un hızını al.
    genre_bias = _MOOD_TEMPO_BIAS.get(tags.genre, 0)
    mood_bias = _MOOD_TEMPO_BIAS.get(tags.mood, 0)

    # Hangisi daha baskınsa (mutlak değerce büyükse) onu kullan
    if abs(genre_bias) >= abs(mood_bias):
        tags.tempo_bias = genre_bias
    else:
        tags.tempo_bias = mood_bias

    # Varsayılan Enstrümanlar
    if not tags.inst_hints:
        tags.inst_hints = ["piano", "bass", "drums"]

    return tags
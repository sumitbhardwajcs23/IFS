"""Phase 3: Phonetic and dialect-aware Hinglish query normalization and bilingual expansion."""

from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

# Hinglish + English stopwords (kept out of BM25 keyword queries, retained in semantic text)
HINGLISH_STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "will",
    "with", "what", "how", "when", "where", "which", "who", "whom",
    # Hindi/Hinglish postpositions, auxiliaries & question words
    "ka", "ki", "ke", "ko", "se", "me", "mein", "par", "pe", "per", "tak",
    "hai", "hain", "tha", "the", "thi", "ho", "hota", "hoti", "hote", "hoga", "hogi",
    "kya", "kaise", "kaisa", "kaisi", "kitna", "kitni", "kitne", "kab", "kahan", "kaun",
    "aur", "ya", "evam", "tatha", "bhi", "hi", "to", "toh", "agar", "yadi",
    "ye", "yeh", "wo", "woh", "is", "us", "in", "un", "ek", "koi", "kuch",
    "milti", "milta", "milte", "milegi", "milega", "diya", "di", "kar", "karna",
    "karke", "liye", "liya", "wala", "wali", "wale", "baare", "bare", "sab",
}

# Bilingual & dialect lexicon mapping Hinglish / regional / informal terms
# to canonical English + Devanagari Hindi legal/gazette concepts.
HINGLISH_GAZETTE_LEXICON: dict[str, list[str]] = {
    # Employment, Service, Leave, Promotion, Transfer
    "mahila": ["women", "female", "woman", "महिला", "स्त्री"],
    "aurat": ["women", "female", "महिला"],
    "stri": ["women", "female", "महिला"],
    "nari": ["women", "female", "महिला"],
    "karmchari": ["employee", "staff", "officer", "कर्मचारी", "कार्मिक"],
    "karmachari": ["employee", "staff", "कर्मचारी"],
    "mulazim": ["employee", "servant", "कर्मचारी"],
    "naukar": ["employee", "servant", "कर्मचारी"],
    "adhikari": ["officer", "authority", "अधिकारी"],
    "afsar": ["officer", "अधिकारी"],
    "sarkari": ["government", "state", "public", "सरकारी", "राजकीय", "शासकीय"],
    "shaskiya": ["government", "official", "शासकीय", "सरकारी"],
    "rajkiya": ["government", "state", "राजकीय"],
    "naukri": ["recruitment", "appointment", "service", "employment", "नियुक्ति", "भर्ती", "सेवा"],
    "nokri": ["recruitment", "appointment", "service", "नियुक्ति", "भर्ती"],
    "rojgar": ["employment", "service", "रोजगार", "सेवा"],
    "bharti": ["recruitment", "selection", "appointment", "भर्ती", "चयन", "नियुक्ति"],
    "chayan": ["selection", "recruitment", "चयन"],
    "niyukti": ["appointment", "posting", "नियुक्ति", "तैनाती"],
    "tainati": ["posting", "deployment", "तैनाती"],
    "padonnati": ["promotion", "पदोन्नति"],
    "taraqqi": ["promotion", "पदोन्नति"],
    "tarakki": ["promotion", "पदोन्नति"],
    "tabadla": ["transfer", "posting", "स्थानान्तरण", "तैनाती"],
    "badli": ["transfer", "स्थानान्तरण"],
    "sthanantaran": ["transfer", "स्थानान्तरण"],
    "chhutti": ["leave", "holiday", "अवकाश", "छुट्टी"],
    "chutti": ["leave", "holiday", "अवकाश"],
    "avkash": ["leave", "अवकाश"],
    "rukhsat": ["leave", "अवकाश"],
    "vetan": ["salary", "pay", "pay-matrix", "scale", "वेतन", "पे-मैट्रिक्स"],
    "tankhwa": ["salary", "pay", "वेतन"],
    "tankhwah": ["salary", "pay", "वेतन"],
    "pagar": ["salary", "pay", "वेतन"],
    "bhatta": ["allowance", "भत्ता"],
    "pension": ["pension", "retirement", "पेंशन", "सेवानिवृत्ति"],
    "sevanivritti": ["retirement", "retired", "सेवानिवृत्ति"],
    "retire": ["retirement", "retired", "सेवानिवृत्ति"],

    # Maternity, Family, Health, Welfare
    "prasuti": ["maternity", "childbirth", "प्रसूति", "मातृत्व"],
    "matritva": ["maternity", "मातृत्व", "प्रसूति"],
    "baccha": ["child", "infant", "बच्चा", "शिशु"],
    "bachcha": ["child", "infant", "बच्चा"],
    "janm": ["birth", "जन्म"],
    "garbhavati": ["pregnant", "maternity", "गर्भवती", "प्रसूति"],
    "kalyan": ["welfare", "कल्याण"],
    "swasthya": ["health", "medical", "स्वास्थ्य", "चिकित्सा"],
    "chikitsa": ["medical", "hospital", "चिकित्सा", "चिकित्सालय"],
    "aspatal": ["hospital", "चिकित्सालय", "अस्पताल"],
    "ayurved": ["ayurvedic", "ayurveda", "आयुर्वेद", "आयुर्वेदिक"],

    # Land, Revenue, Acquisition, Agriculture (major UP Gazette topics)
    "jameen": ["land", "area", "hectare", "भूमि", "जमीन", "क्षेत्रफल"],
    "zameen": ["land", "area", "hectare", "भूमि", "क्षेत्रफल"],
    "bhumi": ["land", "revenue", "भूमि", "राजस्व"],
    "bhoomi": ["land", "भूमि"],
    "khet": ["land", "agricultural", "कृषि", "खेत"],
    "adhigrahan": ["acquisition", "acquired", "अधिग्रहण", "अर्जन"],
    "arjan": ["acquisition", "अर्जन", "अधिग्रहण"],
    "kabza": ["possession", "occupation", "कब्जा"],
    "muavja": ["compensation", "मुआवजा", "प्रतिकर"],
    "muawaza": ["compensation", "मुआवजा", "प्रतिकर"],
    "pratikar": ["compensation", "प्रतिकर"],
    "rajaswa": ["revenue", "rajaswa", "राजस्व"],
    "malguzari": ["revenue", "land revenue", "राजस्व"],
    "chakbandi": ["consolidation", "chakbandi", "चकबन्दी"],
    "kisan": ["farmer", "cultivator", "कृषक", "किसान"],
    "krishi": ["agriculture", "agricultural", "कृषि"],
    "gram": ["village", "gram", "ग्राम", "गांव"],
    "gaon": ["village", "gram", "ग्राम", "गाँव"],
    "panchayat": ["panchayat", "gram panchayat", "पंचायत"],
    "tehsil": ["tehsil", "subdivision", "तहसील"],
    "janpad": ["district", "janpad", "जनपद", "जिला"],
    "jila": ["district", "जनपद", "जिला"],
    "zilla": ["district", "जनपद", "जिला"],
    "sinchai": ["irrigation", "water", "सिंचाई"],
    "pani": ["water", "जल", "सिंचाई"],
    "nagar": ["municipal", "municipality", "corporation", "नगर", "निगम", "निकाय"],
    "shehar": ["urban", "municipal", "नगर"],
    "nikay": ["ulb", "municipality", "body", "निकाय"],

    # Legal, Judicial, Rules, Orders, Notifications
    "niyam": ["rule", "rules", "regulation", "नियम", "नियमावली"],
    "niyamavali": ["rules", "regulations", "नियमावली"],
    "kanun": ["act", "law", "statute", "अधिनियम", "विधि", "कानून"],
    "kanoon": ["act", "law", "statute", "अधिनियम", "विधि"],
    "vidhi": ["law", "act", "procedure", "विधि"],
    "adhiniyam": ["act", "statute", "अधिनियम"],
    "dhara": ["section", "clause", "धारा"],
    "aadesh": ["order", "direction", "आदेश", "शासनादेश"],
    "adesh": ["order", "आदेश"],
    "shasanadesh": ["government order", "order", "शासनादेश"],
    "hukm": ["order", "आदेश"],
    "adhisochna": ["notification", "अधिसूचना"],
    "adhisuchna": ["notification", "अधिसूचना"],
    "vigyapti": ["notification", "notice", "विज्ञप्ति"],
    "paripatra": ["circular", "परिपत्र"],
    "sanshodhan": ["amendment", "संशोधन"],
    "badlav": ["amendment", "change", "संशोधन"],
    "nyayalaya": ["court", "judicial", "न्यायालय"],
    "adalat": ["court", "judge", "न्यायालय", "न्यायाधीश"],
    "kachahari": ["court", "न्यायालय"],
    "judge": ["judge", "magistrate", "judicial", "न्यायाधीश"],
    "nyayadhish": ["judge", "magistrate", "न्यायाधीश"],
    "vibhag": ["department", "ministry", "विभाग"],
    "mantralaya": ["ministry", "department", "मंत्रालय", "विभाग"],
    "mahakma": ["department", "विभाग"],
    "shulk": ["fee", "duty", "charge", "शुल्क"],
    "kar": ["tax", "duty", "कर"],
    "vitta": ["finance", "वित्त"],
    "paisa": ["finance", "amount", "rupees", "वित्त", "रु०"],
    "naam": ["name", "नाम"],
    "name": ["name", "नाम"],
    "shart": ["condition", "conditions", "eligibility", "शर्त", "शर्तें"],
    "yogyata": ["eligibility", "qualification", "योग्यता", "अर्हता"],
    "umr": ["age", "आयु"],
    "aayu": ["age", "आयु"],

    # Phase 9D expanded Gazette & regional dialect vocabulary
    "halafnama": ["affidavit", "oath", "शपथ-पत्र", "शपथ"],
    "kagaz": ["document", "certificate", "record", "अभिलेख", "प्रमाण-पत्र"],
    "kagazat": ["documents", "certificates", "records", "अभिलेख", "प्रमाण-पत्र"],
    "janch": ["verification", "inspection", "निरीक्षण", "जांच"],
    "jurm": ["crime", "offence", "अपराध"],
    "apradh": ["crime", "offence", "अपराध"],
    "mukadma": ["prosecution", "case", "अभियोजन"],
    "abhiyojan": ["prosecution", "अभियोजन"],
    "jurmana": ["fine", "penalty", "अर्थदण्ड"],
    "arthdand": ["fine", "penalty", "अर्थदण्ड"],
    "naksha": ["map", "plan", "मानचित्र"],
    "manchitra": ["map", "plan", "मानचित्र"],
    "makan": ["building", "house", "भवन", "मकान"],
    "bhavan": ["building", "भवन"],
    "ghar": ["house", "residential", "भवन", "आवासीय"],
    "theka": ["contract", "ठेका"],
    "thekedar": ["contractor", "ठेकेदार"],
    "jamanat": ["security", "deposit", "जमानत"],
    "radd": ["cancelled", "cancellation", "निरस्त"],
    "nirast": ["cancelled", "निरस्त"],
    "safai": ["sanitation", "cleaning", "स्वच्छता", "सफाई"],
    "swachhata": ["sanitation", "स्वच्छता"],
    "kachra": ["waste", "sludge", "septage", "फीकल स्लज"],
    "samjhauta": ["agreement", "mou", "एमओयू", "समझौता"],
    "varishtha": ["seniority", "ज्येष्ठता"],
    "jyeshthata": ["seniority", "ज्येष्ठता"],
    "rakba": ["area", "hectare", "क्षेत्रफल", "हेक्टेयर"],
    "kshetrafal": ["area", "hectare", "क्षेत्रफल"],
    "visthapit": ["displaced", "rehabilitation", "विस्थापित", "पुनर्वासन"],
    "samvidhan": ["constitution", "संविधान"],
    "anuchhed": ["article", "clause", "अनुच्छेद"],
    "anuvad": ["translation", "अनुवाद"],
    "akhbar": ["newspaper", "समाचार-पत्र"],
    "samachar": ["newspaper", "समाचार-पत्र"],
    "dukan": ["shop", "trade", "license", "लाइसेन्स"],
    "vyapar": ["trade", "business", "license", "लाइसेन्स"],
    "jaanwar": ["cattle", "animal", "पशु"],
    "pashu": ["cattle", "animal", "पशु"],
    "qasba": ["town", "nagar panchayat", "नगर पंचायत"],
    "hakim": ["medical", "ayurvedic", "आयुर्वेद", "चिकित्सा"],
    "katoti": ["deduction", "percent", "प्रतिशत"],
    "sudhar": ["correction", "amendment", "संशोधन", "सही"],
    "rajpatra": ["gazette", "राजपत्र", "गजट"],
    "sajhedari": ["partnership", "साझेदारी"],
    "chanda": ["subscription", "चन्दा"],
    "keemat": ["price", "rate", "मूल्य"],
    "pariviksha": ["probation", "परिवीक्षा"],
    "upvidhi": ["bylaws", "bylaw", "उपविधि"],
    "laisens": ["license", "लाइसेन्स"],
    "namantaran": ["mutation", "transfer", "नामान्तरण"],
    "sampatti": ["property", "सम्पत्ति"],
    "hastantaran": ["transfer", "हस्तान्तरण"],

    # Phase 10C symmetric English-to-Devanagari & medical/statutory terms
    "ayurvedic": ["ayurved", "ayurveda", "आयुर्वेद", "आयुर्वेदिक", "आयुर्वेद चिकित्साधिकारी"],
    "ayurvedik": ["ayurvedic", "ayurveda", "आयुर्वेद", "आयुर्वेदिक"],
    "doctor": ["medical officer", "chikitsak", "चिकित्सक", "चिकित्साधिकारी"],
    "medical": ["chikitsa", "swasthya", "चिकित्सा", "चिकित्सालय"],
    "officer": ["adhikari", "अधिकारी", "चिकित्साधिकारी"],
    "probation": ["pariviksha", "परिवीक्षा", "परिवीक्षा अवधि"],
    "provisional": ["aupabandhik", "औपबन्धिक", "अस्थायी"],
    "certificate": ["praman patra", "प्रमाण-पत्र", "प्रमाण", "अभिलेख"],
    "praman": ["certificate", "प्रमाण", "प्रमाण-पत्र"],
    "patra": ["certificate", "letter", "पत्र", "प्रमाण-पत्र"],
    "asatya": ["false", "wrong", "असत्य", "त्रुटिपूर्ण"],
    "galat": ["false", "wrong", "असत्य", "गलत"],
    "appointment": ["niyukti", "नियुक्ति", "चयन"],
    "promotion": ["padonnati", "पदोन्नति"],
    "transfer": ["sthanantaran", "posting", "स्थानान्तरण", "तैनाती"],
    "rules": ["niyam", "niyamavali", "नियम", "नियमावली"],
    "rule": ["niyam", "नियम", "नियमावली"],
    "salary": ["vetan", "pay-matrix", "वेतन", "वेतनमान"],
    "court": ["nyayalaya", "न्यायालय", "उच्च न्यायालय"],
    "land": ["bhumi", "jameen", "भूमि", "क्षेत्रफल"],
    "acquisition": ["adhigrahan", "arjan", "अधिग्रहण", "अर्जन"],
    "rehabilitation": ["punarvasan", "पुनर्वासन", "पुनर्व्यवस्थापन"],
    "compensation": ["muavja", "pratikar", "मुआवजा", "प्रतिकर"],
    "municipal": ["nagar", "nikay", "नगर", "निगम", "नगर पंचायत"],
    "election": ["nirvachan", "chunav", "निर्वाचन", "चुनाव"],
    "chunav": ["election", "निर्वाचन"],
    "tax": ["kar", "shulk", "कर", "शुल्क"],
    "notice": ["suchna", "vigyapti", "सूचना", "विज्ञप्ति", "अधिसूचना"],

    # Common English spelling variations found in Hinglish typing
    "benifit": ["benefit", "benefits"],
    "benifits": ["benefits", "benefit"],
    "materniti": ["maternity"],
    "matrnity": ["maternity"],
    "notificaton": ["notification"],
    "notifikeshan": ["notification"],
    "recrutment": ["recruitment"],
    "rekruitment": ["recruitment"],
    "goverment": ["government"],
    "govrnment": ["government"],
    "employe": ["employee", "employees"],
    "employes": ["employees"],
    "salery": ["salary"],
    "penshan": ["pension"],
    "kompensation": ["compensation"],
    "akuisition": ["acquisition"],
}

_TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[a-zA-Z0-9]+(?:[\-/\.][a-zA-Z0-9]+)*")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def hinglish_phonetic_key(token: str) -> str:
    """Compute a phonetic signature aligned across Romanized Hindi, English variants, and Devanagari."""
    word = re.sub(r"[^a-z0-9]", "", token.lower())
    if not word or word.isdigit():
        return word

    # Preserve Hindi 'ch'/'chh' before applying English soft/hard 'c' rules
    word = word.replace("chh", "\uE010").replace("ch", "\uE010")
    word = re.sub(r"c(?=[eiy])", "s", word).replace("c", "k")
    word = word.replace("\uE010", "c")

    replacements = [
        ("sh", "s"),
        ("bh", "b"),
        ("ph", "f"),
        ("kh", "k"),
        ("gh", "g"),
        ("jh", "j"),
        ("th", "t"),
        ("dh", "d"),
        ("ksh", "ks"),
        ("x", "ks"),
        ("gya", "gy"),
        ("jya", "gy"),
        ("ee", "i"),
        ("ii", "i"),
        ("oo", "u"),
        ("uu", "u"),
        ("aa", "a"),
        ("ai", "e"),
        ("au", "o"),
        ("aw", "o"),
        ("w", "v"),
        ("z", "j"),
        ("q", "k"),
    ]
    for src, dst in replacements:
        word = word.replace(src, dst)

    word = re.sub(r"(.)\1+", r"\1", word)

    if len(word) > 2:
        head, tail = word[0], re.sub(r"[aeiou]", "", word[1:])
        skeleton = re.sub(r"(.)\1+", r"\1", head + tail)
    else:
        skeleton = word

    return skeleton or word


_DEV_VOWELS: dict[str, str] = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ऋ": "r", "ए": "e", "ऐ": "e", "ओ": "o", "औ": "o", "ऑ": "o",
}

_DEV_CONSONANTS: dict[str, str] = {
    "क": "k", "क़": "k", "ख": "k", "ख़": "k", "ग": "g", "ग़": "g", "घ": "g", "ङ": "n",
    "च": "c", "छ": "c", "ज": "j", "ज़": "j", "झ": "j", "ञ": "n",
    "ट": "t", "ठ": "t", "ड": "d", "ड़": "r", "ढ": "d", "ढ़": "r", "ण": "n",
    "त": "t", "थ": "t", "द": "d", "ध": "d", "न": "n",
    "प": "p", "फ": "f", "फ़": "f", "ब": "b", "भ": "b", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "s", "ष": "s", "स": "s", "ह": "h",
    "ं": "n", "ँ": "n", "ः": "",
}


def devanagari_to_phonetic_key(word: str) -> str:
    """Map a Unicode Devanagari token to the same phonetic skeleton as `hinglish_phonetic_key`."""
    if not word:
        return ""
    w = (
        word.replace("क्ष", "ks")
        .replace("त्र", "tr")
        .replace("ज्ञ", "gy")
        .replace("श्र", "sr")
        .replace("क्\u094dष", "ks")
        .replace("ज्\u094dञ", "gy")
        .replace("त्\u094dर", "tr")
        .replace("श्\u094dर", "sr")
    )
    out: list[str] = []
    for idx, ch in enumerate(w):
        if idx == 0 and ch in _DEV_VOWELS:
            out.append(_DEV_VOWELS[ch])
        elif ch in _DEV_CONSONANTS:
            out.append(_DEV_CONSONANTS[ch])
        elif "a" <= ch <= "z":
            out.append(ch)
    res = "".join(out)
    return re.sub(r"(.)\1+", r"\1", res)


def build_devanagari_phonetic_vocab(
    texts: list[str],
    min_key_len: int = 3,
    top_n_per_key: int = 2,
) -> dict[str, list[str]]:
    """Index Devanagari corpus vocabulary by phonetic skeleton (ordered by corpus frequency)."""
    freq: Counter[str] = Counter()
    for text in texts:
        for tok in _TOKEN_RE.findall(text or ""):
            if _DEVANAGARI_RE.search(tok) and len(tok) >= 3:
                freq[tok] += 1

    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for dev_word, count in freq.items():
        if count < 2:
            continue
        pk = devanagari_to_phonetic_key(dev_word)
        if len(pk) >= min_key_len:
            grouped[pk].append((count, dev_word))

    vocab: dict[str, list[str]] = {}
    for pk, entries in grouped.items():
        entries.sort(reverse=True)
        vocab[pk] = [w for _, w in entries[:top_n_per_key]]
    return vocab


# Precompute phonetic lookup index over HINGLISH_GAZETTE_LEXICON keys
_LEXICON_KEYS = sorted(HINGLISH_GAZETTE_LEXICON.keys())
_PHONETIC_TO_LEXICON: dict[str, list[str]] = {}
for _k in _LEXICON_KEYS:
    _pk = hinglish_phonetic_key(_k)
    if _pk:
        _PHONETIC_TO_LEXICON.setdefault(_pk, []).append(_k)


def _match_lexicon_term(token: str) -> tuple[str | None, str]:
    """Match a Latin token to the lexicon via exact, phonetic, or fuzzy similarity."""
    lower = token.lower()
    if lower in HINGLISH_GAZETTE_LEXICON:
        return lower, "exact"

    # Exact phonetic skeleton match
    pk = hinglish_phonetic_key(lower)
    if pk and pk in _PHONETIC_TO_LEXICON and len(lower) >= 3:
        candidates = _PHONETIC_TO_LEXICON[pk]
        best = max(
            candidates,
            key=lambda c: difflib.SequenceMatcher(None, lower, c).ratio(),
        )
        if difflib.SequenceMatcher(None, lower, best).ratio() >= 0.62:
            return best, "phonetic"

    # Character-level fuzzy fallback for typos (e.g. 'matrnity', 'notificaton')
    if len(lower) >= 5:
        close = difflib.get_close_matches(lower, _LEXICON_KEYS, n=1, cutoff=0.80)
        if close:
            return close[0], "fuzzy"

    return None, ""


@dataclass
class NormalizedQuery:
    """Structured output from Phase 3 Hinglish query normalization."""

    original_query: str
    cleaned_query: str
    tokens: list[str]
    corrected_tokens: list[str]
    dialect_expansions: dict[str, list[str]]
    phonetic_corrections: dict[str, str]
    bm25_tokens: list[str]
    semantic_query: str
    explanation: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HinglishNormalizer:
    """Phonetic, dialect-aware, and reverse-transliterating normalizer for Hinglish queries."""

    def __init__(self, dev_phonetic_vocab: dict[str, list[str]] | None = None) -> None:
        self.dev_phonetic_vocab = dev_phonetic_vocab or {}

    def normalize(
        self,
        query: str,
        dev_phonetic_vocab: dict[str, list[str]] | None = None,
    ) -> NormalizedQuery:
        cleaned = re.sub(r"\s+", " ", (query or "").strip())
        raw_tokens = _TOKEN_RE.findall(cleaned)
        dev_vocab = dev_phonetic_vocab if dev_phonetic_vocab is not None else self.dev_phonetic_vocab

        corrected_tokens: list[str] = []
        dialect_expansions: dict[str, list[str]] = {}
        phonetic_corrections: dict[str, str] = {}
        bm25_tokens: list[str] = []
        semantic_hints: list[str] = []
        explanation: list[str] = []

        seen_bm25: set[str] = set()
        seen_hints: set[str] = set()

        def add_bm25(tok: str) -> None:
            t = tok.lower()
            if t and t not in seen_bm25:
                seen_bm25.add(t)
                bm25_tokens.append(t)

        for tok in raw_tokens:
            if _DEVANAGARI_RE.search(tok):
                corrected_tokens.append(tok)
                add_bm25(tok)
                if len(tok) >= 3:
                    dpk = devanagari_to_phonetic_key(tok)
                    if len(dpk) >= 3:
                        add_bm25(f"ph_{dpk}")
                continue

            lower = tok.lower()
            if lower in HINGLISH_STOPWORDS:
                continue

            matched_key, match_type = _match_lexicon_term(lower)
            if matched_key:
                if match_type in {"phonetic", "fuzzy"} and matched_key != lower:
                    phonetic_corrections[lower] = matched_key
                    explanation.append(f"Phonetic/spelling match: '{lower}' -> '{matched_key}'")
                corrected_tokens.append(matched_key)
                add_bm25(lower)
                add_bm25(matched_key)

                expansions = HINGLISH_GAZETTE_LEXICON[matched_key]
                dialect_expansions[matched_key] = expansions
                explanation.append(f"Dialect/code-mix map: '{matched_key}' -> {', '.join(expansions)}")
                for exp in expansions:
                    for sub_tok in _TOKEN_RE.findall(exp):
                        add_bm25(sub_tok)
                        if _DEVANAGARI_RE.search(sub_tok) and len(sub_tok) >= 3:
                            dpk = devanagari_to_phonetic_key(sub_tok)
                            if len(dpk) >= 3:
                                add_bm25(f"ph_{dpk}")
                    if exp not in seen_hints:
                        seen_hints.add(exp)
                        semantic_hints.append(exp)
            else:
                corrected_tokens.append(lower)
                add_bm25(lower)

            # Include phonetic skeleton and corpus-anchored reverse Devanagari transliteration
            if len(lower) >= 4 and not lower.isdigit():
                pk = hinglish_phonetic_key(lower)
                if pk and len(pk) >= 3:
                    add_bm25(f"ph_{pk}")
                    if dev_vocab and pk in dev_vocab:
                        dev_matches = dev_vocab[pk]
                        explanation.append(
                            f"Reverse transliteration: '{lower}' -> {', '.join(dev_matches)}"
                        )
                        for dm in dev_matches:
                            add_bm25(dm)
                            if dm not in seen_hints:
                                seen_hints.add(dm)
                                semantic_hints.append(dm)

        if semantic_hints:
            semantic_query = f"{cleaned} ({', '.join(semantic_hints[:16])})"
        else:
            semantic_query = cleaned

        return NormalizedQuery(
            original_query=query,
            cleaned_query=cleaned,
            tokens=raw_tokens,
            corrected_tokens=corrected_tokens,
            dialect_expansions=dialect_expansions,
            phonetic_corrections=phonetic_corrections,
            bm25_tokens=bm25_tokens,
            semantic_query=semantic_query,
            explanation=explanation,
        )


def tokenize_document_for_bm25(text: str) -> list[str]:
    """Tokenize Gazette passage text into normalized words + cross-script phonetic signatures."""
    tokens = _TOKEN_RE.findall(text or "")
    out: list[str] = []
    for tok in tokens:
        if _DEVANAGARI_RE.search(tok):
            out.append(tok)
            if len(tok) >= 3:
                dpk = devanagari_to_phonetic_key(tok)
                if len(dpk) >= 3:
                    out.append(f"ph_{dpk}")
            continue
        lower = tok.lower()
        if lower in HINGLISH_STOPWORDS or len(lower) <= 1:
            continue
        out.append(lower)
        if len(lower) >= 4 and not lower.isdigit():
            pk = hinglish_phonetic_key(lower)
            if pk and len(pk) >= 3:
                out.append(f"ph_{pk}")
    return out

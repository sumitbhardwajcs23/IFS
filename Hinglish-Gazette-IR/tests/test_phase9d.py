"""Tests for Phase 9D: Reverse Roman-to-Devanagari phonetic transliteration & expanded lexicon."""

from __future__ import annotations

from src.phase3_normalizer import (
    HinglishNormalizer,
    build_devanagari_phonetic_vocab,
    devanagari_to_phonetic_key,
    hinglish_phonetic_key,
)


def test_cross_script_phonetic_alignment() -> None:
    pairs = [
        ("pariviksha", "परिवीक्षा"),
        ("lakhnau", "लखनऊ"),
        ("punarvasan", "पुनर्वासन"),
        ("hastantaran", "हस्तान्तरण"),
        ("adhigrahan", "अधिग्रहण"),
        ("chikitsak", "चिकित्सक"),
        ("manchitra", "मानचित्र"),
        ("shergadh", "शेरगढ़"),
        ("chandaosi", "चन्दौसी"),
    ]
    for roman, dev in pairs:
        assert hinglish_phonetic_key(roman) == devanagari_to_phonetic_key(dev)


def test_corpus_anchored_reverse_transliteration() -> None:
    corpus = [
        "पुनर्वासन एवं पुनर्व्यवस्थापन हेतु चन्दौसी भूमि अधिसूचना",
        "पुनर्वासन योजना चन्दौसी ग्राम",
    ]
    vocab = build_devanagari_phonetic_vocab(corpus)
    norm = HinglishNormalizer(dev_phonetic_vocab=vocab).normalize("Chandaosi punarvasan yojana")
    assert "चन्दौसी" in norm.bm25_tokens
    assert "पुनर्वासन" in norm.bm25_tokens
    assert any("Reverse transliteration" in step for step in norm.explanation)


def test_expanded_gazette_lexicon_terms() -> None:
    norm = HinglishNormalizer().normalize("Hakim ka halafnama aur theka jamanat radd")
    assert "शपथ" in norm.bm25_tokens
    assert "पत्र" in norm.bm25_tokens
    assert "ठेका" in norm.bm25_tokens
    assert "जमानत" in norm.bm25_tokens
    assert "निरस्त" in norm.bm25_tokens

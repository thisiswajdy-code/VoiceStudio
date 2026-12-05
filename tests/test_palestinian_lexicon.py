"""scripts/palestinian_lexicon.py: transliteration aliases back into Arabic script."""
import os
import sys
import unicodedata

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import palestinian_lexicon as pl  # noqa: E402


def nfc(text):
    return unicodedata.normalize("NFC", text)

PLS = """<?xml version='1.0' encoding='utf-8'?>
<lexicon version="1.0" xmlns="http://www.w3.org/2005/01/pronunciation-lexicon" xml:lang="ar-PS">
  <lexeme><grapheme>بـ</grapheme><alias>b-</alias></lexeme>
  <lexeme><grapheme>ت</grapheme><alias>-t</alias></lexeme>
  <lexeme><grapheme>بيت</grapheme><alias>bēt</alias></lexeme>
  <lexeme><grapheme>بين</grapheme><alias>bēn</alias></lexeme>
  <lexeme><grapheme>بيّن</grapheme><alias>bayyan</alias></lexeme>
  <lexeme><grapheme>بدّه</grapheme><alias>biddo</alias></lexeme>
  <lexeme><grapheme>سوق</grapheme><alias>sūʔ</alias></lexeme>
  <lexeme><grapheme>قهوة</grapheme><alias>ʔahwe</alias></lexeme>
  <lexeme><grapheme>بالله</grapheme><alias>ballah</alias></lexeme>
  <lexeme><grapheme>ولكن</grapheme><alias>wa-lākin</alias></lexeme>
  <lexeme><grapheme>بعد إذنك</grapheme><alias>baʕd ʔiznak</alias></lexeme>
</lexicon>
"""


@pytest.mark.parametrize("term,alias,expected", [
    ("بحر", "baħar", "بَحَر"),                      # short vowels become harakat
    ("باب", "bāb", "بَاب"),
    ("بدّه", "biddo", "بِدُّه"),                     # doubled consonant, final -o on ه
    ("برقوق", "barʔūʔ", "بَرْؤُوء"),                 # ق said as a glottal stop
    ("قصير", "ʔaṣīr", "أَصِير"),
    ("قال", "ʔāl", "آل"),
    ("بندق", "bunduʔ", "بُنْدُؤ"),
    ("القدس", "l-ʔuds", "الْأُدْس"),                 # hamza after the article is seated as initial
    ("ثلاثة", "talāte", "تَلَاتِة"),                 # ث said as t
    ("باحث", "bāħis", "بَاحِس"),                    # ث said as s
    ("بذر", "bizr", "بِزْر"),                       # ذ said as z
    ("ثقافة", "ŧaqāfe", "ثَقَافِة"),                 # learned words keep ث and ق
    ("بالصدفة", "biṣ-ṣudfe", "بِالصُّدْفِة"),         # the article before a sun letter
    ("بالآخر", "bil-ʔāxir", "بِالْآخِر"),
    ("بنهاية الأمر", "b-nihāyet l-ʔamr", "بْنِهَايِت الْأَمْر"),
    ("بدويّ", "badawi", "بَدَوِي"),
    ("بلديّة", "baladiyye", "بَلَدِيِّة"),
    ("شكرًا", "šukran", "شُكْرًا"),
    ("عادةً", "ʕādatan", "عَادَةً"),
    ("تسعطعش", "tisaʕṭāš", "تِسَعْطَاش"),            # the teens: طعش is said ṭāš
    ("بيت", "bēt", "بيت"),                         # ē has no haraka: left to the engine
    ("برضو", "barḍo", "بَرْضو"),
    ("تكسي", "taksy", "تَكْسِي"),
])
def test_respell(term, alias, expected):
    assert pl.respell(term, alias) == nfc(expected)


@pytest.mark.parametrize("term,alias", [
    ("ولكن", "wa-lākin"),        # a long vowel the spelling does not write
    ("بيت", "kalb"),             # a transliteration of some other word
    ("بيت لحم", "bēt"),          # word counts differ
])
def test_a_transliteration_that_does_not_fit_is_not_guessed(term, alias):
    assert pl.respell(term, alias) is None


def test_build_entries():
    entries, stats = pl.build_entries(pl.read_pls(PLS))
    by_term = {entry["term"]: entry["replacement"] for entry in entries}
    assert stats == {"lexemes": 11, "affixes": 2, "as_written": 1, "unaligned": 1,
                     "entries": len(entries)}
    # Affixes, the phrase with الله and the word that does not fit are left out.
    assert not {"بـ", "ت", "بالله", "ولكن"} & set(by_term)
    # A word that gains no haraka needs no entry, but keeps its spelling:
    # بيّن must not claim the unmarked بين, which is another word.
    assert "بيت" not in by_term and "بين" not in by_term
    assert by_term["بيّن"] == nfc("بَيَّن")
    # Everyday text leaves the shadda out, so the unmarked spelling is entered too.
    assert by_term["بدّه"] == by_term["بده"] == nfc("بِدُّه")
    # Single words also get their form with the article, sun letters assimilated.
    assert by_term["السوق"] == nfc("السُّوء")
    assert by_term["القهوة"] == "الْأَهْوِة"
    assert by_term["البيت"] == "الْبيت"
    assert by_term["بعد إذنك"] == "بَعْد إِزْنَك" and "البعد إذنك" not in by_term
    assert all(entry["type"] == "respelling" and entry["language"] == "*" and entry["enabled"]
               for entry in entries)


def test_latin_mode_keeps_the_transliteration():
    entries, stats = pl.build_entries(pl.read_pls(PLS), mode="latin", language="ar")
    by_term = {entry["term"]: entry["replacement"] for entry in entries}
    assert by_term["قهوة"] == "ʔahwe" and by_term["بدّه"] == by_term["بده"] == "biddo"
    assert stats["affixes"] == 2 and stats["unaligned"] == 0
    assert {entry["language"] for entry in entries} == {"ar"}


def test_entries_are_what_the_dictionary_applies():
    sys.path.insert(0, os.path.join(ROOT, "backend"))
    from services.pronunciation import apply_lexicon

    entries, _ = pl.build_entries(pl.read_pls(PLS))
    lexicon = {entry["term"]: entry["replacement"] for entry in entries}
    assert apply_lexicon("بده قهوة من السوق، بين البيت والسوق.", lexicon) == nfc(
        "بِدُّه أَهْوِة من السُّوء، بين الْبيت والسوق.")


def test_terms_match_text_in_the_form_the_app_normalizes_to():
    """Spoken text is NFC by the time the dictionary sees it, which reorders
    a shadda and a tanween typed the other way round."""
    term = "حرفي\u0651\u064bا"  # shadda, then fathatan: as the lexicon spells it
    entries, _ = pl.build_entries([(term, "ħarfiyyan")])
    terms = {entry["term"] for entry in entries}
    assert nfc(term) != term and {term, nfc(term)} <= terms


def test_a_doctype_is_refused():
    with pytest.raises(ValueError):
        pl.read_pls('<!DOCTYPE lexicon [<!ENTITY a "b">]><lexicon/>')


def test_cli_writes_importable_json(tmp_path, capsys):
    import json

    source, target = tmp_path / "words.pls", tmp_path / "entries.json"
    source.write_text(PLS, encoding="utf-8")
    assert pl.main([str(source), "-o", str(target)]) == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert {"term": "قهوة", "replacement": "أَهْوِة", "type": "respelling",
            "language": "*", "enabled": True} in payload["entries"]
    assert "11 words read" in capsys.readouterr().err

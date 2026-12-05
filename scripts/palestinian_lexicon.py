#!/usr/bin/env python3
"""Turn a Palestinian Arabic transliteration lexicon into dictionary entries.

A PalWeb-style PLS lexicon maps an Arabic word to its Latin transliteration
(``<grapheme>برقوق</grapheme><alias>barʔūʔ</alias>``). A speech engine reading
Arabic script cannot use a Latin alias inside an Arabic sentence, so this
rewrites each alias back into Arabic script that spells out the dialect
pronunciation: short vowels as harakat, doubled consonants as shadda, and the
consonants Palestinian speech changes (ق said as a glottal stop, ث as t or s,
ذ as d or z) written as the sound that is said. ``برقوق`` becomes ``بَرْؤوء``.

The word and its transliteration are aligned letter by letter. An entry whose
transliteration does not fit its spelling is left out, not guessed; the engine
then reads that word as written.

    python scripts/palestinian_lexicon.py lexicon.pls -o entries.json

The JSON imports in Settings → Pronunciation dictionary → Import, or with
``voicestudio pronunciation import``.
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator, Optional

SHADDA, FATHA, DAMMA, KASRA, SUKUN, FATHATAN = "ّ", "َ", "ُ", "ِ", "ْ", "ً"
TATWEEL = "ـ"
_MARKS = {SHADDA, FATHA, DAMMA, KASRA, SUKUN, FATHATAN, "ٌ", "ٍ"}
_HARAKA = {"a": FATHA, "i": KASRA, "e": KASRA, "u": DAMMA, "o": DAMMA}
_SHORT = "aiueo"
_LONG = "āīūēō"
_HAMZAS = "ءأإؤئ"
_SUN = "تثدذرزسشصضطظلن"

# Arabic letter -> the transliterated consonants it can stand for.
_CONSONANTS = {
    "ب": "b", "ت": "t", "ث": "ŧts", "ج": "žg", "ح": "ħ", "خ": "x", "د": "d",
    "ذ": "ðdz", "ر": "r", "ز": "zẓ", "س": "s", "ش": "š", "ص": "ṣ", "ض": "ḍẓ",
    "ط": "ṭ", "ظ": "ẓḍ", "ع": "ʕ", "غ": "ġg", "ف": "fv", "ق": "qʔgk", "ك": "k",
    "ل": "l", "م": "m", "ن": "n", "ه": "h", "و": "w", "ي": "y",
    "ء": "ʔ", "أ": "ʔ", "إ": "ʔ", "ؤ": "ʔ", "ئ": "ʔ",
}
# (letter, sound) -> the letter that spells that sound. "ʔ" for ق is seated
# as a hamza when the word is written out.
_RESPELL = {
    ("ث", "t"): "ت", ("ث", "s"): "س", ("ذ", "d"): "د", ("ذ", "z"): "ز",
    ("ظ", "ḍ"): "ض", ("ض", "ẓ"): "ظ", ("ز", "ẓ"): "ظ", ("ق", "ʔ"): "ء", ("ق", "k"): "ك",
}


class _Unit:
    """One written letter and the sounds the transliteration gives it."""

    __slots__ = ("letter", "kind", "double", "vowel", "seat")

    def __init__(self, letter: str, kind: str, double: bool = False, vowel: str = "",
                 seat: bool = False):
        self.letter = letter  # as it will be written
        self.kind = kind      # "cons" | "long" | "madda" | "silent" | "nunation"
        self.double = double
        self.vowel = vowel    # short vowel after a consonant, or the long vowel itself
        self.seat = seat      # a hamza whose carrier is chosen when rendering


def _letters(word: str) -> list[tuple[str, bool, bool]]:
    """``(letter, has_shadda, has_fathatan)`` for each base letter."""
    out: list[tuple[str, bool, bool]] = []
    for ch in word:
        if ch in _MARKS:
            if out:
                letter, shadda, nunation = out[-1]
                out[-1] = (letter, shadda or ch == SHADDA, nunation or ch == FATHATAN)
        else:
            out.append((ch, False, False))
    return out


def _options(letters, i: int, sounds: str, j: int, prev: Optional[_Unit]) -> Iterator[tuple[int, _Unit]]:
    """Ways letter ``i`` can account for ``sounds[j:]``: ``(sounds used, unit)``."""
    letter, _shadda, nunation = letters[i]
    first, last = i == 0, i == len(letters) - 1
    rest = sounds[j:]
    after_vowel = prev is not None and (prev.vowel != "" or prev.kind in ("long", "madda", "nunation"))

    def short_then(used: int) -> Iterator[tuple[int, str]]:
        if rest[used:used + 1] and rest[used] in _SHORT:
            yield used + 1, rest[used]
        yield used, ""

    if letter == "ا":
        if first:
            start = 1 if rest[:1] == "ʔ" else 0
            if rest[start:start + 1] and rest[start] in _SHORT:
                yield start + 1, _Unit("ا", "cons", vowel=rest[start])
            # The article's alef is not said after a word-initial "l-".
            if len(letters) > 1 and letters[1][0] == "ل":
                yield 0, _Unit("ا", "silent")
        else:
            if rest[:1] == "ā" and prev is not None and prev.vowel == "":
                yield 1, _Unit("ا", "long", vowel="ā")
            if after_vowel or (i + 1 < len(letters) and letters[i + 1][0] == "ل"):
                yield 0, _Unit("ا", "silent")
        return
    if letter == "آ":
        for lead in ("ʔā", "ā"):
            if rest.startswith(lead):
                yield len(lead), _Unit("آ", "madda", vowel="ā")
        return
    if letter == "ى":
        if last and prev is not None and prev.vowel == "a":
            yield 0, _Unit("ى", "silent")
        return
    if letter == "ة":
        if nunation:
            if rest[:3] == "tan":  # عادةً ʕādatan
                yield 3, _Unit("ة", "nunation")
        elif rest[:1] == "t":
            yield 1, _Unit("ت", "cons")  # said in a construct: nihāyet, sayyārt
        elif after_vowel:
            if rest[:1] == "h":
                yield 1, _Unit("ة", "silent")
            yield 0, _Unit("ة", "silent")
        return
    if (letter == "ع" and rest[:1] == "ā" and prev is not None and prev.vowel == ""
            and i + 2 == len(letters) and letters[i + 1][0] == "ش"):
        yield 1, _Unit("ا", "long", vowel="ā")  # the teens: طعش is said ṭāš

    if letter in "وي" and prev is not None and prev.vowel == "" and prev.kind in ("cons",):
        longs, shorts = ("ūō", "uo") if letter == "و" else ("īē", "ie")
        if rest[:1] and rest[0] in longs:
            yield 1, _Unit(letter, "long", vowel=rest[0])
        if rest[:1] and rest[0] in shorts:
            # A short vowel written with its letter (بدو badu, برضو barḍo,
            # بدويّ badawi, بلاستيك blāstik).
            yield 1, _Unit(letter, "long", vowel={"u": "ū", "o": "ō", "i": "ī", "e": "ē"}[rest[0]])
        if letter == "ي" and last and rest == "y":
            yield 1, _Unit(letter, "long", vowel="ī")  # تكسي taksy

    said = _CONSONANTS.get(letter, "")
    if rest[:1] and rest[0] in said:
        sound = rest[0]
        written = _RESPELL.get((letter, sound), letter)
        seat = written == "ء" and letter == "ق"
        widths = (2, 1) if rest[1:2] == sound else (1,)
        for width in widths:
            if nunation:
                if rest[width:width + 2] == "an":
                    yield width + 2, _Unit(written, "nunation", double=width == 2, seat=seat)
                continue
            for used, vowel in short_then(width):
                yield used, _Unit(written, "cons", double=width == 2, vowel=vowel, seat=seat)

    if letter == "ه" and last and prev is not None and prev.vowel in ("o", "a", "e", "u"):
        yield 0, _Unit("ه", "silent")  # بدّه biddo
    if letter == "ل" and i + 1 < len(letters) and (
        (prev is not None and prev.kind == "silent" and prev.letter == "ا") or first
    ):
        # The article's lam before a sun letter: written, not said (biṣ-ṣudfe).
        nxt = _CONSONANTS.get(letters[i + 1][0], "")
        if rest[:1] and rest[0] in nxt and rest[1:2] == rest[0] and letters[i + 1][0] in _SUN:
            yield 0, _Unit("ل", "silent")


def _align(letters, sounds: str) -> Optional[list[_Unit]]:
    """The first reading of ``letters`` that uses up exactly ``sounds``."""
    dead: set[tuple[int, int, str, str]] = set()

    def walk(i: int, j: int, prev: Optional[_Unit]) -> Optional[list[_Unit]]:
        if i == len(letters):
            return [] if j == len(sounds) else None
        state = (i, j, prev.kind if prev else "", prev.vowel if prev else "")
        if state in dead:
            return None
        for used, unit in _options(letters, i, sounds, j, prev):
            tail = walk(i + 1, j + used, unit)
            if tail is not None:
                return [unit] + tail
        dead.add(state)
        return None

    return walk(0, 0, None)


def _hamza_seat(before: str, after: str, first: bool, last: bool) -> str:
    """The carrier a hamza takes between the vowels ``before`` and ``after``."""
    if first:
        return "إ" if after in ("i", "e", "ī", "ē") else "أ"
    if last and (before == "" or before in _LONG):
        return "ء"
    if after in ("i", "e", "ī", "ē") or before in ("i", "e", "ī", "ē"):
        return "ئ"
    if after in ("u", "o", "ū", "ō") or before in ("u", "o"):
        return "ؤ"
    if (before != "" and before in _LONG) or (before == "" and after == ""):
        return "ء"
    return "أ"


def _write(units: list[_Unit], article: bool = False) -> str:
    """Arabic script, with harakat, for an aligned word."""
    out: list[str] = []
    if article:
        head = units[0]
        if head.letter in _SUN and not head.seat:
            out.append("ال")
            head = _Unit(head.letter, head.kind, True, head.vowel, head.seat)
            units = [head] + units[1:]
        else:
            out.append("ال" + SUKUN)
    skip = False
    for n, unit in enumerate(units):
        if skip:
            skip = False
            continue
        nxt = units[n + 1] if n + 1 < len(units) else None
        prev = units[n - 1] if n else None
        last = nxt is None
        # After the article a hamza is still seated as initial (القدس l-ʔuds).
        first = n == 0 or (prev.letter == "ل" and prev.vowel == "" and n >= 2
                           and units[n - 2].letter == "ا" and units[n - 2].kind == "silent")
        follows_long = nxt is not None and nxt.kind == "long"
        if unit.kind in ("silent", "long", "madda"):
            out.append(unit.letter)
            continue
        letter = unit.letter
        if unit.seat:
            before = "" if prev is None else prev.vowel
            after = unit.vowel or (nxt.vowel if follows_long else "")
            letter = _hamza_seat(before, after, first, last)
            if letter == "أ" and follows_long and nxt.vowel == "ā" and not unit.double:
                out.append("آ")  # hamza + long a share one letter
                skip = True
                continue
        out.append(letter)
        if unit.double:
            out.append(SHADDA)
        if unit.kind == "nunation":
            out.append(FATHATAN)
        elif unit.vowel:
            out.append(_HARAKA[unit.vowel])
        elif follows_long:
            # ē and ō have no haraka of their own; the bare letter is the
            # closest spelling, so the engine's dialect reading decides.
            out.append({"ā": FATHA, "ī": KASRA, "ū": DAMMA}.get(nxt.vowel, ""))
        elif not last:
            out.append(SUKUN)
    # NFC, the form VoiceStudio normalizes spoken text to (haraka before shadda).
    return unicodedata.normalize("NFC", "".join(out))


def _strip_marks(text: str) -> str:
    return "".join(ch for ch in text if ch not in _MARKS)


def _align_term(term: str, alias: str) -> Optional[list[list[_Unit]]]:
    words, said = term.split(), alias.split()
    if not words or len(words) != len(said):
        return None
    aligned = []
    for word, sounds in zip(words, said):
        units = _align(_letters(word), sounds.replace("-", ""))
        if units is None:
            return None
        aligned.append(units)
    return aligned


def respell(term: str, alias: str) -> Optional[str]:
    """``term`` rewritten in Arabic script as ``alias`` says it, or ``None``
    when the two do not line up."""
    aligned = _align_term(term, alias)
    return None if aligned is None else " ".join(_write(units) for units in aligned)


def _reads_as_written(term: str) -> bool:
    """Phrases with الله: engines know the word, and respelling its letters
    would break the one spelling they recognise."""
    return "لله" in _strip_marks(term)


def _is_affix(term: str, alias: str) -> bool:
    """Prefixes and suffixes (``بـ`` → ``b-``, ``ت`` → ``-t``) are grammar
    notes, not words that appear on their own."""
    return TATWEEL in term or alias.startswith("-") or alias.endswith("-")


def read_pls(text: str) -> list[tuple[str, str]]:
    """``(grapheme, alias)`` pairs from a PLS lexicon, in document order."""
    upper = text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        raise ValueError("Lexicons with a DOCTYPE or entity declarations are not accepted.")
    pairs = []
    for lexeme in ET.fromstring(text):
        grapheme = alias = None
        for child in lexeme:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "grapheme" and grapheme is None:
                grapheme = " ".join((child.text or "").split())
            elif tag == "alias" and alias is None:
                alias = " ".join((child.text or "").split())
        if grapheme and alias:
            pairs.append((grapheme, alias))
    return pairs


def build_entries(pairs, mode: str = "arabic", language: str = "*") -> tuple[list[dict], dict]:
    """Dictionary entries for ``(grapheme, alias)`` pairs, and counts of what
    happened to them.

    ``mode="arabic"`` writes the pronunciation in Arabic script; ``"latin"``
    keeps the transliteration as the replacement. Each word is entered as the
    lexicon spells it and, when that carries a shadda, also without marks,
    because everyday text leaves them out; where two words share an unmarked
    spelling, the unmarked form goes to whichever spells it that way itself,
    else to the first. In Arabic mode a single word also gets its form with
    the definite article.
    """
    stats = {"lexemes": 0, "affixes": 0, "as_written": 0, "unaligned": 0, "entries": 0}
    chosen: dict[str, str] = {}
    exact: set[str] = set()
    variants: list[tuple[str, str]] = []
    for term, alias in pairs:
        stats["lexemes"] += 1
        if _is_affix(term, alias):
            stats["affixes"] += 1
            continue
        if mode == "arabic" and _reads_as_written(term):
            stats["as_written"] += 1
            continue
        if mode == "latin":
            forms = [(term, alias)]
        else:
            aligned = _align_term(term, alias)
            if aligned is None:
                stats["unaligned"] += 1
                continue
            forms = [(term, " ".join(_write(units) for units in aligned))]
            units = aligned[0]
            if (len(aligned) == 1 and len(term) > 1 and not term.startswith("ال")
                    and units[0].kind == "cons" and units[0].letter != "ا"
                    and (units[0].vowel or (len(units) > 1 and units[1].kind == "long"))):
                forms.append(("ال" + term, _write(units, article=True)))
        # Spoken text reaches the dictionary in NFC, so that spelling is the
        # one that matches; the lexicon's own is kept beside it when it differs.
        forms = list(dict.fromkeys(
            (spelling, replacement) for form, replacement in forms
            for spelling in (unicodedata.normalize("NFC", form), form)))
        for form, replacement in forms:
            if form not in exact:
                exact.add(form)
                # بيت bēt gains no haraka: nothing to tell the engine, but the
                # spelling is taken, so بيّن cannot claim it as its unmarked form.
                if replacement != form:
                    chosen[form] = replacement
            bare = _strip_marks(form)
            if bare != form:
                variants.append((bare, replacement))
    for bare, replacement in variants:
        if bare not in exact:
            chosen.setdefault(bare, replacement)
    entries = [
        {"term": term, "replacement": replacement, "type": "respelling",
         "language": language, "enabled": True}
        for term, replacement in chosen.items()
    ]
    stats["entries"] = len(entries)
    return entries, stats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("lexicon", type=Path, help="PLS lexicon with transliteration aliases")
    parser.add_argument("-o", "--output", type=Path, help="write the entries here (default: stdout)")
    parser.add_argument("--mode", choices=("arabic", "latin"), default="arabic",
                        help="arabic: respell in Arabic script with harakat (default); "
                             "latin: keep the transliteration")
    parser.add_argument("--language", default="*",
                        help="dictionary language for the entries (default: every language)")
    args = parser.parse_args(argv)
    entries, stats = build_entries(read_pls(args.lexicon.read_text(encoding="utf-8")),
                                   mode=args.mode, language=args.language)
    payload = json.dumps({"entries": entries}, ensure_ascii=False, indent=1) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    print(f"{stats['lexemes']} words read, {stats['entries']} entries written; "
          f"left out: {stats['affixes']} affixes, {stats['as_written']} phrases with الله "
          f"(read as written), {stats['unaligned']} whose transliteration does not "
          "fit the spelling.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

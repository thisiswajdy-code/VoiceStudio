"""Every literal matched by the lexicon must use that entry's replacement."""
import pytest


@pytest.mark.parametrize('term,text', [('GIF', 'gıf'), ('index', 'İNDEX'), ('seek', 'ſeek'), ('kelvin', 'KELVIN')])
def test_regex_case_matches_use_the_matched_entry(term, text):
    from services.pronunciation import apply_lexicon

    assert apply_lexicon('Say ' + text + '.', {term: 'replacement'}) == 'Say replacement.'


def test_distinct_literals_do_not_share_a_casefold_replacement():
    from services.pronunciation import apply_lexicon

    assert apply_lexicon('Straße STRASSE', {'Straße': 'street', 'STRASSE': 'avenue'}) == 'street avenue'
    assert apply_lexicon('Dr. Smith Dr.', {'Dr.': 'Doctor', 'Dr. Smith': 'Professor Smith'}) == 'Professor Smith Doctor'


def test_case_variants_keep_last_entry_precedence():
    from services.pronunciation import apply_lexicon

    assert apply_lexicon('GIF gif', {'GIF': 'global', 'gif': 'local'}) == 'local local'
    assert apply_lexicon('GIF gif', {'gif': 'local', 'GIF': 'global'}) == 'global global'


def test_language_specific_case_variant_overrides_global():
    from services.pronunciation import apply_lexicon

    from services.pronunciation import entries_for_language

    entries = [
        {'term': 'GIF', 'replacement': 'global', 'type': 'respelling', 'language': '*', 'enabled': 1},
        {'term': 'gif', 'replacement': 'local', 'type': 'respelling', 'language': 'en', 'enabled': 1},
    ]
    assert apply_lexicon('GIF gif', entries_for_language(entries, 'en-US')) == 'local local'


# A combining mark belongs to the word its base letter is in. ``\b`` alone saw
# a word break before it, so a key matched inside a longer word and left the
# rest of that word stranded after the respelling.
@pytest.mark.parametrize('term,text', [
    ('كتب', 'كتبَت'),      # Arabic: a vowel mark follows the key's last letter
    ('حبّ', 'حبّة'),       # Arabic: the key ends in a shadda, a letter follows
    ('بدويّ', 'بدويّة'),
    ('تب', 'كَتب'),        # a mark sits before the key's first letter
    ('राम', 'रामा'),       # Devanagari: a vowel sign follows
    ('cafe', 'café'),  # a decomposed accent follows
    ('cat', 'écat'),
])
def test_a_key_does_not_match_inside_a_word_continued_by_a_mark(term, text):
    from services.pronunciation import apply_lexicon

    assert apply_lexicon(text, {term: 'X'}) == text
    assert apply_lexicon(f'({text})', {term: 'X'}) == f'({text})'


@pytest.mark.parametrize('term,text,expected', [
    ('حبّ', 'هذا حبّ.', 'هذا X.'),
    ('حبّ', 'حبّ، حبّة', 'X، حبّة'),
    ('بدّه', 'هو بدّه يروح', 'هو X يروح'),
    ('बार', 'एक बार फिर', 'एक X फिर'),
    ('café', 'A café here', 'A X here'),
    ('東京', '東京に行く', 'Xに行く'),   # scripts without spaces still match mid-sentence
    ('が', 'がく', 'がく'),
    ('が', 'がく', 'Xく'),
])
def test_whole_words_with_marks_still_match(term, text, expected):
    from services.pronunciation import apply_lexicon

    assert apply_lexicon(text, {term: 'X'}) == expected


def test_longest_key_still_wins_across_boundary_kinds():
    from services.pronunciation import apply_lexicon

    lexicon = {'حبّ': 'A', 'حبّة': 'B', 'Dr.': 'Doctor', 'Dr. Smith': 'Professor Smith', 'cat': 'C'}
    assert apply_lexicon('حبّة حبّ Dr. Smith Dr. cat category', lexicon) == (
        'B A Professor Smith Doctor C category')


def test_a_large_lexicon_matches_like_a_small_one(monkeypatch):
    """Past the prefilter threshold only keys present in the text are tried;
    the result must be what trying every key gives."""
    import services.pronunciation as pron

    lexicon = {f'filler{i}': f'F{i}' for i in range(200)}
    lexicon.update({
        'حبّ': 'A', 'حبّة': 'B', 'بدّه': 'C', 'يا شباب': 'D', 'GIF': 'jif', 'gif': 'local',
        'index': 'I', 'seek': 'S', 'Dr.': 'Doctor', 'Dr. Smith': 'Professor Smith',
        '東京': 'Tokyo', 'Straße': 'street', 'STRASSE': 'avenue', '42': 'forty-two',
    })
    texts = [
        'حبّة حبّ، بدّه يا شباب! كتبَت', 'GIF gıf Gif İNDEX ſeek', 'Dr. Smith and Dr. Jones',
        '東京に行く 42 filler7 FILLER199 filler1999', 'Straße STRASSE strasse', 'nothing here', '',
    ]
    filtered = [pron.apply_lexicon(text, lexicon) for text in texts]
    monkeypatch.setattr(pron, '_PREFILTER_MIN_KEYS', 10 ** 9)
    assert filtered == [pron.apply_lexicon(text, lexicon) for text in texts]
    assert filtered[0] == 'B A، C D! كتبَت'
    assert filtered[3] == 'Tokyoに行く forty-two F7 F199 filler1999'

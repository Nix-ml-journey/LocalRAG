"""Spoken words, the one module that decides what counts as one: the sentence splitter, the tokenizer, the
stripping of cues and {{INVENTED}} mark delimiters, stems, and the word lists (function words, irregular pasts). checks
and logic both depend on it, neither on the other."""
import re

CUE = re.compile(r"\[[^\]]*\]")
# sentence boundary; a [S#] tag after the full stop stays with its sentence, and the tag itself ends one
# an initial ("J. Habakuk"), a title ("Dr. Smith") or a lower-case continuation ("1861 [S1] before", "i.e. the")
# is not a sentence end;
# a closing }} of an {{INVENTED}} mark is
SENT = r"(?<=[.!?…”\"\]}])(?<!\b[A-Z]\.)(?<!\bMr\.)(?<!\bDr\.)(?<!\bSt\.)(?<!\bMrs\.)(?<!\bCapt\.)\s+(?!\[S\d)(?![a-z])"


def sentences(text: str):
    """The one sentence splitter every check uses (initials and titles do not end a sentence)."""
    return re.split(SENT, text)


def words(t: str):
    return re.findall(r"[\w']+", CUE.sub(" ", t).lower().replace("’", "'"))  # \w: "Félix" is one word


def unmark(text):
    """The text with the mark delimiters turned into spaces and the marked words kept (for counting words)."""
    return re.sub(r"\{\{INVENTED:|\}\}", " ", text)


def spoken_words(t: str):
    """The words a narrator says: no cues, no mark delimiters (so "invented" is not counted), lower case."""
    return words(unmark(t))


def stem(w):
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us")) else w  # "nervous" stays


STOP = set("""about above after again against along also always another around because before behind being below between
beyond could doing during every exactly except further having himself herself itself might never often other
should since still than their theirs them themselves there these they those though through under until upon
very were what when where whether which while whose would your yours yourself""".split())
FUNC = STOP | set("""that with from this they them were been have into over like just when then than what your
does some only more each even also very much such back there here will""".split())
PAST_IRREGULAR = set("""was were had did could would began broke brought built bought caught chose came dealt dug drew
drank drove ate fell fed felt fought found fled flew forgot froze got gave went grew hung heard hid held kept knelt knew
laid led left lent lay lit lost made meant met paid ran rang rose said saw sought sold sent shook shone shot shrank sang
sank sat slept slid spoke spent spun stood stole stuck stung struck swore swept swam swung took taught tore told thought
threw understood woke wore wept won wound wrote bit blew bent bound bred clung crept forgave forbade leapt overheard rode
sprang strode strove trod withdrew dreamt burnt spat""".split())


def content_set(text):
    """The distinct content words (4+ letters, no function words) of a stretch of text."""
    return {w for w in spoken_words(text) if len(w) >= 4 and w not in FUNC}

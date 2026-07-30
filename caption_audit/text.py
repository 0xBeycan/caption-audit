"""Tokenising and string helpers.

Captions arrive in two shapes - comma-separated tag lists and natural
sentences - and both have to collapse into the same comparable unit.
"""

import re
import unicodedata

from .constants import SEGMENT_RE, TOKEN_RE


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("–", "-").replace("—", "-")
    return text.lower()

def tokenize(text):
    """Lowercase, punctuation-stripped token stream for the whole caption."""
    out = []
    for tok in TOKEN_RE.findall(normalize_text(text)):
        tok = tok.strip("-_'")
        if tok:
            out.append(tok)
    return out

def segments(text):
    """Comma-segment view, kept close to the original for tag-style datasets.

    Tag lists ('red silk scarf, black top') and natural
    sentences both collapse into a list of phrase units. N-grams are built
    inside these units so they never straddle a comma, which would otherwise
    manufacture phantom phrases like 'hair wearing a'.
    """
    raw = normalize_text(text)
    out = []
    for seg in SEGMENT_RE.split(raw):
        if seg is None:
            continue
        seg = seg.strip().strip(".")
        seg = re.sub(r"\s+", " ", seg)
        if seg:
            out.append(seg)
    return out

def ngrams_of(token_lists, n):
    grams = []
    for toks in token_lists:
        for i in range(len(toks) - n + 1):
            grams.append(" ".join(toks[i:i + n]))
    return grams

def levenshtein(a, b, cutoff=2):
    if abs(len(a) - len(b)) > cutoff:
        return cutoff + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        best = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur.append(v)
            best = min(best, v)
        if best > cutoff:
            return cutoff + 1
        prev = cur
    return prev[-1]

def is_contiguous_in(needle, hay):
    n = len(needle)
    return any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))

def find_subsequence(hay, needle):
    if not needle:
        return None
    first = needle[0]
    for i, tok in enumerate(hay):
        if tok == first and hay[i:i + len(needle)] == needle:
            return i
    return None

def shorten(s, width):
    s = " ".join(s.split())
    return s if len(s) <= width else s[:width - 1] + "…"

def wrap(text, width, indent):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return ("\n" + indent).join(lines)

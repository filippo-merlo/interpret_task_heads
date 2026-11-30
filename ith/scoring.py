"""Where a reply's answer ends, and whether it is correct (the flexible score)."""

from __future__ import annotations

import re
import unicodedata

_LEADING = re.compile(r"^\W+")
_ARTICLE = re.compile(r"^(?:(?:a|an|the|der|die|das|den|dem|des|ein|eine|einen|einem|einer|le|la|les|un|une|"
                      r"el|los|las|uno|una|to)\s+|l['’ʼ]\s*)")
_PARENTHESIS = re.compile(r"\([^)]*\)")
_POSSESSIVE = re.compile(r"['’ʼ]s\b")
_JOINER = re.compile(r"(?<=\w)[-‐'’ʼ](?=\w)")


def answer(text: str) -> str:
    """The reply up to its first stop: the example delimiter ``;``, or a newline once the reply has begun
    (a leading newline is kept, so that it does not leave an empty answer)."""
    begun = len(text) - len(text.lstrip())
    cuts = [i for i in (text.find(";"), text.find("\n", begun)) if i >= 0]
    return text[:min(cuts, default=len(text))]


def complete(text: str) -> bool:
    """Whether generation can stop: the reply already holds a stop."""
    return answer(text) != text


def normalise(text: str, cased: bool = False) -> str:
    """Lower case, without a leading article or "to", accents or punctuation.

    A hyphen or apostrophe inside a word joins it (``non-corresponding``), a possessive ``'s`` is dropped,
    and any other punctuation separates words (``petit(e)``, ``Peru/Ecuador``). With ``cased``, letter case
    is kept and no article is removed: the answer is then a letter or a word in a given case, and ``a`` is
    an answer there, not an article.
    """
    text = _LEADING.sub("", text)
    text = text if cased else _ARTICLE.sub("", text.lower())
    text = _JOINER.sub("", _POSSESSIVE.sub("", text))
    text = "".join(" " if unicodedata.category(c)[0] == "P" else c for c in unicodedata.normalize("NFD", text)
                   if unicodedata.category(c)[0] != "M" and unicodedata.category(c) != "Lm")
    return " ".join(text.split())


def correct(answer_text: str, reference: str, cased: bool = False) -> bool:
    """The answer begins with the whole reference, as words; a parenthesis in the reference is optional
    (``Euro (EUR)``). With ``cased`` (``tasks.CASED``), letter case counts."""
    reply = normalise(answer_text, cased)
    references = {normalise(reference, cased), normalise(_PARENTHESIS.sub(" ", reference), cased)} - {""}
    return any(reply == ref or reply.startswith(ref + " ") for ref in references)

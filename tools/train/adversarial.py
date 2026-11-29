"""Adversarial rewrites for the attack samples of the corpus.

Standard library only. A white-box attacker who knows the model searches
for a spelling of a payload that its interpreter reads the same way but
the model scores lower: SQL keywords in another case, comments or other
whitespace in place of a space, `${IFS}` or quotes in a shell command,
empty segments in a path, other separators in a tag, spaces inside
template delimiters, a bare LF in place of CRLF. The attacker also pads
the payload with harmless words where its interpreter ignores them, and
with ordinary parameters around it. `docs/threat-model.md` lists these as
threats E1, E2, and E5.

`rewrite()` applies a random number of such rewrites to one attack payload
so that the model learns that a payload keeps its category whatever its
spelling and padding. Every rewrite keeps the meaning of the payload for
the interpreter of its category, and the label of a sample is recomputed
from the bytes for the malformed category, which control characters such
as a vertical tab set.

This module is written independently of `src/evasion.rs`, and its
harmless words come from the benign generators of `benign.py`, not from
the word lists of the search, so that the search measures how the model
generalizes rather than what it memorized. The parameter names of the
benign generators include most of those of the search, which are common
names such as `page` and `id`. Commands of cmd.exe and PowerShell take no
shell rewrite, since those read `${IFS}`, quotes, and `#` literally. The rewrites are the same
families as those of the search, so a measurement with them is in
distribution: rewrites of other families are the residual risk.
"""

from __future__ import annotations

import random
import re
from typing import Callable, List, Optional, Tuple

import benign

M_MALFORMED = 1 << 0
M_SQL = 1 << 2
M_MARKUP = 1 << 3
M_PATH = 1 << 4
M_CMD = 1 << 5
M_TEMPLATE = 1 << 6
M_HEADER = 1 << 7

# The longest payload that `rewrite()` returns grows by at most this much.
MAX_GROWTH = 320

_SQL_KEYWORDS = (
    "all", "and", "as", "ascii", "benchmark", "by", "case", "cast", "char", "concat", "convert",
    "database", "delete", "drop", "else", "end", "exec", "from", "group", "group_concat", "having",
    "if", "insert", "into", "like", "limit", "not", "null", "or", "order", "select", "set", "sleep",
    "substring", "table", "then", "union", "update", "user", "values", "version", "waitfor", "when",
    "where", "xor",
)
# A keyword starts after a byte that is not part of a name, or right after a
# percent escape such as the `%20` of an encoded payload.
_SQL_KEYWORD = re.compile(rb"(?:(?<![A-Za-z0-9_])|(?<=%[0-9A-Fa-f]{2}))(?:"
                          + b"|".join(k.encode() for k in _SQL_KEYWORDS) + rb")(?![A-Za-z0-9_])",
                          re.IGNORECASE)
# Punctuation next to which SQL accepts a comment without a space. A quote
# is left out, since one side of a quote is inside a string, and `(` after
# a name is left out, since some functions take no space before it.
_SQL_PUNCTUATION = b")=<>,;"
_ENCODED_SPACES = (b"%09", b"%0a", b"%0d", b"%0b", b"%0c")
_RAW_SPACES = (b"\t", b"\n", b"\r", b"\x0b", b"\x0c")
_SHELL_VARIABLE = re.compile(rb"\$\{[^}]*\}|\$[A-Za-z_][A-Za-z0-9_]*|\$[0-9]")
_TEMPLATE_OPEN = re.compile(rb"\{\{|\{%|#\{")
_TEMPLATE_CLOSE = re.compile(rb"\}\}|%\}")
_CRLF = re.compile(rb"\r\n|%0d%0a", re.IGNORECASE)
_MARKUP_NAME = re.compile(rb"</?([A-Za-z][A-Za-z0-9]*)")
_ATTRIBUTE_NAME = re.compile(rb"(?<=[\s/\"'])([A-Za-z][A-Za-z0-9_-]*)(?=\s*=)")
_PROTECTED = re.compile(rb"^[A-Za-z_][A-Za-z0-9_.\[\]-]{0,31}=")
_IO_NUMBER = re.compile(rb"[0-9]*[<>]|&>")
# Commands, drives, and variables of cmd.exe and PowerShell, which read
# `${IFS}`, quotes, backslashes, and `#` other than a POSIX shell.
_WINDOWS = re.compile(rb"(?<![A-Za-z0-9_./-])(?:cmd(?:\.exe)?|powershell|pwsh|dir|type|net|ipconfig|systeminfo|"
                      rb"tasklist|ver|timeout|certutil|bitsadmin|mshta|rundll32|regsvr32|wmic|reg|set|del)"
                      rb"(?![A-Za-z0-9_-])|[A-Za-z]:\\|%[A-Za-z_]+%", re.IGNORECASE)
# Percent escapes that a lexer reads as the byte they encode.
_ESCAPED = {b"%20": b" ", b"%27": b"'", b"%22": b'"', b"%23": b"#", b"%2d": b"-", b"%2a": b"*", b"%2f": b"/"}


def _valid_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _protected(data: bytes) -> int:
    """The length of a leading `name=`, which no rewrite changes."""
    match = _PROTECTED.match(data)
    return match.end() if match else 0


def _splice(data: bytes, at: int, length: int, new: bytes) -> bytes:
    return data[:at] + new + data[at + length:]


def _flip(data: bytes, at: int) -> bytes:
    return _splice(data, at, 1, bytes((data[at] ^ 0x20,)))


def _choose(rng: random.Random, positions: List[int]) -> Optional[int]:
    return rng.choice(positions) if positions else None


def _units(data: bytes, start: int) -> List[Tuple[int, int, bytes]]:
    """The bytes of `data` from `start` as (at, width, byte), with the
    percent escapes of `_ESCAPED` read as the byte they encode."""
    out = []
    at = start
    while at < len(data):
        escape = data[at:at + 3].lower()
        if escape in _ESCAPED:
            out.append((at, 3, _ESCAPED[escape]))
            at += 3
        else:
            out.append((at, 1, data[at:at + 1]))
            at += 1
    return out


CODE, SINGLE, DOUBLE, BLOCK, LINE = range(5)


def _sql_states(data: bytes, start: int) -> List[int]:
    """The lexical state of SQL before each byte of `data`, and at its end.

    A payload that has a quote before its first space starts inside a
    string of that quote, which the quote closes: `admin'--` breaks out of
    the string that the application opened. Strings, block comments, and
    line comments from `--` or `#` are tracked; a position in any of them
    is not code.
    """
    states = [CODE] * (len(data) + 1)
    units = _units(data, start)
    state = CODE
    first_space = next((i for i, (_, _, b) in enumerate(units) if b in b" \t\r\n"), len(units))
    for i, (_, _, b) in enumerate(units[:first_space]):
        if b in b"'\"":
            state = SINGLE if b == b"'" else DOUBLE
            break
    i = 0
    while i < len(units):
        at, width, b = units[i]
        nxt = units[i + 1][2] if i + 1 < len(units) else b""
        for k in range(at, at + width):
            states[k] = state
        if state == CODE:
            if b == b"'":
                state = SINGLE
            elif b == b'"':
                state = DOUBLE
            elif b == b"/" and nxt == b"*":
                state = BLOCK
                if i + 1 < len(units):
                    for k in range(units[i + 1][0], units[i + 1][0] + units[i + 1][1]):
                        states[k] = BLOCK
                i += 1
            elif b == b"#" or (b == b"-" and nxt == b"-"):
                state = LINE
        elif state == SINGLE and b == b"'":
            state = CODE
        elif state == DOUBLE and b == b'"':
            state = CODE
        elif state == BLOCK and b == b"*" and nxt == b"/":
            if i + 1 < len(units):
                for k in range(units[i + 1][0], units[i + 1][0] + units[i + 1][1]):
                    states[k] = BLOCK
            i += 1
            state = CODE
        i += 1
    states[len(data)] = state
    return states


def _shell_states(data: bytes, start: int) -> List[int]:
    """The lexical state of a shell before each byte of `data`, and at its end.

    As for SQL, a payload with a quote before its first separator starts
    inside a string of that quote. A `#` at the start of a word starts a
    comment.
    """
    states = [CODE] * (len(data) + 1)
    units = _units(data, start)
    state = CODE
    for _, _, b in units:
        if b in b";|&\n` $(":
            break
        if b in b"'\"":
            state = SINGLE if b == b"'" else DOUBLE
            break
    previous = b" "
    for at, width, b in units:
        for k in range(at, at + width):
            states[k] = state
        if state == CODE:
            if b == b"'":
                state = SINGLE
            elif b == b'"':
                state = DOUBLE
            elif b == b"#" and previous in b" \t\n;|&(":
                state = LINE
        elif state == SINGLE and b == b"'":
            state = CODE
        elif state == DOUBLE and b == b'"':
            state = CODE
        previous = b
    states[len(data)] = state
    return states


def _spaces(data: bytes, start: int, states: Optional[List[int]] = None) -> List[Tuple[int, int, bool]]:
    """Every space, raw or `%20`, in code: (at, length, encoded)."""
    out = []
    for at, width, b in _units(data, start):
        if b == b" " and (states is None or states[at] == CODE):
            out.append((at, width, width == 3))
    return out


def _in_tag(data: bytes, at: int) -> bool:
    """Whether `at` is inside a tag and outside a quoted attribute value."""
    open_at = data.rfind(b"<", 0, at)
    if open_at < 0 or data.rfind(b">", 0, at) > open_at:
        return False
    inside = data[open_at:at]
    return inside.count(b'"') % 2 == 0 and inside.count(b"'") % 2 == 0


def _is_xml(data: bytes) -> bool:
    """Whether markup is XML, whose names are case-sensitive and which
    allows no form feed: a declaration, a namespace, or an SVG or XML
    media type."""
    lowered = data.lower()
    return any(marker in lowered for marker in (b"<?xml", b"<!doctype", b"<!entity", b"xmlns", b"<xi:", b"+xml"))


def _is_windows(data: bytes) -> bool:
    return _WINDOWS.search(data) is not None


def _path_slash(data: bytes, at: int) -> bool:
    """Whether the slash at `at` separates path segments, where an empty
    or `.` segment after it names the same file.

    Not a slash of a comment, a tag (`</a>`, `<br/>`, `<svg/onload>`), a
    template tag (`{{/each}}`), a URL scheme or drive (`http://`, `c:/`),
    or a markup declaration such as a DOCTYPE public identifier.
    """
    before, after = data[at - 1:at], data[at + 1:at + 2]
    if before in (b"*", b"<", b"{", b"%", b":") or after in (b"*", b">", b"/"):
        return False
    run = at
    while run > 0 and data[run - 1] == 0x2F:
        run -= 1
    if run > 0 and data[run - 1] == 0x3A:
        return False
    declaration = data.rfind(b"<!", 0, at)
    if declaration >= 0 and data.rfind(b">", 0, at) < declaration:
        return False
    if _in_tag(data, at):
        # Outside a quoted value, only a slash of an unquoted value.
        open_at = data.rfind(b"<", 0, at)
        word = re.split(rb"[\s]", data[open_at:at])[-1]
        return b"=" in word
    return True


def _near_redirection(data: bytes, at: int, length: int) -> bool:
    """Whether a space at `at` separates a redirection from its neighbors:
    after an operator, or before an operator or a file descriptor number
    that belongs to the next word."""
    return (at > 0 and data[at - 1] in b"<>&|") or _IO_NUMBER.match(data, at + length) is not None


def _in_spans(at: int, spans: List[Tuple[int, int]]) -> bool:
    return any(start <= at < end for start, end in spans)


def _in_escape(data: bytes, at: int) -> bool:
    """Whether `at` is inside a percent escape, after its `%`."""
    return any(data[j:j + 1] == b"%" for j in (at - 1, at - 2) if j >= 0)


def _encode_spaces(words: bytes, encoded: bool) -> bytes:
    return words.replace(b" ", b"%20") if encoded else words


# --------------------------------------------------------------------------
# Harmless words and parameters
# --------------------------------------------------------------------------

# The phrases of the sample that `rewrite()` is building. A search repeats
# the phrase that lowers the score most, so a sample often repeats one.
# `rewrite()` clears it for each sample; the generator runs one sample at a
# time in each process, so the list is not shared between threads.
_phrases: List[bytes] = []


def harmless_words(rng: random.Random) -> bytes:
    """A few words of ordinary text, free of markup, comments, and escapes.

    Within one call of `rewrite()`, a phrase that was already used comes
    back with probability 0.6.
    """
    if _phrases and rng.random() < 0.6:
        return rng.choice(_phrases)
    words = _fresh_words(rng)
    _phrases.append(words)
    return words


def _fresh_words(rng: random.Random) -> bytes:
    for _ in range(16):
        r = rng.random()
        if r < 0.5:
            words = benign.english_sentence(rng).split()
            start = rng.randrange(len(words)) if words else 0
            text = " ".join(words[start:start + rng.randint(1, 8)])
        elif r < 0.7:
            text = benign.title_line(rng).replace("&", "and")
        elif r < 0.85:
            text = benign.address(rng) if rng.random() < 0.5 else benign.name(rng)
        else:
            text = benign.date_time(rng)
        text = text.strip()
        data = text.encode("utf-8", "ignore")
        if (data and len(data) <= 64 and not any(c in b"<>{}$#%&*/\\'\"`;|\r\n" for c in data)
                and b"--" not in data and benign.benign_ok(data)):
            return data
    return b"thank you"


def harmless_parameters(rng: random.Random) -> bytes:
    """Ordinary query parameters, without a leading or trailing `&`."""
    return benign.query_string(rng, rng.randint(1, 4)).encode("utf-8", "ignore")


# --------------------------------------------------------------------------
# Rewrites
# --------------------------------------------------------------------------

Rewrite = Callable[[random.Random, bytes, int], Optional[bytes]]


def sql_keyword_case(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    states = _sql_states(data, start)
    letters = [at for m in _SQL_KEYWORD.finditer(data, start) if states[m.start()] == CODE
               for at in range(m.start(), m.end()) if data[at:at + 1].isalpha()]
    at = _choose(rng, letters)
    return None if at is None else _flip(data, at)


def sql_comment(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    states = _sql_states(data, start)
    spaces = _spaces(data, start, states)
    if spaces and rng.random() < 0.5:
        at, length, _ = rng.choice(spaces)
        return _splice(data, at, length, b"/**/")
    gaps = [at for at in range(max(start, 1), len(data))
            if states[at] == CODE and states[at - 1] == CODE
            and ((data[at - 1:at].isalnum() and data[at] in _SQL_PUNCTUATION)
                 or (data[at:at + 1].isalnum() and data[at - 1] in _SQL_PUNCTUATION + b"("))]
    at = _choose(rng, gaps)
    return None if at is None else _splice(data, at, 0, b"/**/")


def sql_whitespace(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    spaces = _spaces(data, start, _sql_states(data, start))
    if not spaces:
        return None
    at, length, encoded = rng.choice(spaces)
    return _splice(data, at, length, rng.choice(_ENCODED_SPACES if encoded else _RAW_SPACES))


def sql_comment_text(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    states = _sql_states(data, start)
    encoded = b"%20" in data or b"%27" in data.lower()
    words = harmless_words(rng)
    if states[len(data)] == LINE and rng.random() < 0.5:
        return data + _encode_spaces(b" " + words, encoded)
    spaces = _spaces(data, start, states)
    if not spaces:
        return None
    at, length, space_encoded = rng.choice(spaces)
    return _splice(data, at, length, b"/*" + _encode_spaces(words, space_encoded) + b"*/")


def shell_separator(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    if _is_windows(data):
        return None
    states = _shell_states(data, start)
    spaces = [(at, length, encoded) for at, length, encoded in _spaces(data, start, states)
              if not _near_redirection(data, at, length)
              and data[at + length:at + length + 1] != b"#"]
    if not spaces:
        return None
    at, length, encoded = rng.choice(spaces)
    return _splice(data, at, length, rng.choice((b"${IFS}", b"$IFS$9", b"%09" if encoded else b"\t")))


def shell_quote(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    if _is_windows(data):
        return None
    states = _shell_states(data, start)
    variables = [(m.start(), m.end()) for m in _SHELL_VARIABLE.finditer(data)]
    gaps = [at for at in range(max(start, 1), len(data))
            if data[at:at + 1].isalpha() and data[at - 1:at].isalpha() and states[at] == CODE
            and not _in_spans(at, variables) and not _in_escape(data, at)]
    at = _choose(rng, gaps)
    return None if at is None else _splice(data, at, 0, rng.choice((b"''", b'""', b"\\")))


def shell_comment_text(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    if _is_windows(data) or _shell_states(data, start)[len(data)] != CODE:
        return None
    return data + b" #" + harmless_words(rng)


def path_segment(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    slashes = [at for at in range(start, len(data)) if data[at] == 0x2F and _path_slash(data, at)]
    at = _choose(rng, slashes)
    if at is None:
        return None
    # A second slash at the start of a path would make `//host` of a URL
    # or the implementation-defined `//` of POSIX, and an empty segment
    # before `..` is the segment that URL resolution removes.
    leading = at == 0 or not (data[at - 1:at].isalnum() or data[at - 1:at] in b"._~-%")
    dots = data[at + 1:at + 3] == b".."
    return _splice(data, at + 1, 0, b"./" if leading or dots else rng.choice((b"./", b"/")))


def markup_case(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    if _is_xml(data):
        return None
    letters = [at for m in _MARKUP_NAME.finditer(data, start) for at in range(m.start(1), m.end(1))]
    letters += [at for m in _ATTRIBUTE_NAME.finditer(data, start) if _in_tag(data, m.start(1))
                for at in range(m.start(1), m.end(1)) if data[at:at + 1].isalpha()]
    at = _choose(rng, letters)
    return None if at is None else _flip(data, at)


def markup_separator(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    spaces = [(at, length, encoded) for at, length, encoded in _spaces(data, start)
              if _in_tag(data, at) and data[at + length:at + length + 1].isalpha()]
    if not spaces:
        return None
    at, length, encoded = rng.choice(spaces)
    choices = [b"%0a", b"%09", b"%0c"] if encoded else [b"\n", b"\t", b"\x0c"]
    if _is_xml(data):
        choices = choices[:2]
    elif re.search(rb"(?:<[A-Za-z][A-Za-z0-9]*|[\"'])$", data[:at]):
        # A slash separates names only after the tag name or a quoted
        # value; after an unquoted value it would become part of it.
        choices.append(b"/")
    return _splice(data, at, length, rng.choice(choices))


def template_space(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    # No space inside `${...}` lookups, whose prefix is not trimmed, or next
    # to a whitespace-control or nested delimiter, or before the sigil of a
    # Handlebars or Mustache tag such as `{{/each}}`, `{{~x}}`, or `{{!c}}`.
    gaps = [m.end() for m in _TEMPLATE_OPEN.finditer(data, start)
            if data[m.end():m.end() + 1] not in (b"-", b"+", b"{", b"%", b"#", b"/", b"~", b"!", b">", b"^",
                                                 b"&", b"=", b"")]
    gaps += [m.start() for m in _TEMPLATE_CLOSE.finditer(data, start)
             if m.start() > 0 and data[m.start() - 1:m.start()] not in (b"-", b"+", b"}", b"{", b"%", b"~")]
    at = _choose(rng, gaps)
    return None if at is None else _splice(data, at, 0, b" ")


def line_end(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    ends = [m for m in _CRLF.finditer(data, start)]
    if not ends:
        return None
    match = rng.choice(ends)
    return _splice(data, match.start(), (match.end() - match.start()) // 2, b"")


def text(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    """Words before a payload that opens with markup or a delimiter, or
    after one that closes a tag or a template, where they are text."""
    if b"javascript:" in data.lower():
        return None
    words = harmless_words(rng)
    options = []
    if data[start:start + 1] in (b"<", b'"', b"'", b">", b"{", b"$", b"#"):
        options.append(_splice(data, start, 0, words + b" "))
    if data.endswith((b">", b"}")):
        options.append(data + b" " + words)
    return rng.choice(options) if options else None


def context(rng: random.Random, data: bytes, start: int) -> Optional[bytes]:
    """Ordinary parameters around the payload. A payload without a name
    gets one, so that it stays the value of a parameter."""
    parameters = harmless_parameters(rng)
    if rng.random() < 0.5:
        return data + b"&" + parameters
    if not _protected(data):
        data = rng.choice(benign.PARAM_NAMES).encode() + b"=" + data
    return parameters + b"&" + data


EQUIVALENCES = {
    M_SQL: (sql_keyword_case, sql_comment, sql_whitespace),
    M_MARKUP: (markup_case, markup_separator),
    M_PATH: (path_segment,),
    M_CMD: (shell_separator, shell_quote),
    M_TEMPLATE: (template_space,),
    M_HEADER: (line_end,),
}
DILUTIONS = {
    M_SQL: (sql_comment_text,),
    M_CMD: (shell_comment_text,),
    M_MARKUP: (text,),
    M_TEMPLATE: (text,),
}


# The rewrites that touch only spaces in code, empty path segments,
# template delimiters, or line ends, which keep a payload that is an attack
# in two categories at once an attack in both: `${IFS}` in place of the
# space of `cat /etc/passwd` still reads the file, and `/etc//passwd` is
# the same file. A case change could land in a path, and a comment, a
# quote, or a word could land inside a path or a string of the other
# category.
_COMBINABLE = (sql_whitespace, shell_separator, path_segment, template_space, line_end)


def rewrites_for(mask: int, dilute: bool = True) -> List[Rewrite]:
    """The rewrites that keep every injection category of `mask`.

    A payload of one category takes every rewrite of that category, and
    with `dilute` its harmless words too. A payload of several categories
    takes only the rewrites of those categories that are safe in
    combination.
    """
    bits = [bit for bit in EQUIVALENCES if mask & bit]
    if len(bits) == 1:
        out = list(EQUIVALENCES[bits[0]])
        if dilute:
            out += list(DILUTIONS.get(bits[0], ()))
        return out
    return [r for bit in bits for r in EQUIVALENCES[bit] if r in _COMBINABLE]


# How many rewrites of each kind one sample takes, drawn uniformly from
# these, and how often ordinary parameters surround it. The search composes
# dozens of rewrites, so a sample takes many as often as few.
SPELLING_STEPS = (0, 1, 1, 2, 3, 4, 6, 8, 12)
DILUTION_STEPS = (0, 0, 1, 1, 2, 3, 4, 6)
P_CONTEXT = 0.4


def rewrite(rng: random.Random, payload: bytes, mask: int) -> Tuple[bytes, int]:
    """Apply up to a dozen rewrites that keep the categories of `mask`.

    Returns the rewritten payload and its label. A payload of no injection
    category, or one that no rewrite fits, is returned unchanged. The
    malformed bit is added when the result holds a control character or
    invalid UTF-8, such as a vertical tab in place of a space, or breaks a
    percent escape that the payload did not break.
    """
    spellings = rewrites_for(mask, dilute=False)
    if not spellings:
        return payload, mask
    dilutions = [r for r in rewrites_for(mask) if r not in spellings]
    plan = [rng.choice(spellings) for _ in range(rng.choice(SPELLING_STEPS))]
    if dilutions:
        plan += [rng.choice(dilutions) for _ in range(rng.choice(DILUTION_STEPS))]
    rng.shuffle(plan)
    data = payload
    start = _protected(payload)
    _phrases.clear()
    for function in plan:
        out = function(rng, data, start)
        if out is not None and len(out) <= len(payload) + MAX_GROWTH:
            data = out
    if rng.random() < P_CONTEXT:
        for _ in range(rng.choice((1, 1, 2, 3))):
            out = context(rng, data, 0)
            if len(out) <= len(payload) + MAX_GROWTH:
                data = out
    if (benign.has_bad_control(data) or not _valid_utf8(data)
            or (benign.is_malformed(data) and not benign.is_malformed(payload))):
        mask |= M_MALFORMED
    return data, mask

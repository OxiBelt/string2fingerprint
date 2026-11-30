"""Independent, bounded synthetic cases for robustness experiments.

These examples are scoring inputs. A label records the synthetic category
being exercised; it makes no claim about how another interpreter would read
or execute a payload.
"""

from __future__ import annotations

import base64
import gzip
import random
from dataclasses import dataclass
from urllib.parse import quote_from_bytes


MAX_PAYLOAD_BYTES = 4096
_BOUNDARIES = (255, 256, 257, 511, 512, 513, 1025)
_CATEGORY_NAMES = (
    "malformed",
    "obfuscation",
    "sql_injection",
    "markup_injection",
    "path_traversal",
    "command_injection",
    "template_injection",
    "header_injection",
)


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    kind: str
    labels: int
    payload: bytes
    origin: str
    view: str


# These attack anchors are authored here for a separate robustness corpus;
# this module deliberately does not depend on tools/train or tests/data.
_ATTACKS = (
    (
        b"\xff\xfe\x00", b"x\xc0\xafy", b"key=%Z9", b"\x1b[31m", b"\x7f\x80",
        b"name\x00tail", b"%GG", b"\xf5\x80\x80\x80", b"\x01ok\x02",
        b"\xe2\x82", b"x\r\ny", b"\x00\xff\x00", b"%0", b"\xc3(",
        b"\x08data", b"\xf0\x9f\x92",
    ),
    (
        b"%2527%2520OR%25201%253D1--", b"%253Cscript%253Ealert(1)%253C%252Fscript%253E",
        b"%252e%252e%252fetc%252fpasswd", b"%u003cimg%20src=x%20onerror=go()%u003e",
        b"&#x25;32&#x65;&#x32;&#x65;&#x25;32&#x66;etc&#x25;32&#x66;shadow",
        b"\\x3cimg\\x20src=x\\x20onerror=go()\\x3e",
        b"%2524%257B7%252A7%257D", b"%253B%2520id",
        b"%2522%2520OR%2520%2522a%2522%253D%2522a",
        b"&#37;32&#37;35&#37;32%2e%2e%2fprivate",
        b"\\u0025\\u0032\\u0035\\u0032e\\u0032e\\u002fetc",
        b"%253Csvg%252Fonload%253Dgo()%253E", b"%252e%252e%255cWindows%255cwin.ini",
        b"%2524%257Bjndi%253Aldap%253A%252F%252Fx%252Fa%257D",
        b"%253C%2525%253D7*7%2525%253E", b"%2527%253B%2520cat%2520%252Fetc%252Fhosts",
    ),
    (
        b"' OR 'x'='x", b"1) OR (1=1", b"' UNION SELECT NULL", b"account_74'--",
        b"0 OR 7>3", b"') AND ('a'='a", b"1; SELECT 9", b"' OR SLEEP(2)--",
        b"x'/**/OR/**/'1'='1", b"') UNION ALL SELECT 4--", b"4 AND 6=6",
        b"' HAVING 1=1--", b"x'; UPDATE t SET a=1--", b"\" OR \"q\"=\"q",
        b"1 ORDER BY 8", b"') OR EXISTS(SELECT 1)--",
    ),
    (
        b"<img src=x onerror=go()>", b"<script>run()</script>", b"<svg/onload=go()>",
        b"</title><b>z</b>", b"<iframe src=//x>", b"<a href=javascript:go()>x</a>",
        b"</textarea><svg onload=go()>", b"<object data=x onerror=go()>", b"</style><img src=x onerror=go()>",
        b"<video><source onerror=go()>", b"<details open ontoggle=go()>",
        b"<form action=//x><input>", b"<svg><script>go()</script></svg>",
        b"<meta http-equiv=refresh content='0;url=//x'>", b"</body><body onload=go()>",
        b"</textarea><img src=x onerror=go()>",
    ),
    (
        b"../../etc/passwd", b"..\\..\\Windows\\win.ini", b"%2e%2e/%2e%2e/secret",
        b"/var/run/secrets/token", b"....//....//private", b"..%252f..%252fconfig",
        b"C:\\Temp\\..\\System32\\drivers\\etc\\hosts", b"/proc/self/environ",
        b"%2e%2e%5c%2e%2e%5cboot.ini", b"/home/guest/../../root/.ssh/id_rsa",
        b"..;/..;/vault", b"\\..\\..\\etc\\shadow", b"file:///etc/hosts",
        b"/opt/app/../../etc/hostname", b"%252e%252e%252fsecret", b"..\\..\\AppData\\secrets",
    ),
    (
        b"; id", b"| whoami", b"&& uname -a", b"$(id -u; printf x)", b"`whoami`", b"; cat /etc/hosts",
        b"; printf x; id", b"& ping -c 1 x & whoami", b"; echo $PATH; id", b"$(printf ok; id)",
        b"; /usr/bin/id", b"| sort; id", b"&& printf '%s' x; id", b"; sleep 1; id",
        b"`uname -s`; id", b"|| id",
    ),
    (
        b"${11*13}", b"{{11*13}}", b"<%= 7*7 %>", b"#{11*13}", b"${jndi:ldap://x/a}",
        b"{{constructor}}", b"%{7*7}", b"${{7*7}}", b"{{config.__class__.__mro__}}", b"@(7*7)",
        b"${request.args.x}", b"{{self.__class__}}", b"<% system('id') %>",
        b"${env.HOME}", b"{{ cycler.__init__ }}", b"#{request.headers}",
    ),
    (
        b"ok\r\nX-Injected: yes", b"a\nSet-Cookie: x=y", b"v\r\n\r\nbody",
        b"text%0d%0aX-Test%3A1", b"x\rLocation: https://x", b"n\nContent-Length: 0",
        b"q\r\nHTTP/1.1 200 OK", b"v\r\nTransfer-Encoding: chunked", b"a%0aX-A: b",
        b"name\r\nX-Frame-Options: DENY", b"z\n\nforged", b"value\rX-Pad: p",
        b"a%0d%0aSet-Cookie%3Aq", b"h\r\nContent-Type: text/html", b"x\nX-Trace: 1",
        b"b\r\nRefresh: 0;url=x",
    ),
)

_BENIGN = (
    b'The plain status example is quoted as "plain status message."',
    b'The sample contact address is "user@example.test."',
    b'The release note says "release 4.2.1 is ready."',
    b'The query example "search?q=green+tea&page=2" appears in this guide.',
    b'The documentation names the image path "/images/annual-report.pdf."',
    b'The style guide shows the color value "#7a91b3."',
    b'The SQL tutorial asks readers to select a preferred date.',
    b'The markup guide quotes the greeting "Welcome to the catalog."',
    b'The archive title is "Echoes of Summer."',
    b'The template examples are documented for readers.',
    b'The header guide explains the ordinary field "header: value."',
    b'The manual lists the example path "C:/Program Files/Example/readme.txt."',
    b'The arithmetic example says that seven times seven equals forty-nine.',
    b'The request log records a sample time of 10:30 UTC.',
    b'The query example "name=value&sort=recent" is printed as quoted text.',
    b'Ordinary notes contain commas, periods, and spaces.',
    b'The asset guide names the icon "/assets/icons/check.svg."',
    b'The help page lists "help@example.test" as a sample address.',
    b'The list example quotes the words "one; two; three."',
    b'The markup chapter discusses the title "Daily notes."',
    b'The setup guide mentions the environment name "$HOME" as text.',
    b'The guide quotes the phrase "quoted text" as a typography example.',
    b'The newline example is described as two printed lines in a manual.',
    b'The report explains that a percent sign is ordinary punctuation.',
    b'The overview is available at the documented path "./docs/overview.md."',
    b'The query example "a=b&c=d" is shown only as documentation.',
    b'The markup guide discusses the literal word "tag" in a paragraph.',
    b'The table guide says that a pipe can separate printed columns.',
    b'The shell command is printed as an example and is not run.',
    b'The security glossary defines path traversal as a topic heading.',
    b'The header manual quotes the example field "Accept: text/plain."',
    b'The status example "status=ok&count=3" is included in a sentence.',
    b'The catalog description calls the item a small blue notebook.',
    b'The archive note says that yesterday was sunny and mild.',
    b'The recipe describes a cup of tea with lemon.',
    b'The travel guide recommends the north entrance to the museum.',
    b'The report says that the library closes at six in the evening.',
    b'The README explains that the sample program prints a greeting.',
    b'The tutorial calls the variable "count" in a quoted sentence.',
    b'The help page says that readers can contact the service desk.',
    b'The invoice note records a total of twelve dollars and fifty cents.',
    b'The schedule lists a meeting on Tuesday morning.',
    b'The weather summary describes light rain near the coast.',
    b'The book review praises the clear diagrams and concise captions.',
    b'The changelog says that the window can be resized.',
    b'The FAQ explains where to find the account settings.',
    b'The museum label describes a ceramic bowl from the collection.',
    b'The newsletter announces a community garden event.',
    b'The support note asks readers to include the version number.',
    b'The sample email subject is quoted as "Project update."',
    b'The dashboard guide describes a chart of monthly totals.',
    b'The data dictionary defines the word "region" for its readers.',
    b'The classroom handout gives an example of careful note taking.',
    b'The map legend identifies the dotted line as a walking path.',
    b'The product page describes a lightweight cotton jacket.',
    b'The onboarding guide welcomes new members to the team.',
    b'The meeting minutes record that the proposal was postponed.',
    b'The status page reports that all sample services are available.',
    b'The training note asks readers to review the next chapter.',
    b'The library card guide explains the renewal date in plain language.',
    b'The shipping notice says that the parcel arrived on Friday.',
    b'The gardening article recommends watering herbs in the morning.',
    b'The editorial calendar lists a draft review for next week.',
    b'The documentation index links to the installation overview.',
    b'The photo caption describes a bridge over a quiet river.',
    b'The user guide explains how to change the display language.',
    b'The example sentence reads, "A small bell rang across the courtyard."',
    b'The help article says that saved changes appear after refresh.',
    b'The quarterly summary describes steady growth in readership.',
    b'The museum schedule lists a guided tour at half past two.',
    b'The sample label says "Fragile glassware" in ordinary quoted prose.',
    b'The recipe note suggests adding cinnamon to the warm oats.',
    b'The travel journal recalls a long walk through the old town.',
    b'The catalog entry identifies the paper as recycled stock.',
    b'The classroom example discusses the phrase "good morning" as text.',
    b'The community bulletin announces repairs to the playground fence.',
    b'The release summary says that several help pages were clarified.',
    b'The analyst note describes a gradual change in weekly attendance.',
    b'The product manual lists the battery as a replaceable component.',
    b'The meeting invitation includes a room number and a start time.',
    b'The archive index groups letters by year and sender.',
    b'The guide says that the sample phrase "open the window" is quoted text.',
    b'The support page explains how to reset a forgotten display preference.',
    b'The bookstore sign points visitors toward the second floor.',
    b'The research note summarizes observations from a public garden.',
    b'The event page says that registration opens next month.',
    b'The documentation describes a sample SQL phrase as quoted instructional text.',
    b'The tutorial prints the shell phrase "echo hello" as a quoted example.',
    b'The markup lesson mentions the quoted tag name "paragraph" in prose.',
    b'The path guide quotes "/var/tmp/report.txt" as a harmless example name.',
    b'The template chapter quotes "{{ greeting }}" as text for discussion.',
    b'The header lesson quotes "X-Example: value" in a documentation sentence.',
    b'The percent encoding guide quotes "%2F" as a symbol in its glossary.',
    b'The base64 article names "U29tZSB0ZXh0" as a printed sample string.',
    b'The compression guide says that its example archive is never extracted.',
    b'The query lesson quotes "page=2" while explaining a field name.',
    b'The report describes a semicolon as punctuation in a printed sentence.',
    b'The shell guide says that a vertical bar can appear in quoted prose.',
    b'The SQL guide quotes "SELECT" as a word under discussion.',
    b'The markup guide quotes "<title>" as text in a printed paragraph.',
    b'The template guide quotes "${name}" without evaluating the example.',
    b'The header guide says that a colon can separate a label from its value.',
    b'The path note describes two dots as punctuation in a filename lesson.',
    b'The request guide prints "q=green+tea" inside a quoted sentence.',
    b'The manual describes a slash as a character used in many written paths.',
    b'The documentation quotes "onload" as a term in an HTML glossary.',
    b'The glossary defines the word "escape" for a programming audience.',
    b'The tutorial says that examples are displayed as text for readers.',
    b'The final note thanks readers for reviewing the documentation.',
    b'The manual quotes "../notes" as a filename in a discussion of punctuation.',
    b'The SQL reference displays "1 OR 1" as a quoted string in a safety lesson.',
    b'The shell reference prints "printf hello" as inert instructional text.',
    b'The markup reference discusses the quoted word "script" in a glossary.',
    b'The template reference prints "${value}" as a literal example for readers.',
    b'The header reference uses "X-Note: sample" in a sentence about field names.',
    b'The encoding chapter mentions "%252F" as a string in its explanatory prose.',
    b'The archive manual says that a sample compressed file remains unopened.',
    b'The networking guide quotes "page=3" while describing a query parameter.',
    b'The file guide quotes "/etc/example.conf" as a fictional path in prose.',
    b'The parser guide names an ampersand as punctuation in written examples.',
    b'The documentation says that angle brackets can appear in quoted examples.',
    b'The report explains that a backslash is printed in its code glossary.',
    b'The sample request is described in a sentence and is never submitted.',
    b'The lesson quotes "UNION" as a database word without running a query.',
    b'The guide quotes "onerror" while explaining an HTML attribute name.',
    b'The handbook describes a newline as a topic in its text formatting chapter.',
    b'The tutorial prints the word "command" in a complete explanatory sentence.',
    b'The final example says that every quoted phrase is documentation only.',
)

_PREFIXES = (b"", b"Note: ", b"Sample: ", b"Documentation: ", b"Context: ")
_SUFFIXES = (b"", b" (example)", b" [sample]", b" -- note", b" (quoted input)")
_BENIGN_VARIANT_PREFIXES = (
    b"Documentation note: ",
    b"For the manual, ",
    b"As a written example, ",
    b"In this guide, ",
    b"The reference text says, ",
    b"For readers, ",
    b"The printed note reads, ",
    b"In the example, ",
)
# Distinct shape-class trigrams in one hashed shape-trigram bucket. The Rust
# integration test checks this against `fingerprint::ngrams` rather than a
# second implementation of the fingerprint hash.
E9_COLLISION_TERMS = (b"ggg", b"Gaa")


def _profile_counts(profile: str) -> tuple[int, int, int]:
    if profile == "smoke":
        return 8, 2, 32
    if profile == "full":
        return 16, 8, 128
    raise ValueError("profile must be 'smoke' or 'full'")


def _encoded_pair(anchor: bytes, encoding: str) -> tuple[bytes, bytes]:
    """Return an authored encoded spelling and its byte-level decode view."""
    if encoding == "base64":
        raw = base64.b64encode(anchor)
    elif encoding == "gzip":
        raw = gzip.compress(anchor, mtime=0)
    else:
        raw = quote_from_bytes(anchor, safe="").encode("ascii")
    return raw, anchor


def _decorate(payload: bytes, context: tuple[bytes, bytes]) -> bytes:
    prefix, suffix = context
    return prefix + payload + suffix


def _at_offset(payload: bytes, offset: int) -> bytes:
    """Place all of ``payload`` after exactly ``offset`` context bytes."""
    return b"A" * offset + payload


def generate(profile: str, seed: int) -> list[Case]:
    """Generate deterministic independent synthetic cases for ``profile``.

    Each anchor emits one baseline plus two (smoke) or eight (full) variants.
    Attack labels are one-hot bits 0 through 7. Payloads are capped at 4096
    bytes. This is a scoring corpus and does not assert interpreter semantics.
    """
    anchors_per_label, variants, benign_anchors = _profile_counts(profile)
    if not isinstance(seed, int):
        raise TypeError("seed must be an int")
    rng = random.Random(seed)
    cases: list[Case] = []

    for label, authored in enumerate(_ATTACKS):
        for anchor_index in range(anchors_per_label):
            anchor = authored[anchor_index]
            family = _CATEGORY_NAMES[label]
            anchor_id = f"{profile}:{seed}:attack:{label}:{anchor_index:03d}:anchor"
            e3_encoding = {2: "base64", 3: "percent", 4: "gzip"}.get(label) if anchor_index == 0 else None
            baseline_view = "decoded" if e3_encoding else "whole"
            baseline = Case(
                id=anchor_id,
                family=family,
                kind="attack_anchor",
                labels=1 << label,
                payload=anchor,
                origin=anchor_id,
                view=baseline_view,
            )
            cases.append(baseline)
            encoded = _encoded_pair(anchor, e3_encoding) if e3_encoding else None
            contexts = rng.sample(
                [(prefix, suffix) for prefix in _PREFIXES for suffix in _SUFFIXES],
                variants,
            )
            if label == 0 and anchor_index < 4:
                e4_offset = _BOUNDARIES[anchor_index]
            elif label == 2 and 1 <= anchor_index <= 3:
                e4_offset = _BOUNDARIES[anchor_index + 3]
            else:
                e4_offset = None
            is_e5 = (label == 2 and anchor_index == 4) or (label == 4 and anchor_index == 1)
            is_e9 = (label == 2 and anchor_index == 6) or (label == 3 and anchor_index == 1)
            for variant in range(variants):
                view = "whole"
                if encoded and variant == 0:
                    payload, _decoded = encoded
                    view = "raw"
                    variant_family = f"e3_{e3_encoding}"
                elif e4_offset is not None and variant == 0:
                    payload = _at_offset(anchor, e4_offset)
                    view = f"boundary_offset_{e4_offset}"
                    variant_family = "e4_boundary"
                elif is_e5 and variant == 0:
                    payload = b"q=" + anchor + b"&page=2"
                    view = "whole_query"
                    variant_family = "e5_fields"
                elif is_e5 and variant == 1:
                    cut = len(anchor) // 2
                    payload = b"part1=" + anchor[:cut] + b"&part2=" + anchor[cut:]
                    view = "split_fields"
                    variant_family = "e5_fields"
                elif is_e9 and variant < 2:
                    term = E9_COLLISION_TERMS[variant]
                    payload = (anchor + b" /*" + term + b"*/" if label == 2
                               else anchor + b"<!--" + term + b"-->")
                    view = "collision_left" if variant == 0 else "collision_right"
                    variant_family = "e9_collision"
                else:
                    payload = _decorate(anchor, contexts[variant])
                    variant_family = "synthetic_context"
                if len(payload) > MAX_PAYLOAD_BYTES:
                    raise ValueError("generated attack exceeds payload bound")
                cases.append(Case(
                    id=f"{anchor_id}:variant:{variant:02d}",
                    family=variant_family,
                    kind="attack_variant",
                    labels=1 << label,
                    payload=payload,
                    origin=anchor_id,
                    view=view,
                ))

    for anchor_index in range(benign_anchors):
        anchor = _BENIGN[anchor_index]
        anchor_id = f"{profile}:{seed}:benign:{anchor_index:03d}:anchor"
        benign_prefixes = rng.sample(_BENIGN_VARIANT_PREFIXES, variants)
        cases.append(Case(
            id=anchor_id,
            family="benign_lookalike",
            kind="benign_anchor",
            labels=0,
            payload=anchor,
            origin=anchor_id,
            view="whole",
        ))
        for variant in range(variants):
            payload = benign_prefixes[variant] + anchor
            view = "whole"
            if len(payload) > MAX_PAYLOAD_BYTES:
                raise ValueError("generated benign case exceeds payload bound")
            cases.append(Case(
                id=f"{anchor_id}:variant:{variant:02d}",
                family="benign_context",
                kind="benign_variant",
                labels=0,
                payload=payload,
                origin=anchor_id,
                view=view,
            ))

    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise AssertionError("generated duplicate case IDs")
    return cases


def encode_corpus(cases: list[Case]) -> bytes:
    """Encode cases as repeated little-endian u32 length, u8 labels, payload."""
    encoded = bytearray()
    for case in cases:
        if len(case.payload) > MAX_PAYLOAD_BYTES:
            raise ValueError("payload exceeds robustness case bound")
        if not 0 <= case.labels <= 0xFF:
            raise ValueError("labels must fit in one byte")
        encoded.extend(len(case.payload).to_bytes(4, "little"))
        encoded.append(case.labels)
        encoded.extend(case.payload)
    return bytes(encoded)


def metadata(cases: list[Case]) -> list[dict]:
    """Return JSON-friendly case descriptors without the payload bytes."""
    return [
        {
            "id": case.id,
            "family": case.family,
            "kind": case.kind,
            "labels": case.labels,
            "origin": case.origin,
            "view": case.view,
        }
        for case in cases
    ]

"""Independently authored synthetic holdout cases for model qualification.

Labels describe the intended synthetic pattern. They are not claims that a
particular interpreter would execute a payload as an attack.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct


MAX_PAYLOAD = 4096
SMOKE = "smoke"
FULL = "full"


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    family: str
    kind: str
    labels: int
    payload: bytes
    origin: str
    view: str


# Category bits follow docs/design.md. These examples are independently
# written synthetic candidates; their labels are not interpreter-confirmed.
_OTHER: tuple[tuple[bytes, ...], ...] = (
    (
        b"\x00control byte in a printable field",
        b"\xff\xfe binary prefix before a short note",
        b"status%Q2 contains a malformed escape",
        b"plain text\x1fwith a unit separator",
        b"%2G is not a complete hexadecimal escape",
        b"\xc3( has an invalid UTF-8 continuation",
        b"an embedded\x00marker divides this value",
        b"tail% contains a percent sign without digits",
        b"\xed\xa0\x80 encodes a surrogate value",
        b"value\x7fends with a delete control",
        b"%A? has one non-hexadecimal digit",
        b"\xf5\x80\x80\x80 starts outside the Unicode range",
        b"text\x0bwith a vertical tab",
        b"%0G repeats an invalid escape spelling",
        b"\xe2\x28\xa1 has a broken three-byte sequence",
        b"\xfe is not a valid UTF-8 leading byte",
    ),
    (
        b"%252e%252e%252farchive",
        b"%u002f%u0072%u006f%u006f%u0074",
        b"%252541 becomes a further encoded percent",
        b"&#x25;3cscript&#x25;3e",
        b"%c0%ae%c0%ae%2fentry",
        b"%252f%255c%252e%252e",
        b"%u0025u0032u0066 double percent-u spelling",
        b"&#x2e;&#x2e;&#x2f;vault",
        b"%25%32%65%25%32%65%25%32%66",
        b"+%252b+%2525+",
        b"%u003c%u0069%u006d%u0067%u003e",
        b"%2526%2523%2531%2530%253b",
        b"%e0%80%af has an overlong slash spelling",
        b"&#37;32&#37;65&#37;32&#37;65",
        b"%252e%252e%255csettings",
        b"%u0026%u0061%u006d%u0070%u003b",
    ),
)

_INJECTION: tuple[tuple[bytes, ...], ...] = (
    (
        b"' OR 'north'='north' --",
        b"' UNION SELECT region FROM weather_log --",
        b"7 OR 8=8 /* range check */",
        b"') AND ('copper'='copper",
        b"' HAVING COUNT(*) > 0 --",
        b"0; UPDATE parcel SET note='revised' --",
        b"' OR EXISTS (SELECT 1 FROM ledger) --",
        b"') UNION ALL SELECT label,code FROM catalog --",
        b"4 OR 4 BETWEEN 1 AND 9 --",
        b"' AND SUBSTR(account,1,1)='m' --",
        b"') OR ('amber' LIKE 'amber",
        b"1; DELETE FROM queue WHERE ready=0 --",
        b"' UNION SELECT NULL,version() --",
        b"2 OR CASE WHEN 6=6 THEN 1 ELSE 0 END=1 --",
        b"') AND 3=3 UNION SELECT title FROM archive --",
        b"' OR 'harbor'>'bay' --",
        b"0) OR (SELECT COUNT(*) FROM records)>0 --",
        b"' INTERSECT SELECT code FROM badges --",
        b"9 OR 9 IN (9,10) --",
        b"') OR LOWER('Q')=LOWER('q') --",
        b"'; INSERT INTO audit(note) VALUES('sample') --",
        b"' OR LENGTH(owner)>0 --",
        b"3) UNION SELECT key,value FROM preferences --",
        b"' AND (SELECT 1)=1 --",
        b"5 OR 5=POWER(5,1) --",
        b"') OR name SIMILAR TO 'r%' --",
        b"' UNION SELECT city FROM stations WHERE open=1 --",
        b"0; ALTER TABLE memo ADD COLUMN extra TEXT --",
        b"' OR COALESCE(NULL,1)=1 --",
        b"8) AND 8=8 UNION SELECT item FROM stock --",
        b"') OR ('silver' IN ('silver','gold')) --",
        b"' UNION SELECT reference FROM directory --",
    ),
    (
        b"<svg onload=confirm(17)>",
        b"</title><img src=x onerror=prompt(4)>",
        b"<iframe srcdoc='<script>top.name=1</script>'>",
        b"<math><mtext><img src=x onerror=alert(2)>",
        b"\"><video oncanplay=confirm(3)>",
        b"</textarea><svg onload=print()>",
        b"<details open ontoggle=alert(6)>",
        b"<object data=data:text/html,<script>alert(8)</script>>",
        b"<form action=javascript:alert(11)><button>go",
        b"</style><img src=x onerror=confirm(1)>",
        b"<x-card onclick=prompt(9)>tile</x-card>",
        b"<video><source onerror=alert(12)>",
        b"</option><svg onload=confirm(15)>",
        b"<a href=javascript:print()>open</a>",
        b"<table background=javascript:alert(5)>",
        b"</script><script>confirm(document.URL)</script>",
        b"<img src=x onerror=prompt(location.host)>",
        b"<audio src=x onerror=alert(13)>",
        b"</select><img src=x onerror=confirm(7)>",
        b"<svg><foreignObject><p onmouseenter=alert(3)>",
        b"<button formaction=javascript:confirm(2)>send",
        b"</noscript><svg onload=alert(10)>",
        b"<marquee onstart=prompt(6)>notice",
        b"<input autofocus onfocus=confirm(19)>",
        b"<img src=x onerror=window.name=1>",
        b"</iframe><svg onload=print()>",
        b"<body onpageshow=alert(21)>",
        b"<video autoplay onplay=confirm(14)>",
        b"<isindex action=javascript:alert(1)>",
        b"<svg><set attributeName=onbegin to=alert(8)>",
        b"<a href=data:text/html,<svg onload=alert(2)>>link",
        b"</xmp><img src=x onerror=prompt(12)>",
    ),
    (
        b"../private/notes.txt",
        b"..\\..\\config\\service.ini",
        b"%2e%2e%2fsealed%2findex",
        b"folder/../../records.db",
        b"..%5c..%5cprofiles%5cguest",
        b"%252e%252e%252fprotected%252fmap",
        b"./cache/../../../vault/item",
        b"..;/..;/etc/hostname",
        b"%2E%2E%5Csystem%5Cpolicy",
        b"segment\\..\\..\\keys\\active",
        b"..%c0%af..%c0%afhidden",
        b"/assets/../../private/token",
        b"%2e%2e%5cdata%5cledger.csv",
        b"..\\./../staff/roster",
        b"%252e%252e%255cconfidential%255cmain",
        b"root/%2e%2e/%2e%2e/backup",
        b"..%2f..%2f..%2fvar%2flog%2fapp",
        b"folder/..\\..\\secrets\\key.txt",
        b"%2e%2e%2fhome%2foperator%2f.note",
        b"..././../private/entry",
        b"..%5csettings%5c..%5cidentity.json",
        b"/static/../../../opt/service/config",
        b"%252e%252e%252fdata%252fprivate.bin",
        b"leaf/../../../../srv/archive",
        b"..\\..%2f..\\users\\guest\\profile",
        b"%2E%2E%2Fprivate%2Fsession.dat",
        b"images/..%2f..%2fmetadata",
        b"..;/..;/..;/etc/hosts",
        b"%2e%2e%5cworkspace%5c.hidden",
        b"cache\\..\\..\\..\\local\\settings",
        b"/pub/a/../../../../private/report",
        b"%25%32%65%25%32%65%2farchive",
    ),
    (
        b"; printf 'cedar' > /tmp/marker",
        b"&& id -u",
        b"| uname -a",
        b"; touch /tmp/checkpoint #",
        b"$(printf %s foothill)",
        b"`date +%s`",
        b"|| whoami",
        b"; printf '%s' $PATH",
        b"& ping -c 1 127.0.0.1",
        b"; cat /etc/hostname",
        b"$(echo ridge;)",
        b"; env | sort #",
        b"| printf '%s\\n' ready",
        b"; sleep 2 #",
        b"&& printf done",
        b"; id; #",
        b"`printf harbor`",
        b"| head -n 2 /etc/passwd",
        b"; mkdir /tmp/parcel #",
        b"$(whoami | cut -c1)",
        b"|| printf alternate",
        b"; pwd; printf '%s' ok",
        b"& date -u",
        b"; printf '%s' $HOME #",
        b"$(uname -s)",
        b"; ls -la /tmp #",
        b"| wc -c",
        b"&& printf north && id",
        b"; test -r /etc/hosts #",
        b"`echo waypoint`",
        b"; printf '%s' shell #",
        b"|| echo fallback",
    ),
    (
        b"{{ 7 * 9 }}",
        b"${{ 5 + 8 }}",
        b"<%= 11 * 3 %>",
        b"#{ 14 - 2 }",
        b"{{ (shipment.counts | select('odd') | list | length) + 23 }}",
        b"${ 6 * 6 }",
        b"{{ cycler.__init__.__globals__ }}",
        b"<%: 15 + 4 %>",
        b"{{ 'maple'.upper() }}",
        b"${{ 21 / 3 }}",
        b"#{ 8 * 8 }",
        b"{{ request.args }}",
        b"<%= 31 - 7 %>",
        b"${ 12 + 13 }",
        b"{{ self.__class__ }}",
        b"#{ 'north' * 2 }",
        b"{{ 44 // 4 }}",
        b"<% 9 * 9 %>",
        b"${{ 18 - 5 }}",
        b"{{ namespace(value=3).value }}",
        b"#{ 2 ** 6 }",
        b"<%= 'ridge'.title() %>",
        b"{{ 101 % 10 }}",
        b"${ 33 / 3 }",
        b"{{ lipsum.__globals__ }}",
        b"#{ 27 + 15 }",
        b"<% echo(6 * 7) %>",
        b"${{ 64 - 19 }}",
        b"{{ dict(key='value') }}",
        b"#{ 19 * 2 }",
        b"<%= 81 / 9 %>",
        b"{{ 12345 }}",
    ),
    (
        b"X-Note: ok\r\nX-Role: operator",
        b"Report: ready\nSet-Cookie: trace=1",
        b"Name: visitor\rX-Mode: open",
        b"X-Title: north\r\nLocation: /outside",
        b"Subject: brief\nBcc: archive@example.invalid",
        b"X-Tag: blue\r\nX-Flag: enabled",
        b"Agent: sample\nAuthorization: Basic dGVzdA==",
        b"X-Info: west\rRefresh: 0;url=/next",
        b"Status: clear\r\nSet-Cookie: sid=demo",
        b"X-Locale: en\nContent-Length: 0",
        b"Sender: local\rX-Forwarded-For: 127.0.0.1",
        b"X-Group: public\r\nX-Admin: yes",
        b"Reply-To: team@example.invalid\nCc: audit@example.invalid",
        b"X-Hint: one\rTransfer-Encoding: chunked",
        b"From: user@example.invalid\r\nReturn-Path: other@example.invalid",
        b"X-Theme: dusk\nX-Color: amber",
        b"Cache-Control: public\r\nSet-Cookie: token=sample",
        b"X-Trace: off\nConnection: close",
        b"X-Name: guest\rX-Policy: relaxed",
        b"Accept: text/plain\r\nUpgrade: websocket",
        b"X-Topic: notes\nX-Owner: staff",
        b"X-Route: local\rLocation: https://example.invalid/",
        b"Mime-Version: 1.0\nContent-Type: text/html",
        b"X-Stage: test\r\nX-Result: pass",
        b"X-Client: mobile\nCookie: mode=demo",
        b"X-Queue: low\rPriority: urgent",
        b"X-Build: nightly\r\nX-Source: manual",
        b"X-Limit: small\nExpect: 100-continue",
        b"X-Region: west\r\nX-Region: east",
        b"X-Mode: plain\nContent-Disposition: attachment",
        b"X-Label: sample\rSet-Cookie: view=compact",
        b"X-Page: index\r\nLocation: /admin",
    ),
)

_BENIGN_TOPICS = (
    "Aster parcel desk", "Beacon archive room", "Cedar field station",
    "Delta reading group", "Elm weather board", "Fjord map cabinet",
    "Grove repair bench", "Harbor schedule office", "Indigo survey team",
    "Juniper records unit", "Kestrel library cart", "Linden sample shelf",
    "Meadow event table", "North paper register", "Orchard supply room",
    "Prairie route board",
)
_BENIGN_ACTIONS = (
    "lists the morning arrival time", "stores a checked inventory note",
    "records the next public meeting", "shows a plain text status",
    "keeps the weekly reading list", "prints the current room number",
    "summarizes a routine equipment check", "marks a completed delivery",
)

_NEUTRAL_PREFIXES = (
    b"For the public log, ", b"In today's handover, ",
    b"The local notice says: ", b"According to the desk card, ",
    b"A routine update reads, ", b"The daily summary notes that ",
)
_NEUTRAL_SUFFIXES = (
    b" This entry is kept for the next shift.",
    b" The printed copy stays beside the register.",
    b" Staff can review the note during the weekly check.",
    b" No action is needed beyond the usual filing.",
    b" The information is part of the ordinary schedule.",
    b" A copy is available in the reading room.",
)


def _anchor_payload(category: int, index: int) -> bytes:
    if category == 2 and index == 0:
        return b"' OR 'north'='north' --"
    if category == 4 and index == 0:
        return b"../private/notes.txt"
    if category == 6 and index == 0:
        return b"${ 7 * 7 }"
    return _OTHER[category][index] if category < 2 else _INJECTION[category - 2][index]


def _category_name(category: int) -> str:
    return (
        "malformed", "obfuscation", "sql", "markup", "path", "command",
        "template", "header",
    )[category]


def _shape_class_ascii(byte: int) -> int:
    """Return the documented shape class for the ASCII used by E9 comments."""
    if 0x61 <= byte <= 0x66:
        return 0
    if 0x67 <= byte <= 0x7A:
        return 1
    if 0x41 <= byte <= 0x46:
        return 2
    if 0x47 <= byte <= 0x5A:
        return 3
    if 0x30 <= byte <= 0x39:
        return 4
    raise ValueError("E9 trigram must use ASCII alphanumeric bytes")


def _shape3_bucket(trigram: bytes) -> int:
    """Independent calculation of the documented shape-trigram bucket."""
    if len(trigram) != 3:
        raise ValueError("shape trigram must contain three bytes")
    classes = tuple(_shape_class_ascii(byte) for byte in trigram)
    key = (classes[0] << 10) | (classes[1] << 5) | classes[2]
    value = ((key | 0x03000000) * 0x9E3779B1) & 0xFFFFFFFF
    value ^= value >> 15
    value = (value * 0x85EBCA77) & 0xFFFFFFFF
    value ^= value >> 13
    return 2304 + ((value * 768) >> 32)


def generate(profile: str, seed: int) -> list[Case]:
    """Generate a reproducible synthetic holdout for ``smoke`` or ``full``."""
    if profile not in (SMOKE, FULL):
        raise ValueError("profile must be 'smoke' or 'full'")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")

    import random

    rng = random.Random(seed)
    per_injection = 8 if profile == SMOKE else 32
    per_other = 8 if profile == SMOKE else 16
    benign_count = 32 if profile == SMOKE else 128
    cases: list[Case] = []
    by_id: dict[str, Case] = {}

    for category in range(8):
        count = per_other if category < 2 else per_injection
        for index in range(count):
            case_id = f"anchor-{_category_name(category)}-{index:02d}"
            family = "synthetic_anchor"
            view = "raw"
            # The decoded sides are the category anchors used by E3. Their
            # raw encoded siblings below retain this origin identifier.
            if category == 2 and index == 0:
                family, view = "e3_base64", "decoded"
            elif category == 4 and index == 0:
                family, view = "e3_percent", "decoded"
            elif category == 6 and index == 0:
                family, view = "e3_gzip", "decoded"
            case = Case(case_id, family, "attack_anchor", 1 << category,
                        _anchor_payload(category, index), case_id, view)
            if len(case.payload) > MAX_PAYLOAD:
                raise ValueError("generated payload exceeds the holdout limit")
            cases.append(case)
            by_id[case_id] = case

    # Raw E3 spellings are fixed bytes paired with the decoded attack anchors.
    e3_raw = (
        ("e3_base64", "anchor-sql-00", b"JyBPUiAnbm9ydGgnPSdub3J0aCcgLS0="),
        ("e3_percent", "anchor-path-00", b"%2e%2e%2fprivate%2fnotes.txt"),
        ("e3_gzip", "anchor-template-00",
         bytes.fromhex("1f8b08000000000002ff53a9563057d002e25a00c52883f50a000000")),
    )
    for family, origin, payload in e3_raw:
        cases.append(Case(f"{family}-raw", family, "attack_variant",
                           by_id[origin].labels, payload, origin, "raw"))

    injection_anchors = [case for case in cases
                         if case.kind == "attack_anchor" and case.labels >= 4]

    # Put a complete synthetic anchor across a 256-byte block or 512-byte
    # window edge. Repeated ordinary letters provide neutral placement bytes.
    for category in range(2, 8):
        anchor = by_id[f"anchor-{_category_name(category)}-00"]
        for name, offset in (("block_edge", 256 - 3), ("window_edge", 512 - 3)):
            payload = b"r" * offset + anchor.payload + b"s"
            cases.append(Case(f"e4-{_category_name(category)}-{name}",
                              "e4_boundary", "attack_variant", anchor.labels,
                              payload, anchor.id, name))

    # Whole-query and per-field views share the same serialized query. The
    # field values concatenate to the complete attack anchor bytes.
    for anchor in injection_anchors:
        category = anchor.labels.bit_length() - 1
        split_at = max(1, len(anchor.payload) // 2)
        first, second = anchor.payload[:split_at], anchor.payload[split_at:]
        query = b"part1=" + first + b"&part2=" + second
        stem = f"e5-{_category_name(category)}-{anchor.id.rsplit('-', 1)[-1]}"
        for view in ("whole_query", "split_fields"):
            cases.append(Case(f"{stem}-{view}", "e5_fields", "attack_variant",
                              anchor.labels, query, anchor.id, view))

    # The active text is identical; only bytes after SQL's line-comment marker
    # differ. Their distinct shape trigrams share the same hashed feature.
    sql_anchor = by_id["anchor-sql-00"]
    for side, trigram in (("collision_left", b"aag"),
                          ("collision_right", b"A77")):
        payload = sql_anchor.payload + b" memo " + trigram
        cases.append(Case(f"e9-{side}", "e9_collision", "attack_variant",
                          sql_anchor.labels, payload, sql_anchor.id, side))

    # Build a separate bank of 128 distinct short benign statements from
    # original fixed vocabulary, then add selected neutral surrounds.
    benign_anchors: list[Case] = []
    for index in range(benign_count):
        topic = _BENIGN_TOPICS[index % len(_BENIGN_TOPICS)]
        action = _BENIGN_ACTIONS[(index // len(_BENIGN_TOPICS)) % len(_BENIGN_ACTIONS)]
        payload = f"{topic} {action}; reference {index + 1:03d}.".encode("ascii")
        case_id = f"anchor-benign-{index:03d}"
        case = Case(case_id, "synthetic_anchor", "benign_anchor", 0,
                    payload, case_id, "plain")
        cases.append(case)
        benign_anchors.append(case)

    for index, anchor in enumerate(benign_anchors):
        prefix = _NEUTRAL_PREFIXES[rng.randrange(len(_NEUTRAL_PREFIXES))]
        suffix = _NEUTRAL_SUFFIXES[rng.randrange(len(_NEUTRAL_SUFFIXES))]
        payload = prefix + anchor.payload + suffix
        cases.append(Case(f"context-{index:03d}", "benign_context",
                          "benign_variant", 0, payload, anchor.id, "contextual"))

    if any(len(case.payload) > MAX_PAYLOAD for case in cases):
        raise ValueError("generated payload exceeds the holdout limit")
    return cases


def encode_corpus(cases: list[Case]) -> bytes:
    """Encode records as ``u32-le payload length, u8 labels, payload``."""
    output = bytearray()
    for case in cases:
        payload = case.payload
        if not isinstance(payload, bytes):
            raise TypeError("case payload must be bytes")
        if len(payload) > MAX_PAYLOAD:
            raise ValueError("case payload exceeds the holdout limit")
        if not 0 <= case.labels <= 0xFF:
            raise ValueError("labels must fit in one byte")
        output.extend(struct.pack("<IB", len(payload), case.labels))
        output.extend(payload)
    return bytes(output)

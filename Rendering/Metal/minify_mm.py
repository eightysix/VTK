#!/usr/bin/env python3
"""Minify a C/C++/Objective-C++ (.mm) source while preserving its tokens.

Usage:
    minify_mm.py <input.mm> [output.mm]

If output is omitted, <input>.min.mm is written next to the input.

The minifier strips comments, collapses whitespace, and joins adjacent
statements onto single lines.  Preprocessor directives are kept on their own
lines and line splices are resolved first, exactly like the C++ translation
phases.  The output is verified against the input token stream before it is
written, so a failed rewrite never clobbers a file.
"""

import os
import re
import sys

RAW_STRING_RE = re.compile(
    r'(?:u8|u|U|L)?R"(?P<delim>[^\s()\\]{0,16})'
    r'\((?P<body>[\s\S]*?)\)(?P=delim)"'
)

STRING_RE = re.compile(
    r'(?:u8|u|U|L)?'
    r'(?:"(?:\\[\s\S]|[^"\\])*"|\'(?:\\[\s\S]|[^\'\\])*\')'
)

IDENT_RE = re.compile(r'[A-Za-z_]\w*')
NUMBER_RE = re.compile(r'\d[\w.]*|\.\d[\w.]*')

PUNCTUATORS = sorted(
    (
        '>>=', '<<=', '->*', '...', '<=>', '##', '::', '->', '++', '--',
        '<<', '>>', '<=', '>=', '==', '!=', '&&', '||', '+=', '-=', '*=',
        '/=', '%=', '&=', '|=', '^=', '.*', '<:', ':>', '<%', '%>', '%:',
        '%:%:',
    ),
    key=len,
    reverse=True,
)


def strip_comments(text):
    """Remove comments while preserving strings, line splices, and newlines."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]

        # Translation phase 2: splice backslash-newline out of the source.
        if c == '\\' and i + 1 < n and text[i + 1] in '\r\n':
            i += 2
            if text[i - 1] == '\r' and i < n and text[i] == '\n':
                i += 1
            continue

        if text.startswith('//', i):
            j = i + 2
            while j < n:
                if text[j] == '\\' and j + 1 < n and text[j + 1] in '\r\n':
                    j += 2
                    if text[j - 1] == '\r' and j < n and text[j] == '\n':
                        j += 1
                    continue
                if text[j] in '\r\n':
                    break
                j += 1
            i = j
            continue

        if text.startswith('/*', i):
            j = text.find('*/', i + 2)
            end = n if j < 0 else j + 2
            chunk = text[i:end]
            if '\n' in chunk:
                out.append('\n' * chunk.count('\n'))
            else:
                out.append(' ')
            i = end
            continue

        m = RAW_STRING_RE.match(text, i)
        if m:
            out.append(m.group(0))
            i = m.end()
            continue

        m = STRING_RE.match(text, i)
        if m:
            out.append(m.group(0))
            i = m.end()
            continue

        out.append(c)
        i += 1
    return ''.join(out)


def collapse_whitespace(s):
    out, i, in_str, quote, pending = [], 0, False, '', False
    while i < len(s):
        c = s[i]
        if in_str:
            out.append(c)
            if c == '\\' and i + 1 < len(s):
                out.append(s[i + 1])
                i += 2
                continue
            if c == quote:
                in_str = False
            i += 1
            continue
        if c in ('"', "'"):
            if pending and out:
                out.append(' ')
            pending = False
            in_str, quote = True, c
            out.append(c)
            i += 1
            continue
        if c.isspace():
            pending = True
            i += 1
            continue
        if pending and out:
            out.append(' ')
        pending = False
        out.append(c)
        i += 1
    return ''.join(out)


def minify(text):
    stripped = strip_comments(text)
    chunks, buf = [], []
    for line in stripped.split('\n'):
        s = collapse_whitespace(line).strip()
        if not s:
            continue
        if s.startswith('#'):
            if buf:
                chunks.append(' '.join(buf))
                buf = []
            chunks.append(s)
        else:
            buf.append(s)
    if buf:
        chunks.append(' '.join(buf))
    return '\n'.join(chunks) + '\n'


def tokenize(text):
    """Yield C/C++/Objective-C preprocessing tokens, skipping comments."""
    tokens = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]

        if c.isspace():
            i += 1
            continue

        if c == '\\' and i + 1 < n and text[i + 1] in '\r\n':
            i += 2
            if text[i - 1] == '\r' and i < n and text[i] == '\n':
                i += 1
            continue

        if text.startswith('//', i):
            j = text.find('\n', i + 2)
            i = n if j < 0 else j
            continue

        if text.startswith('/*', i):
            j = text.find('*/', i + 2)
            i = n if j < 0 else j + 2
            continue

        m = RAW_STRING_RE.match(text, i)
        if m:
            tokens.append(m.group(0))
            i = m.end()
            continue

        m = STRING_RE.match(text, i)
        if m:
            tokens.append(m.group(0))
            i = m.end()
            continue

        m = IDENT_RE.match(text, i)
        if m:
            tokens.append(m.group(0))
            i = m.end()
            continue

        m = NUMBER_RE.match(text, i)
        if m:
            tokens.append(m.group(0))
            i = m.end()
            continue

        for p in PUNCTUATORS:
            if text.startswith(p, i):
                tokens.append(p)
                i += len(p)
                break
        else:
            tokens.append(c)
            i += 1
    return tokens


def verify(original, minified):
    a = tokenize(original)
    b = tokenize(minified)
    if a == b:
        return True
    for k in range(min(len(a), len(b))):
        if a[k] != b[k]:
            print(
                'token mismatch at %d: %r != %r' % (k, a[k], b[k]),
                file=sys.stderr,
            )
            break
    print('token mismatch (%d vs %d tokens)' % (len(a), len(b)), file=sys.stderr)
    return False


def main(argv):
    if len(argv) < 2 or len(argv) > 3:
        print((__doc__ or '').strip(), file=sys.stderr)
        return 2
    src = argv[1]
    if len(argv) == 3:
        dst = argv[2]
    else:
        base, ext = os.path.splitext(src)
        dst = base + '.min' + (ext or '.mm')
    with open(src, 'r') as f:
        text = f.read()
    minified = minify(text)
    if not verify(text, minified):
        return 1
    with open(dst, 'w') as f:
        f.write(minified)
    print(
        '%s: %d loc -> %s: %d loc, %d bytes'
        % (src, len(text.splitlines()), dst, minified.count('\n'), len(minified))
    )
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))

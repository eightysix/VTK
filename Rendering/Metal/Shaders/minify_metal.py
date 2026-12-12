#!/usr/bin/env python3
"""Minify a Metal shader while preserving its token stream.

Usage:
    minify_metal.py <input.metal> [output.metal]

If output is omitted, <input>.min.metal is written next to the input.
"""

import os
import re
import sys

TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|'
    r'[A-Za-z_]\w*|\d[\w.]*|##|<<|>>|<=|>=|==|!=|&&|\|\||\+\+|--|->|[^\s]'
)


def strip_comments(text):
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.S)
    lines = []
    for line in text.split('\n'):
        res, i, in_str, quote = [], 0, False, ''
        while i < len(line):
            c = line[i]
            if in_str:
                res.append(c)
                if c == '\\' and i + 1 < len(line):
                    res.append(line[i + 1])
                    i += 2
                    continue
                if c == quote:
                    in_str = False
                i += 1
                continue
            if c in ('"', "'"):
                in_str, quote = True, c
                res.append(c)
                i += 1
                continue
            if c == '/' and i + 1 < len(line) and line[i + 1] == '/':
                break
            res.append(c)
            i += 1
        lines.append(''.join(res))
    return lines


def join_continuations(lines):
    logical = []
    i = 0
    while i < len(lines):
        buf = lines[i]
        while buf.rstrip().endswith('\\'):
            buf = buf.rstrip()[:-1]
            i += 1
            if i >= len(lines):
                break
            buf = buf + ' ' + lines[i]
        logical.append(buf)
        i += 1
    return logical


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
    lines = strip_comments(text)
    logical = join_continuations(lines)
    chunks, buf = [], []
    for line in logical:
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
    return '\n'.join(chunks) + '\n', lines


def verify(lines, minified):
    orig = '\n'.join(lines)
    orig = re.sub(r'\\[ \t]*\r?\n', ' ', orig)
    a = TOKEN_RE.findall(orig)
    b = TOKEN_RE.findall(minified)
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
    dst = argv[2] if len(argv) == 3 else os.path.splitext(src)[0] + '.min.metal'
    with open(src, 'r') as f:
        text = f.read()
    minified, lines = minify(text)
    if not verify(lines, minified):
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

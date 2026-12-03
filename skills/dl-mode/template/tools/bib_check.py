"""Check references.bib for duplicate entries and unverified drafts (rule 3).

Duplicates are entries that share a citation key, a DOI, an arXiv id, or a normalized title.
An entry preceded by a `% TODO: verify` line was drafted by the agent and still needs a human check.

    python tools/bib_check.py [references.bib] [--strict]

Exit code 1 on duplicates, or on unverified entries with --strict.
"""

import argparse
import re
import sys
from pathlib import Path

_ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", re.IGNORECASE)
_ARXIV = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:\s*)(\d{4}\.\d{4,5})", re.IGNORECASE)
_TODO = re.compile(r"%\s*TODO:\s*verify", re.IGNORECASE)


def _body_end(text: str, start: int) -> int:
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


def _fields(body: str) -> dict:
    fields = {}
    for m in re.finditer(r"(\w+)\s*=\s*", body):
        i = m.end()
        if i >= len(body):
            continue
        if body[i] == "{":
            j = _body_end(body, i)
            value = body[i + 1 : j - 1]
        elif body[i] == '"':
            j = body.find('"', i + 1)
            value = body[i + 1 : j]
        else:
            value = re.match(r"[^,}\s]*", body[i:]).group(0)
        fields.setdefault(m.group(1).lower(), value)
    return fields


def parse(text: str) -> list:
    entries = []
    for m in _ENTRY.finditer(text):
        kind = m.group(1).lower()
        if kind in ("comment", "string", "preamble"):
            continue
        end = _body_end(text, text.index("{", m.start()))
        previous_line = (text[: m.start()].rstrip().splitlines() or [""])[-1]
        entries.append({
            "key": m.group(2),
            "line": text.count("\n", 0, m.start()) + 1,
            "fields": _fields(text[m.end() : end]),
            "todo": bool(_TODO.search(previous_line)),
        })
    return entries


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower().replace("{", "").replace("}", ""))


def _ids(entry: dict) -> dict:
    f = entry["fields"]
    ids = {"key": entry["key"].lower()}
    if f.get("doi"):
        ids["doi"] = re.sub(r"^https?://(dx\.)?doi\.org/", "", f["doi"].strip().lower())
    eprint = re.fullmatch(r"(\d{4}\.\d{4,5})(v\d+)?", f.get("eprint", "").strip())
    found = _ARXIV.search(" ".join(f.get(k, "") for k in ("url", "journal", "note")))
    if eprint or found:
        ids["arxiv"] = (eprint or found).group(1)
    if f.get("title"):
        ids["title"] = _norm_title(f["title"])
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default="references.bib")
    parser.add_argument("--strict", action="store_true", help="fail on unverified entries too")
    args = parser.parse_args()
    path = Path(args.path)
    if not path.exists():
        print(f"{path} does not exist")
        return 1
    entries = parse(path.read_text(encoding="utf-8"))
    seen, duplicates = {}, []
    for entry in entries:
        for kind, value in _ids(entry).items():
            other = seen.get((kind, value))
            if other is not None:
                duplicates.append(f"line {entry['line']} '{entry['key']}' duplicates line {other['line']} '{other['key']}' by {kind}")
            else:
                seen[(kind, value)] = entry
    unverified = [e for e in entries if e["todo"]]
    for d in duplicates:
        print(f"DUPLICATE: {d}")
    for e in unverified:
        print(f"UNVERIFIED: line {e['line']} '{e['key']}' is marked % TODO: verify")
    print(f"{len(entries)} entries, {len(duplicates)} duplicates, {len(unverified)} unverified")
    return 1 if duplicates or (args.strict and unverified) else 0


if __name__ == "__main__":
    sys.exit(main())

"""Stage 2a: Bangla Wikipedia dump -> clean text shards.

Source: https://dumps.wikimedia.org/bnwiki/20261201/bnwiki-20261201-pages-articles.xml.bz2
License: CC BY-SA (Wikimedia), provenance recorded in manifest.

Streams the bz2 dump with iterparse (no full-file load), keeps main-namespace
non-redirect pages, strips wiki markup to plain text, and writes shards in the
same blank-line-separated format as fetch_cc.py output so data/filter.py and
data/dedup.py consume all sources uniformly.

Stdlib only (bz2 + xml.etree). Run:
    python3 data/fetch_wikipedia.py --dump data/raw_wiki/bnwiki-20261201-pages-articles.xml.bz2 \
        --out data/raw_wiki/text/ --shard-pages 500
"""

from __future__ import annotations

import argparse
import bz2
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

# ---------------------------------------------------------------- markup cleaning

REF_RE = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
NOWIKI_RE = re.compile(r"<nowiki>(.*?)</nowiki>", re.S)
TABLE_RE = re.compile(r"\{\|.*?\|\}", re.S)
HEADING_RE = re.compile(r"^={2,6}\s*(.*?)\s*={2,6}\s*$", re.M)
MAGIC_RE = re.compile(r"__[A-Za-z]+__")
QUOTES_RE = re.compile(r"'{2,5}")
HTML_RE = re.compile(r"<[^>]+>")
LINK_RE = re.compile(r"\[\[([^\[\]]*?)\]\]", re.S)
EXT_LINK_RE = re.compile(r"\[(?:https?:)?//[^\s\]]+(?:\s+([^\]]*))?\]")

# namespace prefixes whose links carry no training signal (bn + en aliases)
SKIP_LINK_PREFIXES = (
    "file:", "image:", "category:", "ইন্টারউইকি:", "interwiki:",
    "বিষয়শ্রেণী:", "ফাইল:", "চিত্র:", "সহায়তা:", "special:", "বিশেষ:",
)


def strip_templates(text: str) -> str:
    """Remove {{...}} blocks, tracking nesting. find()-based, not char-loop."""
    if "{{" not in text:
        return text
    out = []
    i = 0
    while True:
        j = text.find("{{", i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        depth = 1
        k = j + 2
        while depth > 0:
            nb = text.find("{{", k)
            ne = text.find("}}", k)
            if ne < 0:  # unbalanced template; drop remainder defensively
                k = len(text)
                break
            if 0 <= nb < ne:
                depth += 1
                k = nb + 2
            else:
                depth -= 1
                k = ne + 2
        i = k
    return "".join(out)


def _link_sub(m: re.Match) -> str:
    inner = m.group(1)
    if not inner:
        return ""
    first = inner.split("|", 1)[0].strip()
    if first.lower().startswith(SKIP_LINK_PREFIXES):
        return ""
    if ":" in first.split("|", 1)[0] and not first.startswith(("Wikipedia:", "উইকিপিডিয়া:")):
        # interwiki or other namespace (e.g. "bn:..."): keep display part only if present
        parts = inner.split("|")
        if len(parts) > 1 and parts[-1].strip():
            return parts[-1].strip()
        return ""
    if "|" in inner:
        label = inner.split("|")[-1].strip()
        return label if label else first.split("/", 1)[-1].replace("_", " ")
    return first.split("/", 1)[-1].replace("_", " ")


def _ext_link_sub(m: re.Match) -> str:
    label = m.group(1)
    return label.strip() if label else ""


def clean_wikitext(text: str) -> str:
    text = NOWIKI_RE.sub(r"\1", text)
    text = REF_RE.sub("", text)
    text = COMMENT_RE.sub("", text)
    text = TABLE_RE.sub("", text)
    text = strip_templates(text)
    text = LINK_RE.sub(_link_sub, text)
    text = EXT_LINK_RE.sub(_ext_link_sub, text)
    text = HEADING_RE.sub(r"\1", text)
    text = MAGIC_RE.sub("", text)
    text = QUOTES_RE.sub("", text)
    text = HTML_RE.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------- dump parsing

def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def page_text(page_elem) -> str | None:
    """Latest revision text of a <page> element, or None if not usable."""
    ns = None
    is_redirect = False
    text = None
    for el in page_elem.iter():
        name = local(el.tag)
        if name == "ns":
            ns = (el.text or "").strip()
        elif name == "redirect":
            is_redirect = True
        elif name == "text" and text is None:
            text = el.text or ""
    if ns != "0" or is_redirect or not text:
        return None
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", required=True, help="path to pages-articles.xml.bz2")
    ap.add_argument("--out", required=True, help="output directory for text shards")
    ap.add_argument("--shard-pages", type=int, default=500, help="pages per shard file")
    ap.add_argument("--min-chars", type=int, default=100, help="skip pages with fewer cleaned chars")
    ap.add_argument("--limit-pages", type=int, default=0, help="stop after N kept pages (0 = all)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "manifest.jsonl")

    kept = 0
    skipped = {"redirect_or_ns": 0, "empty": 0, "stub": 0}
    shard_idx = 0
    shard_pages: list[str] = []
    shard_chars = 0

    def flush_shard() -> None:
        nonlocal shard_idx, shard_pages, shard_chars
        if not shard_pages:
            return
        name = f"wiki_bn_{shard_idx:04d}.txt"
        tmp = os.path.join(args.out, name + ".part")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n\n".join(shard_pages))
        os.replace(tmp, os.path.join(args.out, name))
        rec = {
            "source": "bnwiki-20261201-pages-articles",
            "license": "CC-BY-SA-4.0",
            "shard": name,
            "pages": len(shard_pages),
            "chars": shard_chars,
        }
        with open(manifest_path, "a", encoding="utf-8") as man:
            man.write(json.dumps(rec) + "\n")
        print(f"shard {name}: {rec['pages']} pages, {rec['chars']/1e6:.1f}M chars", flush=True)
        shard_idx += 1
        shard_pages = []
        shard_chars = 0

    t0 = time.time()
    with bz2.open(args.dump, "rb") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if local(elem.tag) != "page":
                continue
            raw = page_text(elem)
            elem.clear()
            if raw is None:
                skipped["redirect_or_ns"] += 1
                continue
            cleaned = clean_wikitext(raw)
            if not cleaned:
                skipped["empty"] += 1
                continue
            if len(cleaned) < args.min_chars:
                skipped["stub"] += 1
                continue
            shard_pages.append(cleaned)
            shard_chars += len(cleaned)
            kept += 1
            if len(shard_pages) >= args.shard_pages:
                flush_shard()
            if args.limit_pages and kept >= args.limit_pages:
                break
            if kept % 50000 == 0:
                print(f"  ...{kept} pages kept ({time.time()-t0:.0f}s)", flush=True)
    flush_shard()

    print(f"DONE kept={kept} skipped={skipped} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
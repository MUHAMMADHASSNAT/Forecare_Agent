"""Check which datasets are present and fetch the ones that allow scripts.

    python -m src.data.download

Hosts that refuse scripted downloads are not worked around: the script prints
the link, the button and the folder instead. Safe to run repeatedly.
"""
import hashlib
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_sources(path=ROOT / "config" / "data_sources.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))["sources"]


def find_files(source, root=ROOT):
    """Files already saved for a source, sorted so runs are repeatable."""
    folder = Path(root) / source["folder"]
    return sorted({p for pat in source["patterns"] for p in folder.glob(pat)})


def bad_checksums(source, files):
    """Names of files whose MD5 differs from the one the publisher lists."""
    expected = source.get("md5", {})
    return [f.name for f in files if f.name in expected
            and hashlib.md5(f.read_bytes()).hexdigest() != expected[f.name]]


def fetch(source, root=ROOT):
    """Download one file; write it under its final name only once complete."""
    target = Path(root) / source["folder"] / source["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(source["file_url"], timeout=120)
    response.raise_for_status()
    part = target.with_name(target.name + ".part")
    part.write_bytes(response.content)
    part.replace(target)


def main():
    missing = []
    for name, src in load_sources().items():
        if src["method"] == "osm" and not find_files(src):
            from src.data.travel_times import build
            build()
        if src["method"] == "http" and not find_files(src):
            try:
                fetch(src)
            except requests.RequestException as err:
                print(f"[FAILED]  {name}: {err}")
        files = find_files(src)
        bad = bad_checksums(src, files)
        if bad:
            print(f"[BAD]     {name}: checksum mismatch, download again: {bad}")
        elif files:
            size = sum(f.stat().st_size for f in files) / 1e6
            print(f"[OK]      {name}: {len(files)} file(s), {size:.1f} MB")
        else:
            print(f"[MISSING] {name}")
            missing.append(src)
    for src in missing:
        print(f"\n{src['title']}\n  Link:   {src.get('file_url', src['page'])}"
              f"\n  Do:     {src.get('click', '')}\n  Save in: {ROOT / src['folder']}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())

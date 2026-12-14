"""Download only the audio used in this experiment from a fixed ESC-50 revision."""
import argparse
import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ESC_REV = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
BASE = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC_REV}"
CLASSES = {
    "clapping": 0,
    "door_wood_knock": 1,
    "door_wood_creaks": 2,
    "footsteps": 2,
    "mouse_click": 2,
    "keyboard_typing": 2,
    "glass_breaking": 2,
}


def retrieve(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def fetch(root):
    metadata_path = root / "meta" / "esc50.csv"
    audio_dir = root / "audio"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    raw = retrieve(f"{BASE}/meta/esc50.csv")
    metadata_path.write_bytes(raw)
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    names = [row["filename"] for row in rows if row["category"] in CLASSES]
    if len(names) != 280:
        raise ValueError(f"Expected 280 files, found {len(names)}")

    def download(name):
        destination = audio_dir / name
        if destination.exists():
            return
        content = retrieve(f"{BASE}/audio/{name}")
        if content[:4] != b"RIFF" or content[8:12] != b"WAVE":
            raise ValueError(f"Invalid WAV: {name}")
        temporary = destination.with_suffix(".partial")
        temporary.write_bytes(content)
        temporary.replace(destination)

    with ThreadPoolExecutor(max_workers=12) as pool:
        for index, _ in enumerate(pool.map(download, names), 1):
            if index % 40 == 0:
                print(f"{index}/{len(names)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "esc50")
    fetch(parser.parse_args().data)

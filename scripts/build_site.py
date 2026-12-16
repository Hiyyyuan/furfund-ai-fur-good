"""Build the self-contained deployable index.html from the app template.

Usage:
    python scripts/build_site.py [template] [image_dir] [output]

Defaults: app/index.html, app/img, index.html (repo root, for GitHub Pages).

Pet photos come from the Kaggle competition dataset and are not committed as
binary files; this script downscales them (max 480px, JPEG q72) and embeds
them as base64 data URIs so the deployed page is a single static file with
zero external requests.
"""
import base64
import io
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
template = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "app" / "index.html"
image_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "app" / "img"
output = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "index.html"

html = template.read_text(encoding="utf-8")


def embed(match: re.Match) -> str:
    path = image_dir / Path(match.group(0)).name
    img = Image.open(path).convert("RGB")
    img.thumbnail((480, 480))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=72, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


html, n = re.subn(r"img/[\w.-]+\.jpg", embed, html)
output.write_text(html, encoding="utf-8")
print(f"embedded {n} images -> {output} ({output.stat().st_size // 1024} KB)")

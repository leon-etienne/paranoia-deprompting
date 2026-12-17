"""Small notebook conveniences. All token and model operations live in units/."""
import os
from pathlib import Path

from units import Workshop

SETTINGS = Path(__file__).with_name(".workshop-url")


def set_server(url):
    """Save a class URL locally. Use 'local' for direct inference on your own GPU."""
    url = url.strip().rstrip("/")
    if url != "local" and not url.startswith(("https://", "http://")):
        raise ValueError("Paste the full workshop address, or enter local.")
    SETTINGS.write_text(url, encoding="utf-8")


def workshop(model="xl"):
    url = os.getenv("WORKSHOP_URL")
    if not url and SETTINGS.exists():
        url = SETTINGS.read_text(encoding="utf-8").strip()
    url = url or "http://127.0.0.1:8761"
    return Workshop(model, server=None if url == "local" else url)


def contact_sheet(images, tile=320):
    """Show the four seeds at a manageable size without changing the original files."""
    from PIL import Image, ImageOps

    if len(images) != 4:
        raise ValueError("Expected the four workshop seeds.")
    sheet = Image.new("RGB", (tile*2+4, tile*2+4), "#eeeeea")
    for i, image in enumerate(images):
        sheet.paste(ImageOps.contain(image, (tile, tile)), ((i % 2)*(tile+4), (i // 2)*(tile+4)))
    return sheet


def save_image(ws, ids, images, seed=None, directory="outputs/notebook"):
    """Save an original PNG with its exact token sequence and seed."""
    import json
    from hashlib import sha256
    import re
    from PIL.PngImagePlugin import PngInfo

    by_seed = {int(image.info["seed"]): image for image in images}
    if seed is None:
        seed = next(iter(by_seed), None)
    if seed not in by_seed:
        raise ValueError("Choose a seed from the generated set.")
    image = by_seed[seed]
    ids = list(ids)
    if image.info.get("model") != ws.model or json.loads(image.info["ids"]) != ids:
        raise ValueError("The sequence or seed changed since generation. Generate again before saving.")
    pieces = ws.pieces(ids)
    split = "·".join(pieces).replace("</w>", "▏")
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", split)
    digest = sha256(json.dumps(ids).encode()).hexdigest()[:10]
    stem = safe.encode()[:94].decode(errors="ignore")
    folder = Path(directory)
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / f"{stem}_{digest}_{ws.model}_{seed}.png"
    meta = PngInfo()
    for name in ("model", "ids", "seed"):
        meta.add_text(name, image.info[name])
    meta.add_itxt("tokens", " · ".join(pieces))
    meta.add_itxt("decoded", ws.decode(ids))
    image.save(file, pnginfo=meta)
    return file

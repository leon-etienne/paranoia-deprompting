"""The workshop worker owns the result cache and PNG output policy."""
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import secrets

from PIL.PngImagePlugin import PngInfo
from .workshop_models import Generation, generate
from .workshop_tokens import LIMIT, decode, tokenizer

OUT = Path(os.environ.get("WORKSHOP_OUTPUT", "outputs/workshop")).expanduser().resolve()
# In-memory only. A server restart (including any weights/config update) invalidates all entries.
_cache = OrderedDict()


def save_set(job, pictures):
    ids = list(job.ids)
    pieces = tokenizer(job.kind).convert_ids_to_tokens(ids)
    decoded = decode(job.kind, ids)
    split = "·".join(pieces).replace("</w>", "▏")
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", split)
    digest = sha256(json.dumps(ids).encode()).hexdigest()[:10]
    # Keep Windows paths short even with long, highly fragmented sequences.
    stem = safe.encode()[:94].decode(errors="ignore") + "_" + digest
    folder = OUT / secrets.token_hex(12)
    folder.mkdir(parents=True)
    images = []
    for seed, img in enumerate(pictures, job.seed):
        meta = PngInfo()
        meta.add_itxt("tokens", " · ".join(pieces))
        meta.add_itxt("decoded", decoded)
        meta.add_text("ids", json.dumps(ids))
        meta.add_text("model", job.kind)
        meta.add_text("seed", str(seed))
        if job.kind == "sana":
            for key in ("steps", "size", "guidance", "framing"):
                meta.add_text(key, str(getattr(job, key)))
        filename = f"{stem}_{job.kind}_{seed}.png"
        img.save(folder / filename, pnginfo=meta)
        images.append([folder.name, filename])
    return dict(images=images, decoded=decoded, seed=job.seed)


def run(job: Generation):
    # Frozen request includes model, exact ID sequence/path, generation settings and seeds.
    hit = _cache.pop(job, None)
    if hit is not None and all((OUT / folder / name).is_file() for folder, name in hit.get("images", [])):
        _cache[job] = hit
        return hit
    result = generate(job)
    if job.kind in LIMIT:
        result = save_set(job, result)
    _cache[job] = result
    if len(_cache) > 128:
        _cache.popitem(last=False)
    return result

"""Tools for the token workshop: search tokens, read tokens, make images."""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from itertools import product
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
MY_TOKENS = ROOT / "my_tokens.json"

# turbo: fast. base: slow, more detail
MODELS = {
    "turbo": dict(id="stabilityai/sdxl-turbo", steps=1, guidance=0.0, size=512),
    "base": dict(id="stabilityai/stable-diffusion-xl-base-1.0", steps=40, guidance=5.0, size=1024),
}
END_OF_WORD = "</w>"
MAX_TOKENS = 75  # 77 slots minus start and end


# ---------------------------------------------------------------- vocabulary

def _bytes_to_unicode():
    # CLIP stores each byte as a letter, so emoji look like ðŁĺĤ
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    others = [b for b in range(256) if b not in printable]
    return {**{b: chr(b) for b in printable}, **{b: chr(256 + i) for i, b in enumerate(others)}}


BYTE_TO_CHAR = _bytes_to_unicode()
CHAR_TO_BYTE = {char: byte for byte, char in BYTE_TO_CHAR.items()}


def readable(token: str) -> str:
    """Make a token readable. Half an emoji shows as bytes, like <F0 9F>."""
    text = token.removesuffix(END_OF_WORD)
    if not all(char in CHAR_TO_BYTE for char in text):
        return text
    raw = bytes(CHAR_TO_BYTE[char] for char in text)
    try:
        return raw.decode("utf8")
    except UnicodeDecodeError:
        return "<" + raw.hex(" ").upper() + ">"


def to_vocab_text(text: str) -> str:
    """Write text the way the vocabulary stores it."""
    return "".join(BYTE_TO_CHAR[byte] for byte in text.encode("utf8"))


class Vocab:
    """The CLIP vocabulary."""

    def __init__(self, model: str = "turbo"):
        from transformers import CLIPTokenizer

        self.tokenizer = CLIPTokenizer.from_pretrained(MODELS[model]["id"], subfolder="tokenizer")
        self.ids = self.tokenizer.get_vocab()
        self.tokens = {token_id: token for token, token_id in self.ids.items()}
        self.special = {self.tokenizer.bos_token_id, self.tokenizer.eos_token_id, self.tokenizer.pad_token_id}

    def __len__(self):
        return len(self.ids)

    # ---- lookup ----

    def table(self, ids) -> pd.DataFrame:
        """Show IDs as a table."""
        rows = []
        for token_id in parse_ids(ids):
            token = self.tokens.get(token_id, f"<missing:{token_id}>")
            rows.append(dict(id=token_id, token=token, readable=readable(token), word_end=token.endswith(END_OF_WORD)))
        return pd.DataFrame(rows)

    def search(self, query: str = "", mode: str = "contains", word_end: bool | None = None, limit: int = 50) -> pd.DataFrame:
        """Search the vocabulary.

        mode: contains, start, end, exact, regex
        word_end: True, False, or None (both)
        """
        needle = to_vocab_text(query.lower()) if mode != "regex" else query
        pattern = re.compile(needle) if mode == "regex" else None
        rows = []
        for token, token_id in sorted(self.ids.items(), key=lambda item: item[1]):
            if token_id in self.special:
                continue
            is_end = token.endswith(END_OF_WORD)
            if word_end is not None and is_end != word_end:
                continue
            body = token.removesuffix(END_OF_WORD)
            hit = {
                "contains": needle in body,
                "start": body.startswith(needle),
                "end": body.endswith(needle),
                "exact": body == needle,
                "regex": bool(pattern.search(readable(token))) if pattern else False,
            }[mode]
            if hit:
                rows.append(dict(id=token_id, token=token, readable=readable(token), word_end=is_end))
                if len(rows) >= limit:
                    break
        return pd.DataFrame(rows)

    def all(self) -> pd.DataFrame:
        """The whole token list, in ID order."""
        return self.table([token_id for token_id in sorted(self.tokens) if token_id not in self.special])

    def save_list(self, path: str | Path = ROOT / "token_list.csv") -> Path:
        """Save the whole token list as a CSV file you can open in Excel or Google Sheets."""
        path = Path(path)
        self.all().to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def search_box(self):
        """A search box: type and see matching tokens right away."""
        import ipywidgets as widgets
        from IPython.display import display

        query = widgets.Text(description="search", placeholder="cat, 🔥, ing ...")
        mode = widgets.Dropdown(options=["contains", "start", "end", "exact", "regex"], description="mode")
        end = widgets.Dropdown(options=[("both", None), ("word end", True), ("not word end", False)], description="word end")
        limit = widgets.IntSlider(value=50, min=10, max=500, step=10, description="show")
        out = widgets.Output()

        def update(_=None):
            with out:
                out.clear_output(wait=True)
                if not query.value:
                    return
                try:
                    found = self.search(query.value, mode.value, end.value, limit.value)
                except re.error:
                    print("unfinished regex")
                    return
                print(f"{len(found)} found")
                with pd.option_context("display.max_rows", None):
                    display(found)

        for control in (query, mode, end, limit):
            control.observe(update, names="value")
        display(widgets.VBox([widgets.HBox([query, mode]), widgets.HBox([end, limit]), out]))

    def find(self, text: str, word_end: bool = True) -> int:
        """Get the ID of a token, e.g. find("giraffe"), find("🔥")."""
        token = to_vocab_text(text.lower()) + (END_OF_WORD if word_end else "")
        if token not in self.ids:
            raise KeyError(f"{token!r} is not in the vocabulary. Try search().")
        return self.ids[token]

    def encode(self, prompt: str) -> list[int]:
        """Split a prompt the normal way."""
        return self.tokenizer(prompt, add_special_tokens=False).input_ids

    def decode(self, ids) -> str:
        return self.tokenizer.decode(parse_ids(ids), clean_up_tokenization_spaces=False)

    def label(self, ids) -> str:
        return " | ".join(readable(self.tokens[token_id]) for token_id in parse_ids(ids))

    def random(self, count: int = 8, seed: int = 0) -> list[int]:
        import random

        pool = [token_id for token_id in self.tokens if token_id not in self.special]
        return random.Random(seed).choices(pool, k=count)

    # ---- splitting words ----

    def splits(self, word: str) -> list[tuple[str, list[int]]]:
        """All ways to split a word into tokens, fewest pieces first."""
        text = to_vocab_text(word.lower())

        @lru_cache(maxsize=None)
        def count(rest):
            return 1 if not rest else sum(count(tail) for _, tail in pieces(rest))

        def pieces(rest):
            for end in range(1, len(rest) + 1):
                tail = rest[end:]
                token = rest[:end] + ("" if tail else END_OF_WORD)
                if token in self.ids and count(tail):
                    yield token, tail

        def walk(rest):
            if not rest:
                yield ()
            for token, tail in pieces(rest):
                for more in walk(tail):
                    yield (token, *more)

        found = [[self.ids[token] for token in cut] for cut in walk(text)]
        found.sort(key=lambda ids: (len(ids), self.label(ids)))
        return [(self.label(ids), ids) for ids in found]

    def splits_of_text(self, text: str, limit: int = 2000) -> list[tuple[str, list[int]]]:
        """All ways to split several words."""
        per_word = [self.splits(word) for word in text.split()]
        total = math.prod(len(options) for options in per_word)
        if total > limit:
            raise ValueError(f"There are {total:,} splits, more than {limit}. Use shorter text.")
        combos = []
        for choice in product(*per_word):
            ids = [token_id for _, part in choice for token_id in part]
            combos.append((self.label(ids), ids))
        return sorted(combos, key=lambda item: (len(item[1]), item[0]))


def parse_ids(ids) -> list[int]:
    """Read IDs: [320, 1125] or "320 1125"."""
    if isinstance(ids, str):
        return [int(value) for value in re.findall(r"\d+", ids)]
    return [int(value) for value in ids]


# ---------------------------------------------------------------- neighbors

class Neighbors:
    """Find tokens the model sees as similar."""

    def __init__(self, vocab: Vocab, model: str = "turbo"):
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open

        # load only the token table, not the whole model
        path = hf_hub_download(MODELS[model]["id"], "text_encoder/model.fp16.safetensors")
        with safe_open(path, framework="pt") as file:
            weights = file.get_tensor("text_model.embeddings.token_embedding.weight").float()
        # some vectors are all zero; avoid dividing by zero
        self.matrix = weights / weights.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.vocab = vocab

    def __call__(self, token_id: int, k: int = 20) -> pd.DataFrame:
        scores = self.matrix @ self.matrix[int(token_id)]
        best = torch.topk(scores, k + 1)
        rows = []
        for score, other in zip(best.values.tolist(), best.indices.tolist()):
            if other == int(token_id) or other in self.vocab.special:
                continue
            token = self.vocab.tokens[other]
            rows.append(dict(id=other, token=token, readable=readable(token), similarity=round(score, 3)))
        return pd.DataFrame(rows[:k])


# ---------------------------------------------------------------- my saved tokens

def save_tokens(name: str, ids) -> None:
    """Save IDs to my_tokens.json."""
    data = load_all_tokens()
    data[name] = parse_ids(ids)
    MY_TOKENS.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"Saved {name}: {data[name]}")


def load_all_tokens() -> dict[str, list[int]]:
    return json.loads(MY_TOKENS.read_text(encoding="utf8")) if MY_TOKENS.exists() else {}


def load_tokens(name: str) -> list[int]:
    return load_all_tokens()[name]


# ---------------------------------------------------------------- image generation

def _quiet():
    # hide warnings that do not matter
    import warnings

    from transformers.utils import logging as tf_logging

    tf_logging.set_verbosity_error()
    warnings.filterwarnings("ignore", message=".*upcast_vae.*")
    from diffusers.utils import logging as df_logging

    df_logging.set_verbosity_error()


def load_pipeline(model: str = "turbo"):
    _quiet()
    from diffusers import StableDiffusionXLPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("Making images needs an NVIDIA GPU.")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODELS[model]["id"], dtype=torch.float16, use_safetensors=True, variant="fp16"
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.workshop_model = model
    return pipe


def _row(tokenizer, ids):
    # start + IDs + end, then pad to 77
    row = [tokenizer.bos_token_id, *ids, tokenizer.eos_token_id]
    row += [tokenizer.pad_token_id] * (tokenizer.model_max_length - len(row))
    return torch.tensor([row], device="cuda")


@torch.no_grad()
def encode_ids(pipe, ids):
    """Turn token IDs into what SDXL reads, without the tokenizer."""
    ids = parse_ids(ids)
    if not 1 <= len(ids) <= MAX_TOKENS:
        raise ValueError(f"Needs 1 to {MAX_TOKENS} tokens, got {len(ids)}.")
    first = pipe.text_encoder(_row(pipe.tokenizer, ids), output_hidden_states=True)
    second = pipe.text_encoder_2(_row(pipe.tokenizer_2, ids), output_hidden_states=True)
    embeds = torch.concat([first.hidden_states[-2], second.hidden_states[-2]], dim=-1)
    return embeds, second.text_embeds


def generate(pipe, ids, seed: int = 42, steps: int | None = None, guidance: float | None = None, size: int | None = None):
    """Make an image from token IDs."""
    defaults = MODELS[pipe.workshop_model]
    embeds, pooled = encode_ids(pipe, ids)
    size = size or defaults["size"]
    return pipe(
        prompt_embeds=embeds,
        pooled_prompt_embeds=pooled,
        num_inference_steps=steps or defaults["steps"],
        guidance_scale=defaults["guidance"] if guidance is None else guidance,
        width=size,
        height=size,
        generator=torch.Generator("cuda").manual_seed(int(seed)),
    ).images[0]


def generate_prompt(pipe, prompt: str, seed: int = 42):
    """Make an image from text, to compare."""
    defaults = MODELS[pipe.workshop_model]
    return pipe(
        prompt=prompt,
        num_inference_steps=defaults["steps"],
        guidance_scale=defaults["guidance"],
        width=defaults["size"],
        height=defaults["size"],
        generator=torch.Generator("cuda").manual_seed(int(seed)),
    ).images[0]


# ---------------------------------------------------------------- grids and saving

def _font(size):
    for name in ("seguiemj.ttf", "msjh.ttc", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def grid(images, labels=None, cols: int = 0, thumb: int = 384) -> Image.Image:
    """Put images on one sheet with labels."""
    labels = labels or [""] * len(images)
    cols = min(cols or math.ceil(math.sqrt(len(images))), len(images))
    rows = math.ceil(len(images) / cols)
    font = _font(max(12, thumb // 24))
    line = font.getbbox("Ag|0")[3] + 4
    lines = [str(label).split("\n") for label in labels]
    text_h = max(len(item) for item in lines) * line + 12
    sheet = Image.new("RGB", (cols * thumb, rows * (thumb + text_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, image in enumerate(images):
        x, y = (i % cols) * thumb, (i // cols) * (thumb + text_h)
        sheet.paste(image.resize((thumb, thumb)), (x, y))
        for j, text in enumerate(lines[i]):
            draw.text((x + thumb / 2, y + thumb + 6 + j * line), text, fill="black" if j == 0 else "#777777",
                      font=font, anchor="ma", embedded_color=True)
    return sheet


def save_run(name: str, images, records: list[dict], sheet: Image.Image | None = None) -> Path:
    """Save images and settings to outputs/<name>/."""
    run_dir = OUTPUTS / re.sub(r"[^\w\-]+", "_", name).strip("_")
    (run_dir / "images").mkdir(parents=True, exist_ok=True)
    for number, (image, record) in enumerate(zip(images, records), 1):
        record["file"] = f"images/{number:03d}.png"
        image.save(run_dir / record["file"])
    if sheet is not None:
        sheet.save(run_dir / "grid.png")
    (run_dir / "run.json").write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf8")
    return run_dir

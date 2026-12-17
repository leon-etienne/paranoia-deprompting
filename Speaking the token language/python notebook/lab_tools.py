"""Helpers for the notebooks. Everything model-related comes from ../interface/units."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "interface"))  # units/, if it is not installed
sys.path.insert(0, str(HERE))  # workshop_tools.py

from workshop_tools import workshop, set_server, contact_sheet, save_image  # noqa: E402,F401


# ---------------------------------------------------------------- the whole vocabulary

def _bytes_to_unicode():
    """CLIP stores every byte as one printable character. This is that table."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = keep[:]
    extra = 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(keep, chars)}


_TO_CHAR = _bytes_to_unicode()
_TO_BYTE = {c: b for b, c in _TO_CHAR.items()}


def readable(model, piece):
    """How a stored token reads. Half an emoji shows as its bytes, e.g. <F0 9F>."""
    if model != "xl":
        return piece.replace("▁", " ")
    raw = bytes(_TO_BYTE.get(c, 63) for c in piece.removesuffix("</w>"))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return "<" + " ".join(f"{b:02X}" for b in raw) + ">"


class Table(list):
    """Rows of dictionaries that show as a table in Jupyter. No pandas needed."""

    def __init__(self, rows, columns=None):
        super().__init__(rows)
        self.columns = columns or (list(rows[0]) if rows else [])

    def _repr_html_(self):
        from html import escape
        head = "".join(f"<th>{escape(c)}</th>" for c in self.columns)
        body = "".join("<tr>" + "".join(f"<td>{escape(repr(r[c]) if isinstance(r[c], str) else str(r[c]))}</td>"
                                        for c in self.columns) + "</tr>" for r in self)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table><small>{len(self)} rows</small>"

    def __repr__(self):
        lines = ["  ".join(f"{c:>10}" for c in self.columns)]
        lines += ["  ".join(f"{str(r[c]):>10}" for c in self.columns) for r in self]
        return "\n".join(lines)


class Vocab:
    """The full token list of one model. Searching and browsing run on your computer."""

    def __init__(self, ws):
        self.ws = ws
        self.model = ws.model
        if ws.remote:
            data = ws.remote.request("/vocab.json", model=self.model)
            ids, pieces, special = data["ids"], data["pieces"], data["special"]
        else:
            from units.workshop_tokens import entries, tokenizer
            rows = entries(self.model)
            ids, pieces = [i for i, _ in rows], [p for _, p in rows]
            special = tokenizer(self.model).all_special_ids
        self.piece = dict(zip(ids, pieces))
        self.id_of = {p: i for i, p in self.piece.items()}
        self.special = set(special) | {i for i, p in self.piece.items() if p.startswith("<unused")}
        self.boundary = "word_end" if self.model == "xl" else "word_start"
        self.readable = {i: self._readable(p) for i, p in self.piece.items()}
        self.longest = max(map(len, pieces))

    def __len__(self):
        return len(self.piece)

    def _readable(self, piece):
        return readable(self.model, piece)

    def _is_boundary(self, piece):
        return piece.endswith("</w>") if self.model == "xl" else piece.startswith("▁")

    def _row(self, i):
        p = self.piece[i]
        return {"id": i, "token": p, "readable": self.readable[i], self.boundary: self._is_boundary(p)}

    def table(self, ids):
        """Show IDs as a table. Accepts a list or a string such as '320 736 3293'."""
        if isinstance(ids, str):
            ids = [int(x) for x in ids.replace(",", " ").split()]
        unknown = [i for i in ids if i not in self.piece]
        if unknown:
            raise ValueError(f"Not in the {self.model} vocabulary: {unknown}")
        return Table([self._row(i) for i in ids])

    def label(self, ids):
        return " · ".join(self.readable[i] for i in ids)

    def search(self, query="", mode="contains", boundary=None, limit=50):
        """mode: contains, start, end, exact or regex. boundary: True, False or None (both)."""
        import re
        q = query.casefold()
        pattern = re.compile(query) if mode == "regex" else None
        hits = []
        for i, p in self.piece.items():
            if i in self.special:
                continue
            if boundary is not None and self._is_boundary(p) != boundary:
                continue
            word = self.readable[i].strip().casefold()
            if mode == "regex":
                ok = pattern.search(self.readable[i]) is not None
            elif mode == "exact":
                ok = word == q
            elif mode == "start":
                ok = word.startswith(q)
            elif mode == "end":
                ok = word.endswith(q)
            else:
                ok = q in word
            if ok:
                hits.append(i)
        hits.sort(key=lambda i: (len(self.readable[i].strip()), i))
        return Table([self._row(i) for i in hits[:limit]])

    def search_box(self, limit=30):
        """A live search box. Needs ipywidgets; otherwise use vocab.search()."""
        try:
            import ipywidgets as w
            from IPython.display import display, HTML
        except ImportError:
            print("This Jupyter has no ipywidgets. Use vocab.search('cat') in the next cell instead.")
            return None
        box = w.Text(placeholder="Type to search, e.g. cat, ing, 🔥")
        out = w.Output()

        def update(_=None):
            out.clear_output()
            with out:
                if box.value.strip():
                    display(HTML(self.search(box.value.strip(), limit=limit)._repr_html_()))

        box.observe(update, names="value")
        return w.VBox([box, out])

    def browse(self, start=0, count=30):
        """Tokens by number, from start."""
        return self.table([i for i in range(start, start + count) if i in self.piece])

    def all(self):
        return Table([self._row(i) for i in sorted(self.piece)])

    def save_list(self, path=None):
        """Save every token as a CSV file for Excel or Google Sheets."""
        import csv
        path = Path(path or HERE / f"token_list_{self.model}.csv")
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=self.all().columns)
            writer.writeheader()
            writer.writerows(self.all())
        return path

    def random(self, count=8, seed=0):
        """Random ordinary tokens. The same seed gives the same tokens."""
        import random
        pool = [i for i in sorted(self.piece) if i not in self.special
                and self.readable[i].strip() and not self.readable[i].startswith("<")]
        return random.Random(seed).sample(pool, count)

    def splits(self, text, limit=2000, space_before=True):
        """Every way to write a word or short phrase with tokens, fewest pieces first.

        Returns (label, ids) pairs. Each one decodes to the same text.
        Gemma marks a space with ▁. space_before=True splits the word as it appears
        inside a sentence ("▁giraffe"); False splits it as the very first word."""
        if self.model == "xl":
            native = "".join("".join(_TO_CHAR[b] for b in word.encode()) + "</w>"
                             for word in text.lower().split())
        else:
            native = ("▁" if space_before else "") + text.strip().replace(" ", "▁")
        blocked = set()
        if self.model == "xl":
            start = native.find("</w>")
            while start >= 0:
                blocked.update(range(start + 1, start + 4))
                start = native.find("</w>", start + 1)
        n = len(native)
        edges = [[] for _ in range(n)]
        for j in range(n):
            for k in range(j + 1, min(n, j + self.longest) + 1):
                i = self.id_of.get(native[j:k])
                if i is not None and i not in self.special and k not in blocked:
                    edges[j].append((k, i))
        found = []

        def walk(j, path):
            if len(found) >= limit:
                return
            if j == n:
                found.append(list(path))
                return
            for k, i in edges[j]:
                path.append(i)
                walk(k, path)
                path.pop()

        walk(0, [])
        found.sort(key=len)
        def show(i):  # keep Gemma's space marker visible in labels
            return self.readable[i] if self.model == "xl" else self.piece[i]
        return [("|".join(show(i) for i in ids), ids) for ids in found]

    def count_splits(self, text):
        """How many splits exist, even when there are too many to list."""
        return len(self.splits(text, limit=10**6))


# ---------------------------------------------------------------- my saved tokens

MY_TOKENS = HERE / "my_tokens.json"


def load_all_tokens():
    """All saved sequences as {name: {"model": ..., "ids": [...]}}."""
    import json
    if not MY_TOKENS.exists():
        return {}
    data = json.loads(MY_TOKENS.read_text(encoding="utf-8"))
    if "ids" in data and "model" in data:  # one unnamed sequence
        return {"selection": data}
    # very old files stored CLIP IDs only
    return {name: (v if isinstance(v, dict) else {"model": "xl", "ids": v}) for name, v in data.items()}


def save_tokens(name, ids, model):
    import json
    data = load_all_tokens()
    data[name] = {"model": model, "ids": [int(i) for i in ids]}
    MY_TOKENS.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {name} ({model}): {data[name]['ids']}")


def load_tokens(name):
    return load_all_tokens()[name]


# ---------------------------------------------------------------- comparing images

def _font(size):
    from PIL import ImageFont
    for name in ("arial.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def grid(images, labels=None, cols=0, thumb=300):
    """Put images side by side with a short label under each one."""
    from PIL import Image, ImageDraw, ImageOps
    cols = cols or min(len(images), 4)
    rows = -(-len(images) // cols)
    text_h = 46 if labels else 0
    sheet = Image.new("RGB", (cols * (thumb + 8) + 8, rows * (thumb + text_h + 8) + 8), "white")
    draw = ImageDraw.Draw(sheet)
    font = _font(15)
    for n, image in enumerate(images):
        x = 8 + (n % cols) * (thumb + 8)
        y = 8 + (n // cols) * (thumb + text_h + 8)
        sheet.paste(ImageOps.fit(image.convert("RGB"), (thumb, thumb)), (x, y))
        if labels:
            for line_no, line in enumerate(str(labels[n]).split("\n")[:2]):
                while line and draw.textlength(line, font=font) > thumb:
                    line = line[:-2] + "…"
                draw.text((x, y + thumb + 4 + 20 * line_no), line, fill="black", font=font)
    return sheet


def save_run(name, images, records, sheet=None, directory=HERE / "outputs"):
    """Save the images, the sheet and what made them (IDs, model, seed) in one folder."""
    import json
    import re
    import time
    folder = Path(directory) / f"{re.sub(r'[^A-Za-z0-9_-]', '_', name)}_{time.strftime('%Y%m%d-%H%M%S')}"
    folder.mkdir(parents=True)
    for n, image in enumerate(images):
        image.save(folder / f"{n:02d}.png")
    if sheet is not None:
        sheet.save(folder / "sheet.png")
    (folder / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    return folder


# ---------------------------------------------------------------- the map

def _get(ws, path, **query):
    """Ask the server, or answer locally when there is no server."""
    if ws.remote:
        return ws.remote.request(path, **query)
    from units import workshop_map as m
    if path == "/semantic":
        return m.semantic(**query)
    if path == "/distances":
        return m.distances(**query)
    if path == "/map.json":
        import json
        name = "clip_map.json" if query["model"] == "xl" else "vocab_sample.json"
        import units
        return json.loads((Path(units.__file__).parent / "data" / name).read_text(encoding="utf-8-sig"))
    raise ValueError(path)


def related_to(ws, text, limit=20):
    """Tokens whose embeddings point the same way as a word or phrase (averaged)."""
    rows = _get(ws, "/semantic", model=ws.model, q=text)
    return Table([{"id": i, "token": p, "cosine": round(c, 3)} for i, p, c in rows[:limit]])


def distances(ws, ids):
    """Cosine between two to six tokens, plus neighbors they share."""
    rows = _get(ws, "/distances", model=ws.model, ids=",".join(map(str, ids)))
    pieces = ws.pieces(ids)
    return Table([{"a": pieces[r["a"]], "b": pieces[r["b"]], "cosine": round(r["cos"], 3),
                   "shared neighbors": " ".join(p for _, p in r["shared"])} for r in rows])


def draw_map(ws, text=None, zoom=False, size=900, labels=12):
    """The token map as a picture. Grey: a sample of the vocabulary. Red: your tokens.
    Orange: their nearest tokens. zoom=True shows only the area around them.
    Positions come from UMAP, so only nearby points mean much."""
    from PIL import Image, ImageDraw
    rows = _get(ws, "/map.json", model=ws.model)["tokens"]
    xy = {r[0]: (r[3], r[4]) for r in rows}
    found, results = [], []
    if text:
        view = _get(ws, "/semantic", model=ws.model, q=text, map_view=True)
        for i, p in view["positions"].items():
            xy[int(i)] = tuple(p)
        found = [i for i, _ in view["matches"]]
        results = [i for i, _, _ in view["results"][:labels]]
    if zoom and found:
        cx = sum(xy[i][0] for i in found) / len(found)
        cy = sum(xy[i][1] for i in found) / len(found)
        gaps = sorted(((xy[i][0] - cx) ** 2 + (xy[i][1] - cy) ** 2) ** 0.5 for i in results if i in xy)
        radius = max(1.5 * gaps[len(gaps) // 2] if gaps else 0, 0.25)
        x0, x1, y0, y1 = cx - radius, cx + radius, cy - radius, cy + radius
    else:
        xs, ys = [p[0] for p in xy.values()], [p[1] for p in xy.values()]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    span = max(x1 - x0, y1 - y0)
    pad = 40

    def at(i):
        x, y = xy[i]
        return (pad + (x - x0) / span * (size - 2 * pad), pad + (y1 - y) / span * (size - 2 * pad))

    visible = [r for r in rows if 0 <= at(r[0])[0] <= size and 0 <= at(r[0])[1] <= size]
    name_grey = zoom and len(visible) <= 150
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    dot = 3 if zoom else 1
    font = _font(14)
    for r in visible:
        x, y = at(r[0])
        draw.ellipse((x - dot, y - dot, x + dot, y + dot), fill=(170, 170, 170))
        if name_grey and r[0] not in found + results:
            draw.text((x + 4, y - 7), readable(ws.model, r[1]).strip(), fill=(120, 120, 120), font=_font(11))
    for colour, group in (((230, 120, 0), results), ((210, 30, 30), found)):
        for i in group:
            if i not in xy:
                continue
            x, y = at(i)
            if not (0 <= x <= size and 0 <= y <= size):
                continue
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=colour)
            draw.text((x + 7, y - 8), readable(ws.model, ws.pieces([i])[0]).strip(), fill=colour, font=font)
    return image


# ---------------------------------------------------------------- text

def continue_text(ws, text, count=30, chat=False):
    """Let Gemma 4 write on, always picking the most likely next token."""
    return ws._text("continue", text, count=count, chat=chat)["results"][0]

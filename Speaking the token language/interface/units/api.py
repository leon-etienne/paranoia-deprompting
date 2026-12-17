"""Notebook API. Importing it does not start a server or load a checkpoint."""
from itertools import islice
from operator import index as integer

LIMITS = {"xl": 75, "sana": 299}


class Workshop:
    """Choose 'xl' (CLIP) or 'sana' (Gemma 2). Omit server to use local weights."""

    def __init__(self, model="xl", *, server=None, timeout=600):
        self.model = {"sdxl": "xl", "clip": "xl"}.get(model, model)
        if self.model not in LIMITS:
            raise ValueError("Choose 'xl' or 'sana'.")
        self.limit = LIMITS[self.model]
        self.remote = None
        if server:
            from .remote import Remote
            self.remote = Remote(server, timeout)

    @staticmethod
    def _ids(ids):
        if isinstance(ids, (str, bytes)):
            raise TypeError("Pass token IDs. To start from words, use ws.encode(text).")
        result = [integer(i) for i in ids]
        if len(result) > 1024 or any(i < 0 for i in result):
            raise ValueError("Use up to 1024 nonnegative token IDs.")
        return result

    def encode(self, text):
        """Return content IDs only. The model supplies its own framing tokens."""
        if not isinstance(text, str) or not 1 <= len(text) <= 1800:
            raise ValueError("Enter 1 to 1800 characters.")
        if self.remote:
            return self.remote.request("/sequence", dict(model=self.model, text=text))["ids"]
        from .workshop_tokens import tokenizer
        ids = tokenizer(self.model).encode(text, add_special_tokens=False, verbose=False)
        if not ids:
            raise ValueError("This input produced no tokens.")
        return self._ids(ids)

    def _inspect(self, ids):
        ids = self._ids(ids)
        if self.remote:
            return self.remote.request("/decode", dict(model=self.model, ids=ids))
        from .workshop_tokens import decode, tokenizer
        return dict(text=decode(self.model, ids), pieces=tokenizer(self.model).convert_ids_to_tokens(ids))

    def decode(self, ids):
        return self._inspect(ids)["text"]

    def pieces(self, ids):
        """Show native spellings including ▁ and </w>."""
        return self._inspect(ids)["pieces"]

    def search(self, query, limit=12):
        """Return (id, native spelling) pairs. Use #123 to inspect ID 123."""
        if not 1 <= limit <= 61 or len(query) > 80:
            raise ValueError("Use up to 80 characters and a limit of 1–61.")
        if self.remote:
            items = self.remote.request("/dictionary", model=self.model, q=query)
        else:
            from .workshop_tokens import lookup
            items = lookup(self.model, query, limit=limit)
        return [(i, piece) for i, piece in items[:limit]]

    def related(self, token_id, limit=8):
        """Return (id, spelling, cosine similarity) for nearby embeddings."""
        if not 1 <= limit <= 80:
            raise ValueError("Choose between 1 and 80 neighbors.")
        token_id = integer(token_id)
        if self.remote:
            rows = self.remote.request("/semantic", model=self.model, tid=token_id)
        else:
            from .workshop_map import rank
            rows = rank(self.model, (token_id,), True)
        return [tuple(row) for row in rows[:limit]]

    def spellings(self, ids, index):
        """Yield full edited sequences for one token. Every result preserves decoded text."""
        ids = self._ids(ids)
        if not 0 <= index < len(ids):
            raise IndexError("Select an existing token.")
        cursor = 0
        while True:
            if self.remote:
                page = self.remote.request("/spellings", dict(model=self.model, ids=ids,
                                                              index=index, offset=str(cursor)))
            else:
                from .workshop_tokens import spellings
                page = spellings(self.model, ids, index, cursor)
            for path, _ in page["rows"]:
                yield ids[:index] + path + ids[index+1:]
            cursor = int(page["next"])
            if cursor >= int(page["total"]):
                return

    def split(self, token_id, limit=16):
        """First alternatives for an isolated ID. Use spellings for a token in context."""
        if limit < 1:
            raise ValueError("Choose a positive limit.")
        return list(islice(self.spellings([integer(token_id)], 0), limit))

    def generate(self, ids, *, seed=42):
        """Return four PIL images with consecutive seeds, starting at seed."""
        if isinstance(seed, bool) or not 0 <= integer(seed) <= 2**32 - 4:
            raise ValueError("Start seed must be between 0 and 4294967292.")
        seed = integer(seed)
        ids = self._ids(ids)
        if not 1 <= len(ids) <= self.limit:
            raise ValueError(f"{self.model} accepts 1–{self.limit} content tokens. Received {len(ids)}.")
        if self.remote:
            return self.remote.images(self.model, ids, seed=seed)
        from .workshop_models import Generation, generate
        import json
        images = generate(Generation(self.model, ids=tuple(ids), seed=seed))
        for number, image in enumerate(images, seed):
            image.info.update(ids=json.dumps(ids), model=self.model, seed=str(number))
        return images

    def _text(self, kind, text, **kwargs):
        if self.remote:
            return self.remote.submit(kind=kind, text=text, **kwargs)
        from .workshop_models import Generation, generate
        return generate(Generation(kind, text=text, **kwargs))

    def next_tokens(self, text, *, chat=False):
        """Gemma 4 candidates as (decoded text, ID, probability)."""
        return [tuple(item) for item in self._text("next", text, chat=chat)["options"]]

    def variable(self, template, values, count=20):
        """Complete a Gemma 4 template once for each replacement."""
        if isinstance(values, str):
            raise TypeError("Pass a list of replacements.")
        values = tuple(values)
        if not 1 <= len(values) <= 12 or not 1 <= count <= 120 or "[Variable]" not in template:
            raise ValueError("Use [Variable], 1–12 values and 1–120 output tokens.")
        return self._text("variable", template, values=values, count=count)["results"]

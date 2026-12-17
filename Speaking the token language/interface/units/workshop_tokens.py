"""Token operations stay on CPU, independent of the inference worker."""
from functools import lru_cache
from transformers import GemmaTokenizer, AutoTokenizer, CLIPTokenizer


from .checkpoints import SANA, TEXT, XL, REVISIONS

LIMIT = {"sana":299, "xl":75}

@lru_cache
def tokenizer(name):
    if name == "xl":
        return CLIPTokenizer.from_pretrained(XL, revision=REVISIONS[XL], local_files_only=True, subfolder="tokenizer")
    if name == "sana":
        return GemmaTokenizer.from_pretrained(SANA, revision=REVISIONS[SANA], local_files_only=True, subfolder="tokenizer")
    return AutoTokenizer.from_pretrained(TEXT, revision=REVISIONS[TEXT], local_files_only=True)

@lru_cache
def dictionary(name):
    t = tokenizer(name)
    return {p:i for p,i in t.get_vocab().items() if i < t.vocab_size}

@lru_cache
def entries(name="sana"):
    return sorted((i,p) for p,i in dictionary(name).items())

def inspect(name, text, offset, piece=None):
    t = tokenizer(name)
    if piece is not None and not 0<=piece<t.vocab_size:
        raise ValueError("Unknown token ID.")
    ids = [piece] if piece is not None else t.encode(text, add_special_tokens=False)
    limit = LIMIT[name]
    if not ids or len(ids)>limit:
        raise ValueError(f"{len(ids)} tokens. Enter between 1 and {limit} tokens.")
    pieces = t.convert_ids_to_tokens(ids)
    # A DAG over the encoded spelling preserves CLIP byte symbols and word endings.
    vocab = dictionary(name)
    banned = set(t.all_special_ids)
    edges = []
    pos = 0
    for p,i in zip(pieces,ids):
        if i in banned or p.startswith("<0x"):
            edges.append([(pos+1,i)])
            pos += 1
        else:
            edges.extend([] for _ in p)
            pos += len(p)
    # Permit cross-piece merges within ordinary spans, never across explicit specials.
    start = 0
    spans = []
    for p,i in zip(pieces,ids):
        if i in banned or p.startswith("<0x"):
            start += 1
        elif spans and spans[-1][0]+len(spans[-1][1]) == start:
            spans[-1][1] += p
            start += len(p)
        else:
            spans.append([start,p])
            start += len(p)
    for base,s in spans:
        # CLIP's end-of-word marker is atomic.
        blocked = set()
        if name == "xl":
            import re
            for match in re.finditer("</w>",s):
                blocked.update(range(match.start()+1,match.end()))
        for j in range(len(s)):
            for k in range(min(len(s), j+max_piece(name)), j,-1):
                if k in blocked:
                    continue
                v = vocab.get(s[j:k])
                if v is not None and v not in banned:
                    edges[base+j].append((base+k,v))
    # Count suffixes and unrank only the requested page, even for exponential totals.
    counts = [0]*pos+[1]
    for j in reversed(range(pos)):
        counts[j] = sum(counts[k] for k,_ in edges[j])
    rows = []
    for rank in range(offset,min(offset+16,counts[0])):
        path = []
        j = 0
        while j<pos:
            for k,v in edges[j]:
                if rank < counts[k]:
                    path.append(v)
                    j = k
                    break
                rank -= counts[k]
        rows.append([path,t.convert_ids_to_tokens(path)])
    return dict(ids=ids,pieces=pieces,total=str(counts[0]),rows=rows,limit=limit)

@lru_cache
def max_piece(name):
    return max(map(len,dictionary(name)))

def decode(name, ids):
    t = tokenizer(name)
    if any(i < 0 or i >= t.vocab_size for i in ids):
        raise ValueError("Token outside vocabulary.")
    return t.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


@lru_cache(maxsize=2)
def readable_words(name):
    """Expose decoded CLIP text for search. Keep incomplete bytes identifiable."""
    words = {}
    if name == "xl":
        for i, piece in entries(name):
            if piece.isascii():
                continue
            word = decode(name, [i])
            if word and word != piece.removesuffix("</w>"):
                words[i] = word
    return words


def spellings(name, ids, index, offset):
    """Page through the DAG, checking real decoder boundaries in the full prompt."""
    if not 0 <= index < len(ids):
        raise ValueError("Select a token in the sequence.")
    before = decode(name, ids)
    data = inspect(name, "", offset, ids[index])
    rows = data["rows"]
    data["next"] = str(offset + len(rows))
    if not offset:
        # A pair may form a vocabulary entry but decode differently in context.
        data["merges"] = []
        vocab = dictionary(name)
        t = tokenizer(name)
        for start in (index-1, index):
            if start < 0 or start+1 >= len(ids):
                continue
            piece = "".join(t.convert_ids_to_tokens(ids[start:start+2]))
            merged = vocab.get(piece)
            if merged is None or merged in t.all_special_ids:
                continue
            if decode(name, ids[:start] + [merged] + ids[start+2:]) == before:
                data["merges"].append([start, merged, piece])
    data["rows"] = [
        [path, labels] for path, labels in rows
        if len(path) > 1 and len(ids) - 1 + len(path) <= 1024
        and decode(name, ids[:index] + path + ids[index+1:]) == before
    ]
    return data


def lookup(model, q, offset=0, limit=61):
    t = tokenizer(model)
    if q.startswith("#") and q[1:].isdecimal():
        i = int(q[1:])
        return [[i, t.convert_ids_to_tokens(i)]] if i < t.vocab_size and not offset else []
    return matches(model, q.casefold())[offset:offset+limit]


@lru_cache(maxsize=32)
def matches(model,needle):
    t = tokenizer(model)
    special = set(t.all_special_ids)
    if not needle:
        return [(i,p) for i,p in entries(model) if i not in special and not p.startswith("<unused")]
    aliases=readable_words(model)
    groups=[[],[],[]]
    for i,p in entries(model):
        raw=p.casefold()
        word=aliases.get(i,raw.removeprefix("▁").removesuffix("</w>")).casefold()
        if needle in raw or needle in word:
            groups[0 if word==needle else 1 if word.startswith(needle) else 2].append((i,p))
    return groups[0]+groups[1]+groups[2]

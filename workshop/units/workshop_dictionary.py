"""Indexed vocabulary browsing independent of the model queue."""
from functools import lru_cache
import random, unicodedata
from typing import Literal
from fastapi import Query
from units.workshop_tokens import entries, tokenizer, readable_words

def script_of(text):
    return next((unicodedata.name(c,"").split(" ")[0] for c in text if c.isalpha()),"")

@lru_cache(maxsize=2)
def index(model):
    special=set(tokenizer(model).all_special_ids)
    result=[]
    aliases=readable_words(model)
    for i,p in entries(model):
        word=aliases.get(i,p.removeprefix("▁").removesuffix("</w>"))
        typ="word" if p.startswith("▁") or p.endswith("</w>") else "fragment"
        if i in special or p.startswith(("<unused","<0x")):
            typ="special"
        elif not word.strip() or not word.isprintable():
            typ="space"
        elif not any(c.isalpha() for c in word):
            typ="symbol"
        result.append((i,p,word.casefold(),typ,script_of(word)))
    return result

@lru_cache(maxsize=12)
def filtered(model,q,mode,group,script):
    groups=[[],[],[]]
    for i,p,w,t,s in index(model):
        if group=="normal" and t in ("space","special"):continue
        if group not in ("normal","all") and t!=group:continue
        if script and script!=s:continue
        if q:
            raw=p.casefold()
            if q not in raw and q not in w:continue
            if mode=="exact" and q not in (raw,w):continue
            if mode=="start" and not (w.startswith(q) or raw.startswith(q)):continue
            if mode=="end" and not (w.endswith(q) or raw.endswith(q)):continue
        groups[0 if not q or w==q else 1 if w.startswith(q) else 2].append(i)
    return sum(groups,[])

@lru_cache(maxsize=2)
def common_ids(model):
    keep=[]
    for i,p,w,t,s in index(model):
        word=p.removeprefix("▁").removesuffix("</w>")
        if len(word)>=2 and any(c.isalpha() or c.isdigit() for c in word):keep.append(i)
    return frozenset(keep)

def browse(model:Literal["xl","sana"],q:str=Query("",max_length=100),mode:str="literal",
           group:str="normal",script:str="",offset:int=Query(0,ge=0),seed:int=0):
    t=tokenizer(model)
    if q.startswith("#") and q[1:].isdecimal():
        i=int(q[1:])
        ids=[i] if i<t.vocab_size else []
    else:
        ids=filtered(model,q.casefold(),mode,group,script)
    if not q and mode=="literal" and group in ("normal","word"):
        keep=common_ids(model)
        ids=[i for i in ids if i in keep]
    if mode=="random":
        ids=random.Random(seed).sample(ids,min(180,len(ids)))
    return dict(total=len(ids),size=t.vocab_size,items=[[i,t.convert_ids_to_tokens(i)] for i in ids[offset:offset+180]])

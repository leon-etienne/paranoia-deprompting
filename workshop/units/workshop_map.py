"""CPU cosine retrieval across all native token embeddings. No inference queue."""
import json
from functools import lru_cache
from threading import Lock
from pathlib import Path
from typing import Literal
import torch
from fastapi import HTTPException, Query
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from .workshop_tokens import SANA, XL, tokenizer
from .checkpoints import REVISIONS

lock = Lock()
normalize = torch.nn.functional.normalize

@lru_cache(maxsize=2)
def vectors(model):
    if model=="sana":
        index = hf_hub_download(SANA,"text_encoder/model.safetensors.index.json",revision=REVISIONS[SANA],local_files_only=True)
        key = "embed_tokens.weight"
        path = Path(index).parent/json.loads(Path(index).read_text())["weight_map"][key]
    else:
        path = hf_hub_download(XL,"text_encoder/model.fp16.safetensors",revision=REVISIONS[XL],local_files_only=True)
        key = "text_model.embeddings.token_embedding.weight"
    with safe_open(str(path),framework="pt",device="cpu") as f:
        weights = f.get_tensor(key)[:tokenizer(model).vocab_size].float()
        weights.div_(weights.norm(dim=1,keepdim=True).clamp_min_(1e-10))
    return weights

@lru_cache(maxsize=256)
def rank(model,ids,exclude):
    with lock,torch.inference_mode():
        matrix = vectors(model)
        if any(i<0 or i>=len(matrix) for i in ids):
            raise HTTPException(422,"Unknown token ID.")
        center = normalize(matrix[list(ids)].mean(0),dim=0)
        scores = matrix @ center
        t = tokenizer(model)
        scores[[i for i in t.all_special_ids if i<len(matrix)]]=-2
        if exclude:
            scores[ids[0]]=-2
        values,indices = scores.topk(80)
        return [[i,t.convert_ids_to_tokens(i),round(v,5)] for i,v in zip(indices.tolist(),values.tolist())]

@lru_cache(maxsize=2)
def anchors(model):
    name="clip_map.json" if model=="xl" else "vocab_sample.json"
    rows=json.loads((Path(__file__).parent/"data"/name).read_text(encoding="utf-8-sig"))["tokens"]
    ids=[row[0] for row in rows]
    return set(ids),vectors(model)[ids],torch.tensor([row[3:5] for row in rows])

@lru_cache(maxsize=128)
def overlay(model,ids):
    results=rank(model,ids,len(ids)==1)
    with lock,torch.inference_mode():
        mapped,embeddings,xy=anchors(model)
        missing=sorted((set(ids)|{row[0] for row in results})-mapped)
        positions={}
        if missing:
            # Off-sample tokens use the same local anchors for every query.
            scores,idx=(vectors(model)[missing]@embeddings.T).topk(8)
            distances=(xy[idx]-xy[idx[:,:1]]).square().sum(-1)
            weights=(scores*30-distances*2).softmax(1)
            positions=dict(zip(missing,(xy[idx]*weights[:,:,None]).sum(1).tolist()))
        t=tokenizer(model)
        return dict(matches=[[i,t.convert_ids_to_tokens(i)] for i in dict.fromkeys(ids)],
                    results=results,positions=positions)

def semantic(model:Literal["sana","xl"],q:str=Query("",max_length=256),tid:int|None=None,map_view:bool=False):
    if tid is None and q.startswith("#") and q[1:].isdecimal():
        tid=int(q[1:])
    ids=[tid] if tid is not None else tokenizer(model).encode(q.strip(),add_special_tokens=False)
    if not 1<=len(ids)<=64:
        raise HTTPException(422,"Enter 1 to 64 tokens.")
    if map_view:
        return overlay(model,tuple(ids))
    return rank(model,tuple(ids),tid is not None or len(ids)==1)

def distances(model:Literal["sana","xl"],ids:str=Query(max_length=100)):
    try:
        selected=[int(i) for i in ids.split(",")]
    except ValueError:
        raise HTTPException(422,"Enter numeric IDs.")
    with lock,torch.inference_mode():
        matrix=vectors(model)
        if not 2<=len(selected)<=6 or any(i<0 or i>=len(matrix) for i in selected):
            raise HTTPException(422,"Choose two to six valid tokens.")
        rows=matrix[selected]
        cos=rows @ rows.T
        top=(rows @ matrix.T).topk(80).indices.tolist()
    t=tokenizer(model)
    return [dict(a=a,b=b,cos=round(cos[a,b].item(),5),
                 shared=[[i,t.convert_ids_to_tokens(i)] for i in top[a] if i in top[b] and i not in selected][:6])
            for a in range(len(rows)) for b in range(a+1,len(rows))]

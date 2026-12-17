"""Run one process per GPU. UI assets are in units/workshop_ui."""
import os, threading, secrets, traceback, time, gzip
from functools import lru_cache
from pathlib import Path
from typing import Literal, Annotated
from collections import deque
ROOT = Path(__file__).resolve().parents[1]
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field
from units.workshop_tokens import inspect, entries, tokenizer, decode as decode_ids, spellings, readable_words, lookup
from units.workshop_models import Generation, models, validate_image, text_batch
from units.workshop_results import OUT, run
import uvicorn

app = FastAPI()
# The vocabulary table and map overviews are multi-hundred-KB JSON; compress
# them once for the tunnel instead of shipping raw bytes to every client.
app.add_middleware(GZipMiddleware, minimum_size=2000)
pending, finished = deque(), {}
lock = threading.Condition()
OUT.mkdir(parents=True,exist_ok=True)

class Job(BaseModel):
    request_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    student: str = Field(min_length=8,max_length=64)
    kind: Literal["next","continue","variable","xl","sana"]
    ids: list[int] = Field(default_factory=list,max_length=299)
    text: str = Field(default="",max_length=4000)
    values: list[Annotated[str, Field(max_length=4000)]] = Field(default_factory=list,max_length=12)
    path: list[int] = Field(default_factory=list,max_length=512)
    chat: bool = False
    count: int = Field(default=30,ge=1,le=300)
    size: Literal[1024] = 1024
    steps: Literal[2] = 2
    guidance: Literal[4.5] = 4.5
    framing: Literal["standard"] = "standard"
    seed: int = Field(default=42, strict=True, ge=0, le=2**32 - 4)

    def generation(self):
        if self.kind in ("xl","sana"):
            return Generation(self.kind, ids=tuple(self.ids), seed=self.seed, size=self.size,
                              steps=self.steps, guidance=self.guidance, framing=self.framing)
        return Generation(self.kind, text=self.text, values=tuple(self.values), path=tuple(self.path),
                          chat=self.chat, count=self.count)


def family(job):
    return job.kind if job.kind in ("xl","sana") else "text"

durations={k:deque(maxlen=20) for k in ("text","xl","sana")}
active_key=None
started=0.

def take_next(queue, resident, previous, bypasses):
    """Only save a model swap if the oldest request has been passed fewer than twice."""
    if bypasses < 2 and previous in resident and family(queue[0][1]) not in resident:
        for i, (_, candidate) in enumerate(queue):
            if family(candidate) == previous:
                item = queue[i]
                del queue[i]
                queue.appendleft(item)
                return bypasses + 1
    return 0


def worker():
    global active_key,started
    previous, bypasses = None, 0
    while True:
        with lock:
            lock.wait_for(lambda: pending)
            bypasses = take_next(pending, models, previous, bypasses)
            key, job = pending[0]
            current = previous = family(job)
            active_key,started=key,time.monotonic()
        try:
            result = run(job.generation())
        except ValueError as exc:
            result = dict(error=str(exc)[:240])
        except Exception as exc:
            traceback.print_exc()
            result = dict(error=f"{type(exc).__name__}. Check model installation and GPU memory, then retry.")
        with lock:
            pending.popleft()
            if "error" not in result:
                durations[current].append(time.monotonic()-started)
            active_key=None
            remember(key, result)


receipts = {}


def remember(key, result):
    finished[key] = (time.monotonic(), result)
    while finished and (len(finished) > 256 or time.monotonic()-next(iter(finished.values()))[0] > 1800):
        expired = next(iter(finished))
        del finished[expired]
        receipts.pop(expired, None)


def check(job):
    try:
        spec = job.generation()
        if job.kind in ("xl", "sana"):
            validate_image(spec)
            return len(spec.ids)
        return text_batch(spec).input_ids.shape[1]
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/check")
def preview(job: Job):
    return dict(count=check(job))


@app.post("/jobs")
def enqueue(job:Job):
    check(job)
    with lock:
        if job.request_id:
            for key, prior in receipts.items():
                if prior.student == job.student and prior.request_id == job.request_id:
                    if prior != job:
                        raise HTTPException(409, "This request was already submitted with different inputs.")
                    return dict(key=key)
        if len(pending)>=64 or any(j.student==job.student for _,j in pending):
            raise HTTPException(429,"Queue busy. Wait for your previous request to finish.")
        key = secrets.token_urlsafe(18)
        pending.append((key,job))
        if job.request_id:
            receipts[key] = job
        lock.notify()
        return dict(key=key)

@app.get("/jobs/{key}")
def status(key:str):
    with lock:
        if key in finished:
            return finished[key][1]
        eta=0
        for pos,(k,other) in enumerate(pending):
            if key==k:
                return dict(ahead=pos,waiting=k!=active_key,eta=round(eta))
            history=durations[family(other)]
            estimate=sum(history)/len(history) if history else (2 if family(other)=="text" else 4)
            eta+=max(.5,estimate-(time.monotonic()-started if k==active_key else 0))
    raise HTTPException(404,"Request expired. Try again.")

@app.post("/jobs/{key}/cancel")
def cancel(key:str):
    with lock:
        if key==active_key:
            raise HTTPException(409,"Already running.")
        for i,(k,_) in enumerate(pending):
            if k==key:
                del pending[i]
                remember(key, dict(error="Canceled"))
                return dict(ok=True)
    raise HTTPException(404,"Job ended.")

@app.get("/classroom")
def classroom():
    with lock:
        return dict(waiting=len(pending)-int(active_key is not None),
                    running=family(pending[0][1]) if active_key else None,
                    loaded=list(models),
                    mean_seconds={k:round(sum(d)/len(d),1) for k,d in durations.items() if d})

class Sequence(BaseModel):
    model: Literal["sana","xl"]
    ids: list[int] = Field(max_length=1024)

@app.post("/decode")
def decode(body:Sequence):
    try:
        return dict(text=decode_ids(body.model, body.ids),
                    pieces=tokenizer(body.model).convert_ids_to_tokens(body.ids))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class SpellingRequest(Sequence):
    index: int = Field(ge=0)
    offset: int = Field(default=0, ge=0)


@app.post("/spellings")
def alternatives(body: SpellingRequest):
    try:
        return spellings(body.model, body.ids, body.index, body.offset)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class Draft(BaseModel):
    model: Literal["sana","xl"]
    text: str = Field(max_length=1800)


@app.post("/sequence")
def sequence(body: Draft):
    t = tokenizer(body.model)
    ids = t.encode(body.text, add_special_tokens=False, verbose=False)
    if not ids or len(ids) > 1024:
        raise HTTPException(422, "Enter between 1 and 1024 tokens for editing.")
    return dict(ids=ids, pieces=t.convert_ids_to_tokens(ids))


@app.get("/split")
def split(model:Literal["xl","sana"],text:str=Query(max_length=1800),offset:int=Query(0,ge=0),piece:int|None=None):
    if piece is not None:
        try:
            return inspect(model,"",offset,piece)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    t = tokenizer(model)
    ids = t.encode(text,add_special_tokens=False)
    limit = 75 if model=="xl" else 299
    if not text.strip() or len(ids)>limit:
        raise HTTPException(422,f"{len(ids)} tokens. Enter between 1 and {limit} tokens.")
    return dict(ids=ids,pieces=t.convert_ids_to_tokens(ids),limit=limit)

@app.get("/dictionary")
def search(model:Literal["sana","xl"]="sana",q:str=Query("",max_length=80),offset:int=Query(0,ge=0)):
    return lookup(model, q, offset)

from units.workshop_dictionary import browse
app.get("/browse")(browse)

@lru_cache(maxsize=2)
def vocab_table(model:str):
    t=tokenizer(model)
    rows=entries(model)
    return JSONResponse(dict(ids=[i for i,_ in rows], aliases=readable_words(model),
                pieces=[p for _,p in rows],
                special=t.all_special_ids)).body

@lru_cache(maxsize=2)
def compressed_vocab(model):
    return gzip.compress(vocab_table(model), compresslevel=5)


@app.get("/vocab.json")
def vocab(request:Request, model:Literal["sana","xl"]="sana"):
    # The whole vocabulary in native ID order, loaded once per browser
    # session. The client filters, ranks and renders it locally, so
    # scrolling the dictionary costs no requests at all.
    if "gzip" in request.headers.get("accept-encoding",""):
        return Response(content=compressed_vocab(model), media_type="application/json",
                        headers={"Content-Encoding":"gzip", "Vary":"Accept-Encoding"})
    return Response(content=vocab_table(model), media_type="application/json", headers={"Vary":"Accept-Encoding"})

from units.workshop_map import semantic, distances
app.get("/distances")(distances)
app.get("/semantic")(semantic)

@app.get("/map.json")
def points(model:Literal["sana","xl"]="sana"):
    return FileResponse(ROOT/"units/data"/("clip_map.json" if model=="xl" else "vocab_sample.json"))

from units.workshop_export import bundle
app.post("/bundle")(bundle)

@app.get("/tokenizations")
def tokenizations(text:str=Query(min_length=1,max_length=1800)):
    output={}
    for name in ("text","xl","sana"):
        t=tokenizer(name)
        ids=t.encode(text,add_special_tokens=False)
        output[name]=dict(ids=ids,pieces=t.convert_ids_to_tokens(ids))
    return output

app.mount("/images",StaticFiles(directory=OUT))
app.mount("/",StaticFiles(directory=ROOT/"units/workshop_ui",html=True))

def serve(port=8761):
    # Prepare the two read-only dictionaries once before accepting a classroom burst.
    for name in ('xl', 'sana'):
        compressed_vocab(name)
    if os.getenv("WORKSHOP_WARMUP")=="1":
        from units.workshop_models import load
        for name in ("xl","sana","text"):
            load(name)
    threading.Thread(target=worker,daemon=True).start()
    uvicorn.run(app,host="127.0.0.1",port=port,access_log=False)


if __name__ == "__main__":
    serve(int(os.getenv("WORKSHOP_PORT", "8761")))

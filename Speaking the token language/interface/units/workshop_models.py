"""Single-worker inference. No HTTP, filesystem outputs or request models."""
from dataclasses import dataclass
import gc
import os
from threading import RLock

import torch
from PIL.Image import Image

from .workshop_tokens import tokenizer, SANA, TEXT, XL, LIMIT
from .sana_core import SanaCore
from .checkpoints import REVISIONS


@dataclass(frozen=True)
class Generation:
    kind: str
    ids: tuple[int, ...] = ()
    text: str = ""
    values: tuple[str, ...] = ()
    path: tuple[int, ...] = ()
    chat: bool = False
    count: int = 30
    seed: int = 42
    size: int = 1024
    steps: int = 2
    guidance: float = 4.5
    framing: str = "standard"


models = {}  # insertion order = least recently used first
_GIB = 2**30
# Weights plus transient activations. Recheck free memory on every switch.
_BUDGET = {"sana": 10, "text": 12, "xl": 10}
_text_lock = RLock()


def release():
    models.clear()
    gc.collect()
    torch.cuda.empty_cache()


def make_room(name):
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    reserve = min(2 * _GIB, total // 20)
    required = _BUDGET[name] * _GIB + reserve
    if os.getenv("WORKSHOP_SINGLE") == "1":
        release()
        return
    while models and free < required:
        del models[next(iter(models))]
        gc.collect()
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()


def load(name):
    if name in models:
        models[name] = models.pop(name)
        return models[name]
    if not torch.cuda.is_available():
        raise ValueError("CUDA GPU unavailable. Check the NVIDIA driver and PyTorch installation.")
    make_room(name)
    if name == "sana":
        model = SanaCore(SANA)
    elif name == "xl":
        from diffusers import StableDiffusionXLPipeline
        model = StableDiffusionXLPipeline.from_pretrained(XL, revision=REVISIONS[XL], local_files_only=True, variant="fp16",dtype=torch.float16).to("cuda")
        if model.tokenizer.get_vocab()!=model.tokenizer_2.get_vocab():
            raise ValueError("The two CLIP vocabularies differ.")
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(TEXT, revision=REVISIONS[TEXT], local_files_only=True, dtype=torch.bfloat16).eval().to("cuda")
    models[name] = model
    return model


@torch.inference_mode()
def clip_conditioning(pipe, ids):
    hidden = []
    for enc,tok in [(pipe.text_encoder,pipe.tokenizer),(pipe.text_encoder_2,pipe.tokenizer_2)]:
        row = [tok.bos_token_id,*ids,tok.eos_token_id]+[tok.pad_token_id]*(75-len(ids))
        out = enc(torch.tensor([row],device="cuda"),output_hidden_states=True)
        hidden.append(out.hidden_states[-2])
    return torch.cat(hidden,-1), out.text_embeds


def validate_image(job):
    t = tokenizer(job.kind)
    if not 1 <= len(job.ids) <= LIMIT[job.kind] or any(i < 0 or i >= t.vocab_size for i in job.ids):
        raise ValueError(f"Use 1–{LIMIT[job.kind]} valid tokens for this model.")


@torch.inference_mode()
def render(job: Generation) -> list[Image]:
    validate_image(job)
    model = load(job.kind)
    ids = list(job.ids)
    images = []
    if job.kind == "sana":
        conditioning = model.token_conditioning(ids, add_bos=job.framing == "standard")
    else:
        hidden, pooled = clip_conditioning(model, ids)
    for seed in range(job.seed, job.seed + 4):
        if job.kind == "xl":
            img = model(prompt_embeds=hidden, pooled_prompt_embeds=pooled,
                        width=512, height=512, num_inference_steps=1, guidance_scale=0.,
                        generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        else:
            img = model.generate_from_conditioning(*conditioning, seed, job.steps, job.guidance, job.size)
        images.append(img)
    return images


def text_batch(job: Generation):
    # Fast tokenizers change padding state while encoding a batch.
    with _text_lock:
        return _text_batch(job)


def _text_batch(job):
    t = tokenizer("text")
    prompts = [job.text]
    if job.kind=="variable":
        if "[Variable]" not in job.text or not job.values:
            raise ValueError("Add [Variable] and at least one comma-separated value.")
        prompts = [job.text.replace("[Variable]",v) for v in job.values]
    if not job.text.strip() or max(map(len,prompts))>4000:
        raise ValueError("Enter a shorter, nonempty prompt.")
    if job.chat and job.kind!="variable":
        prompts = [t.apply_chat_template([dict(role="user",content=job.text)],tokenize=False,add_generation_prompt=True)]
    t.padding_side="left"
    prompts = [p if p.startswith(t.bos_token) else t.bos_token+p for p in prompts]
    batch = t(prompts,padding=True,return_tensors="pt",add_special_tokens=False)
    if job.path and job.kind!="variable":
        if any(i<0 or i>=len(t) for i in job.path):
            raise ValueError("Invalid prediction path.")
        extra=torch.tensor([list(job.path)])
        batch["input_ids"]=torch.cat((batch.input_ids,extra),dim=1)
        batch["attention_mask"]=torch.cat((batch.attention_mask,torch.ones_like(extra)),dim=1)
    length = batch.input_ids.shape[1]
    if length>512:
        raise ValueError(f"{length} input tokens. Shorten to 512 or fewer.")
    return batch


@torch.inference_mode()
def generate_text(job: Generation):
    batch = text_batch(job)
    length = batch.input_ids.shape[1]
    t = tokenizer("text")
    model = load("text")
    batch.pop("token_type_ids",None)
    batch = batch.to("cuda")
    if job.kind=="next":
        probs = model(**batch,logits_to_keep=1).logits[0,-1].float().softmax(0)
        scores,ids = probs.topk(12)
        return dict(input_ids=batch.input_ids[0].tolist(),pieces=t.convert_ids_to_tokens(batch.input_ids[0].tolist()),options=[[t.decode([i]),i,p] for i,p in zip(ids.tolist(),scores.tolist())])
    gen = model.generate(**batch,max_new_tokens=job.count,do_sample=False)
    result=dict(results=t.batch_decode(gen[:,length:],skip_special_tokens=True),
                generated=gen[:,length:].tolist())
    if job.kind=="variable":
        probabilities=model(**batch,logits_to_keep=1).logits[:,-1].float().softmax(-1)
        values,ids=probabilities.topk(3)
        result["first"]=[[[t.decode([i]),p] for i,p in zip(row,probs)] for row,probs in zip(ids.tolist(),values.tolist())]
        with _text_lock:
            result["variables"]=[t.convert_ids_to_tokens(t.encode(v,add_special_tokens=False)) for v in job.values]
    return result


def generate(job: Generation):
    """Retry a CUDA allocation failure once after dropping all resident weights."""
    for attempt in range(2):
        try:
            return render(job) if job.kind in LIMIT else generate_text(job)
        except torch.cuda.OutOfMemoryError:
            pass  # leave the exception scope so the traceback releases GPU tensors
        release()
        if attempt:
            raise ValueError("GPU memory is full. Close other GPU applications and try again.")

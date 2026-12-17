"""SANA Sprint's direct token path. No caption cleaning or re-tokenization."""
import torch
from .checkpoints import REVISIONS

MAX_SEQ = 300


class SanaCore:
    def __init__(self, repo):
        from diffusers import SanaSprintPipeline

        self.pipe = SanaSprintPipeline.from_pretrained(
            repo, revision=REVISIONS[repo], local_files_only=True, dtype=torch.bfloat16
        ).to("cuda")
        self.pipe.text_encoder.to(torch.bfloat16)

    def token_conditioning(self, ids, add_bos=True):
        tok = self.pipe.tokenizer
        row = ([tok.bos_token_id] if add_bos else []) + list(ids)
        if len(row) > MAX_SEQ:
            raise ValueError("SANA accepts at most 299 content tokens.")
        padding = MAX_SEQ - len(row)
        tokens = torch.tensor([row + [tok.pad_token_id or 0] * padding], device="cuda")
        mask = torch.tensor([[1] * len(row) + [0] * padding], device="cuda")
        hidden = self.pipe.text_encoder(tokens, attention_mask=mask)[0]
        return hidden.to(torch.bfloat16), mask

    def generate_from_conditioning(self, hidden, mask, seed, steps, guidance, size):
        return self.pipe(
            prompt=None, prompt_embeds=hidden, prompt_attention_mask=mask,
            num_inference_steps=steps, intermediate_timesteps=1.3 if steps == 2 else None,
            guidance_scale=guidance, height=size, width=size,
            generator=torch.Generator("cuda").manual_seed(seed),
            clean_caption=False, complex_human_instruction=None,
            max_sequence_length=MAX_SEQ, use_resolution_binning=False,
        ).images[0]

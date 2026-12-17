"""One manifest for downloads, offline loading, and diagnostics."""
from pathlib import Path

SANA = "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
XL = "stabilityai/sdxl-turbo"
TEXT = "google/gemma-4-E2B-it"
REVISIONS = {
    SANA: "aa76e7f4f4928f378716b6716a2130fba3caf5b1",
    XL: "71153311d3dbb46851df1931d3ca6e939de83304",
    TEXT: "4adf15748de9e1a0097b6274cee9c15836c41c37",
}
FILES = {
    TEXT: ["chat_template.jinja", "config.json", "generation_config.json", "model.safetensors",
           "processor_config.json", "tokenizer_config.json", "tokenizer.json"],
    SANA: ["model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
           "text_encoder/model.safetensors.index.json", "text_encoder/model-00001-of-00002.safetensors",
           "text_encoder/model-00002-of-00002.safetensors", "tokenizer/special_tokens_map.json",
           "tokenizer/tokenizer_config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer.model",
           "transformer/config.json", "transformer/diffusion_pytorch_model.safetensors",
           "vae/config.json", "vae/diffusion_pytorch_model.safetensors"],
    XL: ["model_index.json", "scheduler/scheduler_config.json", "unet/config.json",
         "unet/diffusion_pytorch_model.fp16.safetensors", "vae/config.json",
         "vae/diffusion_pytorch_model.fp16.safetensors"] + [
             f"{part}{suffix}/{file}" for suffix in ("", "_2")
             for part, files in [("text_encoder", ["config.json", "model.fp16.safetensors"]),
                                 ("tokenizer", ["merges.txt", "special_tokens_map.json",
                                                "tokenizer_config.json", "vocab.json"])]
             for file in files],
}


def missing(repo):
    from huggingface_hub import try_to_load_from_cache
    for name in FILES[repo]:
        file = try_to_load_from_cache(repo, name, revision=REVISIONS[repo])
        if not isinstance(file, str) or not Path(file).is_file() or not Path(file).stat().st_size:
            yield name


def prepare():
    from huggingface_hub import snapshot_download
    for repo in FILES:
        files = list(missing(repo))
        print(f"{repo} @ {REVISIONS[repo][:8]} · {len(files)} missing files", flush=True)
        if files:
            snapshot_download(repo, revision=REVISIONS[repo], allow_patterns=files, max_workers=3)
            remaining = list(missing(repo))
            if remaining:
                raise RuntimeError(f"Incomplete download for {repo}: {remaining}")

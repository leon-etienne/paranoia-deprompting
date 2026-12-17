# Speaking the token language

Build a prompt from individual token IDs. Take one token apart, keep the decoded sentence the same and see how the image changes. Explore CLIP and Gemma 2 in the map, then try next-token predictions and substitutions with Gemma 4.

**For students** · Open the instructor’s link in a browser. No installation is needed for the four tabs. For Python, start with [00 · Connect](python%20notebook/00_Connect.ipynb).

**For instructors** · Run one GPU host for the room. [interface](interface) holds the web app and server, [python notebook](python%20notebook) holds the notebooks. This folder contains the full app, map data, notebook client and a locked Python environment. You can copy just this folder. Weights, generated images, sign-in details and a running tunnel stay on the host.

## Install on the GPU host

Use 64-bit Windows or x86-64 Linux, a CUDA 12.8 compatible NVIDIA driver, [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. Allow at least 50 GB of free disk space for the environment, cache and approximately 23 GiB of weights, plus space for student images. Run `nvidia-smi` to check the driver. The lock selects Python 3.11 and CUDA-enabled PyTorch 2.9.1.

On Windows, install missing tools in PowerShell, then reopen the terminal.

```powershell
winget install -e --id astral-sh.uv
winget install -e --id Git.Git
winget install -e --id Cloudflare.cloudflared
```

On Linux, use the [uv installer](https://docs.astral.sh/uv/getting-started/installation/) and [Cloudflare’s Linux packages](https://developers.cloudflare.com/tunnel/downloads/). Cloudflared is optional for local use. It runs outside Python.

Clone the repository once. If you have the ZIP, extract it and start inside the folder containing this README and `uv.lock`.

```sh
git clone https://github.com/leon-etienne/paranoia-deprompting.git
cd "paranoia-deprompting/Speaking the token language"
```

Run these commands **inside Speaking the token language**. No virtual environment activation is needed.

```sh
uv sync --locked --extra host --group lab
uv run --no-sync units prepare
uv run --no-sync units doctor
uv run --no-sync units serve
```

Open [the local workshop](http://127.0.0.1:8761/). Leave the terminal running. The first generation for each model can take longer. On subsequent days, only the last command is needed. If you do not need Jupyter on the host, omit `--group lab` during installation.

### Model access and reinstalling

Preparation downloads missing files at the revisions in [checkpoints.py](interface/units/checkpoints.py). It is safe to rerun an interrupted download. For access errors, open the relevant model page, accept any required terms with your own account, run `uv run --no-sync hf auth login`, and repeat `units prepare`. Never commit a token or put it in a notebook.

| Tab | Checkpoint | Fixed behavior |
| --- | --- | --- |
| Text | [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) | 512 input tokens, up to 12 variable values |
| Map | CLIP and Gemma 2 encoder embeddings | Full overview and eight related tokens |
| Prompt SDXL | [SDXL Turbo](https://huggingface.co/stabilityai/sdxl-turbo) | 75 content tokens, 512 px, 1 step, guidance 0 |
| Prompt SANA | [SANA Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers) | 299 content tokens, 1024 px, 2 steps, guidance 4.5 |

For a clean reinstall, extract a fresh copy or use a new checkout and repeat the four commands. Keep the same Hugging Face cache to avoid downloading the weights again. To move it, set `HF_HOME` consistently before preparation and serving. Copy the full cache including the blob files if moving offline. The server reads locally cached weights only. Back up `outputs/workshop/` separately to keep old image links usable. `WORKSHOP_OUTPUT` overrides that location.

### GPU choices

- **RTX 5090, 32 GB** — tested here. Use `uv run --no-sync units serve --warmup` before class to load all three models in advance.
- **RTX 3090, 24 GB** — start with the default automatic eviction. If other applications use VRAM, try `uv run --no-sync units serve --single` to keep one model at a time. Switching models then costs extra time.
- **A100, 40 GB or 80 GB** — use the default mode or warmup. These cards and the 3090 still need physical verification.

The queue accepts one in-flight job per browser session. It limits how often a waiting job can be bypassed to save a model reload. Two image prompts that decode identically can still be different jobs because the actual IDs are part of the cache key.

## Cloudflare · share the web app

With the server running, open a **second terminal in this same folder**.

```sh
uv run --no-sync units tunnel --dry-run
uv run --no-sync units tunnel
```

The first command verifies the local workshop and finds cloudflared. The second runs `cloudflared tunnel --url http://127.0.0.1:8761`. Copy the temporary HTTPS address printed by Cloudflare. If port 8761 is occupied, pass the same `--port 8762` to both `serve` and `tunnel`.

**Anyone with the public URL can submit jobs.** Anyone with an image URL can access that image. There is no built-in sign-in or automatic file expiry. Share the link only with the class. [Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) are temporary and can change address after a restart. Keep Jupyter on localhost. Never expose the Jupyter port with this command.

To stop, press Ctrl+C in the tunnel terminal, wait for the local queue to finish, then press Ctrl+C in the server terminal. Restarting clears the in-memory queue and cache. Saved PNG files remain on disk.

## Code workshop

The notebooks are in [python notebook](python%20notebook).

| Notebook | Exercise |
| --- | --- |
| [00](python%20notebook/00_Connect.ipynb) | Connect to the workshop server |
| [01](python%20notebook/01_Dictionary.ipynb) | Search the token list |
| [02](python%20notebook/02_Map.ipynb) | Find tokens that are close to each other |
| [03](python%20notebook/03_Spellings.ipynb) | Write one word with different tokens |
| [04](python%20notebook/04_Images.ipynb) | Make images from token IDs |
| [05](python%20notebook/05_Text.ipynb) | Predict the next token with Gemma 4 |

**Student laptop with uv** — run these commands from a separate copy of this folder. This environment only needs Jupyter and the lightweight client. It downloads no models.

```sh
uv sync --locked --group lab
uv run --no-sync jupyter lab
```

**JupyterHub** — copy the entire folder, open `python notebook/00_Connect.ipynb` with the Python 3 kernel and install Pillow if needed. Set `ask_for_link = True` in 00 and paste the instructor’s link when prompted. The ignored `.workshop-url` file connects the other notebooks. A `WORKSHOP_URL` environment variable takes priority.

**On the instructor machine** — keep the host environment installed and use `uv run --no-sync jupyter lab` in another terminal. Notebooks default to the running server on port 8761. Avoid running a student-only sync in the same environment because uv will remove the host extras.

### Python without the interface

```python
from units import Workshop

ws = Workshop("sana")  # local weights, one GPU owner
ids = ws.encode("a red moon")
print(list(zip(ids, ws.pieces(ids))))
print(ws.search("moon"))
print(ws.split(ids[1]))

variant = next(ws.spellings(ids, index=1))
assert ws.decode(variant) == ws.decode(ids)
images = ws.generate(variant, seed=42)  # four PIL images, no file writes
images[0].show()
```

Both image tabs and `ws.generate` use four consecutive seeds. **Start seed** defaults to 42, so the first set uses 42 through 45. Choose an integer from 0 to 4,294,967,292. Keep the same starting seed when comparing different token splits.

For a shared GPU, use `Workshop("sana", server="http://127.0.0.1:8761")` or the instructor’s HTTPS URL. The same calls now use the server queue. Direct local mode needs the host dependencies and prepared weights. Stop any other GPU worker before loading models directly. Select `"xl"` for CLIP. Keep IDs with their original vocabulary.

### Development

The [handoff](interface/HANDOFF.md) covers module ownership, test commands, validation results and remaining work. All browser assets live in [interface/units/workshop_ui](interface/units/workshop_ui). The UI requires no build step. Refresh the browser after editing static files. Restart the server after Python changes.

# Token Workshop

Find tokens, read them, and make images from them.

> Tokens are not words.

Part of [paranoia-deprompting](../README.md). This folder works on its own.

## Start (JupyterHub)

1. Open `00_Setup.ipynb` with the **Python 3** kernel.
2. **Run → Run All Cells.** Wait 10 to 20 minutes.
3. Open `01` and `02`. They use the **Token Workshop (uv)** kernel.

## Start (your own computer)

Install [uv](https://docs.astral.sh/uv/), then in this folder:

```
uv sync
uv run jupyter lab
```

Then run `00_Setup`.

## Notebooks

| # | Notebook | What | GPU |
|---|---|---|---|
| 00 | [Setup](00_Setup.ipynb) | Install and download | No |
| 01 | [Tokens](01_Tokens.ipynb) | Search, read and split tokens | No |
| 02 | [Images](02_Images.ipynb) | Make images from token combinations | Yes |

## How it works

```
Usual:  text → tokenizer → IDs → model → image
Here:          your IDs        → model → image
```

## Files

| File | What |
|---|---|
| `workshop_tools.py` | the code all notebooks use |
| `pyproject.toml`, `uv.lock` | packages for uv |
| `my_tokens.json` | your saved tokens |
| `outputs/` | your images |

## Notes

- Space: about 4.5 GB for packages, 7 GB for the model.
- No NVIDIA GPU: 01 still works.
- Admins: set one shared `HF_HOME` so the model downloads once.
- conda instead of uv: `conda env create -f environment.yml`.

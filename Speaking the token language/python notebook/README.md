# Python notebooks

These notebooks use the same server as the web interface. They need Python and Pillow.

| Notebook | What it does | Web tab |
| --- | --- | --- |
| [00](00_Connect.ipynb) | Connect to the workshop server | |
| [01](01_Dictionary.ipynb) | Search the token list | Prompt · dictionary |
| [02](02_Map.ipynb) | Find tokens that are close to each other | Map |
| [03](03_Spellings.ipynb) | Write one word with different tokens | Prompt · split and merge |
| [04](04_Images.ipynb) | Make images from token IDs | Prompt SDXL / SANA |
| [05](05_Text.ipynb) | Predict the next token with Gemma 4 | Text |

`MODEL = "xl"` uses SDXL. `MODEL = "sana"` uses SANA.

Keep this folder next to `interface`. The search box in 01 needs `ipywidgets`.

# UNITS · engineering handoff

The [README](../README.md) is the user-facing install and launch guide. Run the uv commands from the `Speaking the token language` folder; run the test commands below from this `interface` folder. The app has no dependency on the parent repository. The web interface and the Python API share a generation layer.

## Boundaries

| Module | Responsibility |
| --- | --- |
| [api.py](units/api.py) | Public Workshop class for local and queued experiments |
| [remote.py](units/remote.py) | HTTP requests, idempotent submission, polling and PIL image retrieval |
| [checkpoints.py](units/checkpoints.py) | Exact model revisions and file list used by preparation, doctor and offline inference |
| [workshop_tokens.py](units/workshop_tokens.py) | CPU tokenizers, vocabulary search, alternative spellings and contextual validation |
| [workshop_models.py](units/workshop_models.py) | Frozen Generation input, GPU model cache, text and image inference |
| [sana_core.py](units/sana_core.py) | SANA Sprint framing, right padding and direct Gemma 2 conditioning |
| [workshop_results.py](units/workshop_results.py) | Exact job cache, output folders, PNG filenames and metadata |
| [workshop.py](units/workshop.py) | FastAPI routes, request validation, receipts and one GPU worker |
| [workshop_map.py](units/workshop_map.py) | Full-vocabulary cosine retrieval and estimated locations outside the map samples |
| [workshop_ui](units/workshop_ui) | Static HTML, JavaScript and CSS. No bundler |
| [workshop_tools.py](../python%20notebook/workshop_tools.py) | Notebook configuration, contact sheets and PNG export |

The editable source directory includes the notebooks and helper module. The wheel contains the units package, CLI, UI and two map datasets. Student workstations need just Pillow and a Python kernel when using the source folder and a shared host.

## Decisions to preserve

- Keep Text, Map, Prompt SDXL and Prompt SANA. Text uses Next token and Variable. Keep the generation settings fixed. The image sequence is authoritative. Never re-tokenize edited IDs before generation.
- Preserve native whitespace markers. Contextual split enumeration uses a spelling graph and pages through candidate paths with a decimal cursor. Each result must preserve the decoded full sequence. Continue past empty filtered pages.
- Map search leaves the overview, pan and zoom in place. The Gemma 2 overview has 5,594 sampled coordinates and CLIP has 6,425. Hollow marks estimate positions outside the sample. The UI shows eight neighbors. The underlying score uses native embedding vectors.
- The classroom has one serialized inference worker. The queue allows 64 requests and one in flight per student identifier. At most two same-model jobs can pass the oldest request. Lost responses use the same request ID. Receipts and the 128-entry result cache live only in memory.
- Use one server process per GPU. Multiple local notebook kernels would each load their own models. Prefer the queue on a shared machine.
- Do not commit generated outputs, notebook execution results, saved links, login files or downloaded weights. Change model pins, the manifest and map compatibility checks together.

## Repeatable checks

The host tests expect the prepared weights. Run direct GPU tests only with the host stopped. The local and queued smoke tests print the same prompt IDs, pixel digests and Gemma predictions for comparison.

```sh
uv lock --check
uv build --wheel
uv run --no-sync python -m unittest discover -s tests -v
uv run --no-sync python -m tests.smoke
```

With the server running, use a second terminal.

```sh
uv run --no-sync units tunnel --dry-run
uv run --no-sync python -m tests.smoke --server http://127.0.0.1:8761
```

Set `WORKSHOP_URL` to the server URL for `uv run --no-sync python tests/run_notebooks.py`. This executes notebooks without writing outputs into the source notebooks. It writes the sample token selection and a PNG to the working folder. Run in a clean checkout to avoid overwriting your own selection.

For browser tests install Node, Chrome and Playwright. Run `npm install --no-save --package-lock=false playwright` in a disposable copy. The scripts default to localhost port 8761 and accept WORKSHOP_URL. Run these on an idle host. The last two use real GPU jobs.

```sh
node tests/check_layout.cjs
node tests/check_map.cjs
node tests/check_studio.cjs
node tests/check_workshop.cjs
node tests/check_edits.cjs
node tests/check_participants.cjs
```

## Validation and remaining work

On 17 December 2026 a clean locked Windows environment used the existing Hugging Face model cache on an RTX 5090. Both four-image sequences reproduced the reference server’s eight pixel checksums, and the twelve top Gemma 4 IDs matched. All four notebooks ran against the shared queue in both the host and lightweight environments. The lightweight environment was checked for the absence of torch. Browser checks of the packaged server covered both maps, keyboard edits, direct dragging, split and merge, and viewport widths from 390 to 3840 px.

The earlier 15-browser rehearsal used the original host through Cloudflare. The final warm burst completed in 9.6 seconds and a cold run took 37.6 seconds. That test used one network and short prompts. The packaged tunnel command was dry-run against a live server. It did not create an additional public endpoint.

Still to verify on other machines are a fresh download into an empty model cache, Linux setup, RTX 3090 and A100 hardware, and an extended classroom session. The public interface has no application login, per-user file authorization or automatic retention policy. The temporary URL should only be shared with the workshop group.

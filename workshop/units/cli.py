"""Commands for a local GPU host. A public tunnel is an explicit, separate command."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen


def cloudflared():
    found = shutil.which("cloudflared")
    if found:
        return found
    for folder in (Path.home() / ".cloudflared", Path(os.getenv("ProgramFiles(x86)", ".")) / "cloudflared"):
        exe = folder / "cloudflared.exe"
        if sys.platform == "win32" and exe.is_file():
            return str(exe)
    return None


def tunnel(port, dry_run):
    address = f"http://127.0.0.1:{port}"
    exe = cloudflared()
    if not exe:
        raise SystemExit("Install cloudflared first. See the Cloudflare section in README.md.")
    try:
        with urlopen(address + "/classroom", timeout=5) as response:
            state = json.load(response)
        if not {"loaded", "waiting", "running", "mean_seconds"} <= state.keys():
            raise ValueError("Unexpected status format")
    except (OSError, ValueError, AttributeError) as error:
        raise SystemExit(f"No workshop at {address}. Start the server first.") from error
    command = [exe, "tunnel", "--url", address]
    if dry_run:
        print("Ready:", *command)
        return
    print("Public access enabled. Anyone with the URL can use your GPU. Ctrl+C stops sharing.", flush=True)
    try:
        raise SystemExit(subprocess.call(command))
    except KeyboardInterrupt:
        pass


def doctor():
    import torch
    from .checkpoints import FILES, missing
    print("Python", sys.version.split()[0], "· PyTorch", torch.__version__, "· CUDA", torch.version.cuda)
    healthy = torch.cuda.is_available()
    if healthy:
        free, total = torch.cuda.mem_get_info()
        print(f"{torch.cuda.get_device_name()} · {free/2**30:.1f} of {total/2**30:.1f} GiB free")
        if free < 12*2**30:
            print("Low free VRAM. Check for another GPU host before starting.")
    else:
        print("CUDA unavailable. Check your NVIDIA driver and the --extra host installation.")
    for repo in FILES:
        files = list(missing(repo))
        print(repo, "·", "ready" if not files else f"{len(files)} missing files, run units prepare")
        healthy &= not files
    print("cloudflared (optional) ·", cloudflared() or "missing")
    if not healthy:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(prog="units")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Download missing weights for the pinned model revisions")
    commands.add_parser("doctor", help="Check CUDA, local files and optional cloudflared")
    host = commands.add_parser("serve", help="Run the four-tab workshop on loopback")
    host.add_argument("--warmup", action="store_true", help="Load the models before opening the server")
    host.add_argument("--single", action="store_true", help="Keep only one model resident")
    public = commands.add_parser("tunnel", help="Share an existing workshop via a temporary public URL")
    public.add_argument("--dry-run", action="store_true", help="Check the target without publishing")
    for item in (host, public):
        item.add_argument("--port", type=int, default=os.getenv("WORKSHOP_PORT", "8761"))
    args = parser.parse_args()
    if hasattr(args, "port") and not 1 <= args.port <= 65535:
        parser.error("Use a port between 1 and 65535.")
    if args.command == "tunnel":
        return tunnel(args.port, args.dry_run)
    try:
        if args.command == "prepare":
            from .checkpoints import prepare
            return prepare()
        if args.command == "doctor":
            return doctor()
        if args.warmup:
            os.environ["WORKSHOP_WARMUP"] = "1"
        if args.single:
            os.environ["WORKSHOP_SINGLE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        from .workshop import serve
        serve(args.port)
    except ModuleNotFoundError as e:
        raise SystemExit(f"Missing {e.name}. Run uv sync --locked --extra host.") from e
    except OSError as e:
        raise SystemExit(f"{e}. Check the model cache and run units doctor.") from e

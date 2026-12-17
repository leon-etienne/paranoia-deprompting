"""Run with python -m tests.smoke after preparing the host, or pass --server URL."""
import argparse
from hashlib import sha256
import sys

from units import Workshop


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", help="Use the classroom queue instead of direct local inference")
    args = parser.parse_args()
    for model, side in (("xl", 512), ("sana", 1024)):
        ws = Workshop(model, server=args.server)
        ids = ws.encode("a red moon")
        alt = next(ws.spellings(ids, 1))
        assert alt != ids and ws.decode(alt) == ws.decode(ids)
        assert ws.search("#" + str(ids[1]))[0][0] == ids[1]
        assert len(ws.related(ids[1])) == 8
        images = ws.generate(alt)
        assert len(images) == 4 and all(image.size == (side, side) for image in images)
        print(model, alt, [sha256(im.tobytes()).hexdigest()[:16] for im in images], flush=True)
    options = ws.next_tokens("The sky was")
    assert len(options) == 12
    print("Gemma 4 top IDs", [i for _, i, _ in options], flush=True)
    assert len(ws.variable("A [Variable] sky", ["gold", "silver"], 6)) == 2
    if args.server:
        assert "torch" not in sys.modules
    else:
        assert "units.workshop" not in sys.modules


if __name__ == "__main__":
    main()

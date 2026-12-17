"""Tests for the public entry point and the thin, dependency-light client."""
import json
from unittest import TestCase
from unittest.mock import patch
from PIL import Image

from units import Workshop
from units.remote import Remote
from units import workshop_models as core


class WorkshopAPI(TestCase):
    def test_examples(self):
        for model in ("xl", "sana"):
            ws = Workshop(model)
            ids = ws.encode("a red moon")
            self.assertEqual(ws.search("#" + str(ids[1])), [(ids[1], ws.pieces(ids)[1])])
            self.assertTrue(ws.split(ids[1]))
            alt = next(ws.spellings(ids, 1))
            self.assertNotEqual(ids, alt)
            self.assertEqual(ws.decode(ids), ws.decode(alt))

    def test_exact_generation_request(self):
        ws = Workshop("xl")
        sequence = [320, 515, 323, 3293]
        with patch.object(core, "generate", return_value=[Image.new("RGB",(4,4)) for _ in range(4)]) as call:
            images = ws.generate(sequence)
        self.assertEqual(call.call_args.args[0].ids, tuple(sequence))
        for seed, image in enumerate(images, 42):
            self.assertEqual(json.loads(image.info["ids"]), sequence)
            self.assertEqual(int(image.info["seed"]), seed)

    def test_start_seed(self):
        ws = Workshop("sana")
        with patch.object(core, "generate", return_value=[Image.new("RGB",(4,4)) for _ in range(4)]) as call:
            images = ws.generate([1], seed=0)
        self.assertEqual(call.call_args.args[0].seed, 0)
        self.assertEqual([im.info["seed"] for im in images], ["0","1","2","3"])
        ws = Workshop("xl", server="http://127.0.0.1:8761")
        with patch.object(Remote, "submit", return_value={"images":[]}) as submit:
            ws.generate([1], seed=9)
            submit.assert_called_once_with(kind="xl", ids=[1], seed=9)
            for bad in (-1, 2**32-3, True, 0.5):
                with self.assertRaises((ValueError,TypeError)):
                    ws.generate([1], seed=bad)
            self.assertEqual(submit.call_count, 1)

    def test_limit_before_submission(self):
        for model, limit in (("xl", 75), ("sana", 299)):
            ws = Workshop(model, server="http://127.0.0.1:8761")
            with patch.object(Remote, "submit") as submit:
                with self.assertRaises(ValueError):
                    ws.generate([1] * (limit + 1))
                with self.assertRaises(TypeError):
                    ws.generate("red moon")
                submit.assert_not_called()

    def test_remote_pages_use_absolute_cursor(self):
        ws = Workshop("xl", server="http://127.0.0.1:8761")
        with patch.object(Remote, "request", side_effect=[
            {"rows": [], "total": "18", "next": "16"},
            {"rows": [[[515, 323], ["re", "d</w>"]]], "total": "18", "next": "18"},
        ]) as call:
            self.assertEqual(list(ws.spellings([320, 736], 1)), [[320, 515, 323]])
            self.assertEqual(call.call_args.args[1]["offset"], "16")

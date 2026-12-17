"""CPU-only regression tests. Token tests use the locally installed workshop vocabularies."""
from collections import deque
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image
import torch

from units import workshop as api
from units import workshop_models as core
from units import workshop_results as output
from units import workshop_export as export
from units.workshop_tokens import decode, spellings, tokenizer


class WorkshopChecks(unittest.TestCase):
    def test_scheduling_bounds(self):
        jobs = deque((i, core.Generation(k)) for i,k in enumerate(["sana","xl","xl","xl"]))
        bypasses = 0
        order = []
        while jobs:
            bypasses = api.take_next(jobs, {"xl"}, "xl", bypasses)
            order.append(jobs.popleft()[0])
        self.assertEqual(order, [1,2,0,3])
        jobs = deque((i, core.Generation(k)) for i,k in enumerate(["sana","xl"]))
        api.take_next(jobs, {"xl","sana"}, "xl", 0)
        self.assertEqual(jobs[0][0], 0)

    def test_residency(self):
        gib = 2**30
        for total, free, expected in [(24,8,["xl"]), (32,15,["sana","xl"]), (40,22,["sana","xl"])]:
            readings = [(free*gib,total*gib), ((free+8)*gib,total*gib)]
            with patch.dict(core.models, {"sana":1,"xl":2}, clear=True), \
                 patch.dict(core.os.environ, {"WORKSHOP_SINGLE":"0"}), \
                 patch.object(torch.cuda, "empty_cache"), \
                 patch.object(torch.cuda, "mem_get_info", side_effect=readings):
                core.make_room("text")
                self.assertEqual(list(core.models), expected)

    def test_oom_retry_is_bounded(self):
        with patch.object(core, "release") as release, patch.object(core,"render") as render:
            render.side_effect = [torch.cuda.OutOfMemoryError(), ["ok"]]
            self.assertEqual(core.generate(core.Generation("xl")), ["ok"])
            release.assert_called_once()
            render.side_effect = torch.cuda.OutOfMemoryError()
            with self.assertRaisesRegex(ValueError, "GPU memory"):
                core.generate(core.Generation("sana"))
            self.assertEqual(render.call_count, 4)

    def test_context_and_page_boundaries(self):
        for model in ("xl","sana"):
            t = tokenizer(model)
            for prompt in ("a red moon", "glass hills", "café au lait", "rain  空"):
                ids = t.encode(prompt, add_special_tokens=False)
                before = decode(model, ids)
                for j in range(len(ids)):
                    offset = 0
                    seen = set()
                    for _ in range(3):
                        page = spellings(model, ids, j, offset)
                        for path, labels in page["rows"]:
                            self.assertNotIn(tuple(path), seen)
                            seen.add(tuple(path))
                            self.assertEqual(t.convert_ids_to_tokens(path), labels)
                            self.assertEqual(decode(model, ids[:j]+path+ids[j+1:]), before)
                        offset = int(page["next"])
                        if offset >= int(page["total"]):
                            break
            original = t.encode("a red moon", add_special_tokens=False)
            split = spellings(model,original,1,0)["rows"][0][0]
            updated = original[:1]+split+original[2:]
            merges = spellings(model,updated,1,0)["merges"]
            self.assertIn([1, original[1],t.convert_ids_to_tokens(original[1])], merges)

    def test_unverified_spelling_is_dropped(self):
        with patch("units.workshop_tokens.inspect",return_value={"rows":[[[320,320],["a","a"]]]}):
            self.assertFalse(spellings("xl",[736],0,0)["rows"])

    def test_exact_cache_and_export(self):
        ids = tuple(tokenizer("xl").encode("blue ocean",add_special_tokens=False))
        job = core.Generation("xl",ids=ids)
        images = [Image.new("RGB",(8,8)) for _ in range(4)]
        with tempfile.TemporaryDirectory() as temp, patch.object(output,"OUT",Path(temp)), \
             patch.object(export,"OUT",Path(temp)), patch.dict(output._cache,clear=True), \
             patch.object(output,"generate",return_value=images) as generate:
            first = output.run(job)
            self.assertEqual(first,output.run(job))
            generate.assert_called_once()
            split = spellings("xl",list(ids),0,0)["rows"][0][0]
            second = output.run(replace(job,ids=tuple(split)+ids[1:]))
            self.assertEqual(first["decoded"],second["decoded"])
            self.assertNotEqual(first["images"],second["images"])
            self.assertEqual(generate.call_count,2)
            custom = output.run(replace(job,seed=9))
            self.assertEqual(generate.call_count,3)
            self.assertEqual(custom["seed"],9)
            self.assertNotEqual(first["images"],custom["images"])
            self.assertTrue(custom["images"][0][1].endswith("_xl_9.png"))
            key, filename = first["images"][0]
            archive = export.bundle(export.Bundle(runs=[key,custom["images"][0][0]]))
            with ZipFile(BytesIO(archive.body)) as z:
                manifest, alternate = json.loads(z.read("experiment.json"))
                self.assertEqual([x["seed"] for x in alternate["images"]],[9,10,11,12])
                self.assertEqual(manifest["ids"],list(ids))
                self.assertEqual(manifest["decoded"],"blue ocean")
                self.assertEqual([x["seed"] for x in manifest["images"]],[42,43,44,45])
                with Image.open(BytesIO(z.read("run-1/"+filename))) as image:
                    self.assertEqual(image.info["decoded"],"blue ocean")
                    self.assertEqual(json.loads(image.info["ids"]),list(ids))
            (Path(temp)/key/filename).unlink()
            self.assertNotEqual(output.run(job)["images"], first["images"])

    def test_seed_limits(self):
        for kind in ("xl","sana"):
            fields = dict(student="test-student",kind=kind,ids=[1])
            self.assertEqual(api.Job(**fields).generation().seed,42)
            for seed in (0,2**32-4):
                self.assertEqual(api.Job(**fields,seed=seed).generation().seed,seed)
            for bad in (-1,2**32-3,True,0.5,"42"):
                with self.assertRaises(ValueError):
                    api.Job(**fields,seed=bad)

    def test_validate_before_queue(self):
        for bad in (dict(kind="xl",ids=[1]*76),dict(kind="next",text="blue "*600)):
            with self.assertRaises(api.HTTPException) as exc:
                api.enqueue(api.Job(student="test-student",**bad))
            self.assertEqual(exc.exception.status_code,422)
        self.assertFalse(api.pending)


if __name__ == "__main__":
    unittest.main()

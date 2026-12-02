import concurrent.futures
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from streamapd.runtime import case_path, check_run_config, run_cases, save_json


class ResumeTest(unittest.IsolatedAsyncioTestCase):
    async def test_score_only_and_dataset_digest_guard(self):
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(
                output=directory,
                benchmark="synthetic",
                checkpoint="test",
                model="test",
                judge_model=None,
                score_only=True,
                concurrency=2,
                shard=0,
                num_shards=1,
                limit=None,
                retry_errors=False,
            )
            cases = [{"id": "first", "task": "test", "target": "A"}, {"id": "missing", "task": "test", "target": "B"}]
            save_json(case_path(directory, "first"), {"id": "first", "correct": True})

            async def no_inference(*args):
                self.fail("score-only must not call inference")

            result = await run_cases(args, cases, no_inference, lambda rows: {"n": len(rows)})
            self.assertTrue(result["partial"])
            self.assertEqual(result["missing_cases"], ["missing"])
            self.assertEqual(result["scores"]["n"], 1)

            # Changing the annotation target under the same case ID is rejected.
            edited_cases = [{"id": "first", "task": "test", "target": "C"}, {"id": "missing", "task": "test", "target": "B"}]
            with self.assertRaisesRegex(ValueError, "another configuration"):
                await run_cases(args, edited_cases, no_inference, lambda rows: {})

            args.checkpoint = "another-checkpoint"
            with self.assertRaisesRegex(ValueError, "another configuration"):
                await run_cases(args, cases, no_inference, lambda rows: {})

    def test_concurrent_run_config_rejects_conflict(self):
        with TemporaryDirectory() as directory:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(check_run_config, directory, {"model": "m1"})
                f2 = pool.submit(check_run_config, directory, {"model": "m2"})
                outcomes = []
                for f in (f1, f2):
                    try:
                        f.result()
                        outcomes.append("ok")
                    except ValueError:
                        outcomes.append("rejected")
            self.assertEqual(sorted(outcomes), ["ok", "rejected"])
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["run_config.json"])


if __name__ == "__main__":
    unittest.main()

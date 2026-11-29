import unittest
from forgerl.benchmarks import public_task
from forgerl.benchmark_results import predictions,attach
class BenchmarkTests(unittest.TestCase):
    def test_projection(self):
        r=dict(instance_id="x",repo="a/b",base_commit="c",problem_statement="goal",patch="secret",test_patch="secret")
        self.assertEqual(set(public_task(r)),{"instance_id","repo","base_commit","problem_statement"})
    def test_rewards(self):
        r=dict(task_id="x",sample=0,policy="m",model_patch="diff",termination="finish")
        self.assertEqual(list(predictions([r],0))[0]["model_patch"],"diff")
        self.assertEqual(list(attach([r],{"resolved_ids":["x"],"completed_ids":["x"]},0))[0]["reward"],1)
        self.assertIsNone(list(attach([r],{"resolved_ids":[],"completed_ids":[]},0))[0]["reward"])

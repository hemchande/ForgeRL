import unittest
from forgerl.checkpoint_compare import compare
class CompareTests(unittest.TestCase):
    def test_paired(self):
        r=dict(task_id="x",sample=0,reward=0,base_commit="a",system="s",prompt="p",image="i")
        self.assertEqual(compare([r],[{**r,"reward":1}])["task_weighted_delta"],1)
        with self.assertRaises(ValueError): compare([r],[{**r,"reward":None}])
        with self.assertRaises(ValueError): compare([r],[{**r,"image":"other"}])

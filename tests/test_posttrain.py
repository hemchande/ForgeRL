import unittest
from forgerl.posttrain import examples
class TrainingTests(unittest.TestCase):
    def test_split_and_filter(self):
        row=dict(task_id="train",reward=1,termination="finish",system="system",prompt="goal",trace=[{"completion":"read","observation":{"source":"x"}},{"completion":"finish","observation":{}}])
        data=list(examples([row,{**row,"task_id":"heldout"},{**row,"reward":0}],{"train"},{"heldout"}))
        self.assertEqual(len(data),2)
        self.assertEqual(data[1][0][-1]["role"],"user")
        with self.assertRaises(ValueError):
            list(examples([row],{"train"},{"train"}))

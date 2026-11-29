import unittest
from forgerl.grpo import advantages
class GRPOTests(unittest.TestCase):
    def test_group(self):
        self.assertAlmostEqual(sum(advantages([0,1,1])),0)
        self.assertEqual(advantages([1,1]),[0,0])
        with self.assertRaises(ValueError): advantages([1])

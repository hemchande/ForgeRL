import unittest
from forgerl.user_simulator import UserSimulator
from forgerl.research_tasks import suite

class UserTests(unittest.TestCase):
    def test_reactive_turns(self):
        u=UserSimulator(next(suite()))
        self.assertIsNone(u.respond({"tool":"read"},{},0))
        self.assertIn("Requirement update",u.respond({"tool":"patch"},{"applied":True},1))
        self.assertIn("recover",u.respond({"tool":"execute"},{"error":"failed"},2))
        self.assertIn("confirm",u.respond({"tool":"finish"},{},3))
        self.assertIsNone(u.respond({"tool":"finish"},{},4))
        self.assertEqual(len(u.feedback),3)

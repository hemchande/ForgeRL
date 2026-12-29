import unittest
from forgerl.code_eval import registry, failure_index, record
from forgerl.code_rewards import aggregate
from forgerl.swebench_experiment import verification, paired, evaluate
from tempfile import TemporaryDirectory
from pathlib import Path
from forgerl.claude_code import parse_stream, cli_args
import json

def row():
    read={"action":{"tool":"execute","command":"cat solution.py"},"observation":{"exit":0,"stdout":"x=1"}}
    return {"episode_id":"one","task_id":"repo__example-1","sample":0,"termination":"finish",
            "trace":[read,read,{"action":{"tool":"execute","command":"pytest"},"observation":{"exit":1}}],
            "telemetry":{"tokens":120,"agent_ms":100}}

class RewardTests(unittest.TestCase):
    def records(self,status,partial=None):
        return registry.evaluate(row(),{"status":status,"partial_correctness":partial},{"tokens":100,"agent_ms":100})
    def test_gate(self):
        good=aggregate(self.records("passed"),"balanced_v1")
        bad=aggregate(self.records("failed",1.),"balanced_v1")
        self.assertGreaterEqual(good["terminal_reward"],.7)
        self.assertEqual(bad["terminal_reward"],.49)
        self.assertGreater(good["terminal_reward"],bad["terminal_reward"])
    def test_missing(self):
        r=aggregate(self.records("missing"),"balanced_v1")
        self.assertIsNone(r["terminal_reward"]); self.assertFalse(r["training_eligible"])
    def test_behavior(self):
        ev=self.records("passed")
        by={r["dimension"]:r for r in ev if r["scope"]=="trajectory"}
        self.assertEqual(by["tool_correctness"]["score"],1)
        self.assertEqual(by["retry_behavior"]["score"],.5)
        self.assertAlmostEqual(by["token_efficiency"]["score"],.8)
        self.assertIsNone(by["delegation_quality"]["score"])
        self.assertEqual(failure_index(ev+ev)["retry.redundant_read_candidate"]["count"],1)
    def test_productive_test_retries(self):
        x=row(); x["trace"]=[{"action":{"tool":"execute","command":"pytest"},"observation":{"exit":1}}]*2
        ev=registry.evaluate(x,{"status":"passed"},{"tokens":100,"agent_ms":100})
        self.assertNotIn("retry.redundant_read_candidate",failure_index(ev))
        self.assertIsNone(aggregate(ev,"balanced_v1")["terminal_reward"])
        self.assertIsNotNone(aggregate(ev,"efficiency_only_v1")["terminal_reward"])
    def test_reproducibility(self):
        ev=self.records("passed")
        self.assertEqual(aggregate(ev,"balanced_v1"),aggregate(ev,"balanced_v1"))
        self.assertNotEqual(aggregate(ev,"balanced_v1")["reward_id"],aggregate(ev,"binary_v1")["reward_id"])
    def test_verifier(self):
        x=row(); key=x["task_id"]
        report={"resolved_ids":[],"completed_ids":[key]}
        private={"instance_id":key,"FAIL_TO_PASS":json.dumps(["a","b"]),"PASS_TO_PASS":["c"]}
        detail={key:{"resolved":False,"tests_status":{"FAIL_TO_PASS":{"success":["a"],"failure":["b"]},"PASS_TO_PASS":{"success":["c"],"failure":[]}}}}
        v=verification(x,report,private,detail)
        self.assertAlmostEqual(v["partial_correctness"],.6)
        detail[key]["tests_status"]["FAIL_TO_PASS"]["failure"]=[]
        self.assertNotIn("partial_correctness",verification(x,report,private,detail))
        self.assertEqual(verification(x,{"resolved_ids":[],"completed_ids":[]})["status"],"missing")
    def test_claude(self):
        events=[{"type":"assistant","message":{"content":[{"type":"tool_use","id":"a","name":"Read","input":{"file_path":"x"}}]}},
                {"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"a","content":"x"}]}},
                {"type":"result","subtype":"success","is_error":False,"duration_ms":100,"usage":{"input_tokens":10,"output_tokens":5,"cache_read_input_tokens":20}}]
        result=parse_stream("\n".join(map(json.dumps,events)))
        self.assertEqual(result["trace"][0]["observation"]["content"],"x")
        self.assertEqual(result["telemetry"]["tokens"],35)
        self.assertEqual(result["unmatched_tools"],0)
        self.assertNotIn("--dangerously-skip-permissions",cli_args("model",4,1,"goal"))
        with self.assertRaises(ValueError): parse_stream("{}")
    def test_pairing(self):
        x={**row(),"base_commit":"a","image":"i","prompt":"p","policy":"m","max_steps":20,
           "harness":"forgerl","verification":{"status":"passed"}}
        y={**x,"harness":"claude_code","verification":{"status":"failed"}}
        self.assertEqual(paired([x],[y])["task_weighted_delta"],-1)
        self.assertFalse(paired([x],[{**y,"verification":{"status":"missing"}}])["complete"])
        with self.assertRaises(ValueError): paired([x],[{**y,"policy":"different"}])

    def test_artifact_flow(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            x={**row(),"base_commit":"a","image":"i","prompt":"p","policy":"m","max_steps":20,
               "harness":"forgerl","model_patch":"diff"}
            y={**x,"episode_id":"two","harness":"claude_code"}
            manifest={}
            for r in (x,y):
                h=r["harness"]
                (root/(h+".jsonl")).write_text(json.dumps({"instance_id":r["task_id"],"model_name_or_path":"m","model_patch":"diff"}))
                (root/(h+".json")).write_text(json.dumps({"resolved_ids":[r["task_id"]],"completed_ids":[r["task_id"]]}))
                manifest[h]={"0":{"predictions":h+".jsonl","report":h+".json"}}
            rows,ev,rewards=evaluate([x,y],manifest,{"tokens":100,"agent_ms":100},root=root)
            self.assertEqual(len(rows),2)
            self.assertEqual(paired(rows[:1],rows[1:])["task_weighted_delta"],0)
            self.assertEqual(len(rewards),10)
            self.assertTrue(ev)
            with self.assertRaises(ValueError):
                evaluate([{**x,"model_patch":"different"}],manifest,{},root=root)

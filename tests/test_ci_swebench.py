import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from forgerl.ci_swebench import checked_inputs
from forgerl.model_gateway import Limits
from forgerl.policy import ChatPolicy

class CiTests(unittest.TestCase):
    def test_request_scope_and_limit(self):
        limits=Limits("claude-fixed",2,100)
        valid={"model":"claude-fixed","max_tokens":50}
        self.assertFalse(limits.authorize("/v1/models",valid))
        self.assertFalse(limits.authorize("/v1/messages",{**valid,"model":"other"}))
        self.assertFalse(limits.authorize("/v1/messages",{**valid,"max_tokens":101}))
        self.assertFalse(limits.authorize("/v1/messages",{**valid,"tools":[{"type":"web_search"}]}))
        self.assertFalse(limits.authorize("/v1/messages",{**valid,"mcp_servers":[]}))
        self.assertTrue(limits.authorize("/v1/messages",valid))
        self.assertTrue(limits.authorize("/v1/messages/count_tokens",{"model":"claude-fixed"}))
        self.assertFalse(limits.authorize("/v1/messages",valid))
    def test_input_caps(self):
        args=SimpleNamespace(dataset_revision="a"*40,claude_version="2.1.257",model="claude-fixed",tasks=2,samples=1,steps=12)
        checked_inputs(args)
        for name,value in (("tasks",3),("steps",21),("dataset_revision","main"),("claude_version","latest"),("model","other")):
            with self.assertRaises(ValueError): checked_inputs(SimpleNamespace(**{**vars(args),name:value}))

class AnthropicPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_model_and_usage(self):
        import io
        payload={"model":"claude-fixed","content":[{"type":"text","text":'{"tool":"finish"}'}],
                 "usage":{"input_tokens":5,"output_tokens":3,"cache_read_input_tokens":4}}
        with patch.dict(os.environ,{"MODEL_PROTOCOL":"anthropic"}),patch("urllib.request.urlopen",return_value=io.BytesIO(json.dumps(payload).encode())) as url:
            action,raw,logprobs,usage=await ChatPolicy("claude-fixed","http://relay/v1/messages").act_with_metadata([{"role":"system","content":"s"},{"role":"user","content":"u"}],request_logprobs=False)
            self.assertEqual(action,{"tool":"finish"}); self.assertIsNone(logprobs); self.assertEqual(usage["total_tokens"],12)
            body=json.loads(url.call_args.args[0].data); self.assertEqual(body["system"],"s")
            self.assertEqual(body["messages"],[{"role":"user","content":"u"}])
        with patch.dict(os.environ,{"MODEL_PROTOCOL":"anthropic"}),patch("urllib.request.urlopen",return_value=io.BytesIO(json.dumps({**payload,"model":"other"}).encode())):
            with self.assertRaises(ValueError): await ChatPolicy("claude-fixed","http://relay/v1/messages").act_with_metadata([])

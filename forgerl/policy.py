"""OpenAI-compatible chat policy; never execute model code on the host."""
import json, os, urllib.request, asyncio

class ChatPolicy:
    def __init__(self, model, endpoint=None):
        self.model=model
        self.endpoint=endpoint or os.getenv('MODEL_URL','http://localhost:8000/v1/chat/completions')
    async def act(self, messages):
        action, content, logprobs, _ = await self.act_with_metadata(messages)
        return action, content, logprobs

    async def act_with_metadata(self, messages, *, request_logprobs=True):
        def call():
            if os.getenv("MODEL_PROTOCOL") == "anthropic":
                system="\n".join(m["content"] for m in messages if m["role"]=="system")
                body=json.dumps({"model": self.model, "system":system,
                    "messages":[m for m in messages if m["role"]!="system"],
                    "temperature":0.7,"max_tokens":1024}).encode()
                headers={"Content-Type":"application/json","anthropic-version":"2023-06-01"}
                with urllib.request.urlopen(urllib.request.Request(self.endpoint,body,headers),timeout=120) as response:
                    payload=json.load(response)
                if payload.get("model") != self.model: raise ValueError("served model mismatch")
                content="".join(b["text"] for b in payload.get("content",[]) if b.get("type")=="text")
                try: action=json.loads(content)
                except (ValueError,TypeError): action={"tool":"invalid"}
                usage=payload.get("usage",{})
                if all(k in usage for k in ("input_tokens","output_tokens")):
                    usage={**usage,"total_tokens":sum(usage.get(k,0) for k in ("input_tokens","output_tokens","cache_read_input_tokens","cache_creation_input_tokens"))}
                return action,content,None,usage
            body=json.dumps({'model':self.model,'messages':messages,'temperature':0.7,'max_tokens':1024,'logprobs':request_logprobs}).encode()
            headers={'Content-Type':'application/json'}
            if os.getenv('MODEL_API_KEY'): headers['Authorization']='Bearer '+os.environ['MODEL_API_KEY']
            with urllib.request.urlopen(urllib.request.Request(self.endpoint,body,headers),timeout=90) as response:
                payload=json.load(response)
                choice=payload['choices'][0]
            content=choice['message']['content']
            try: action=json.loads(content)
            except (ValueError,TypeError): action={'tool':'invalid'}
            return action,content,choice.get('logprobs'),payload.get('usage', {})
        return await asyncio.to_thread(call)

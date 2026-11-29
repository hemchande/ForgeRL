"""Small fixed-goal reward-filtered LoRA experiment on MBPP."""
import json,re,subprocess,tempfile,random
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import LoraConfig,get_peft_model

def verify(code,tests):
    with tempfile.TemporaryDirectory() as d:
        Path(d,"case.py").write_text(code+"\n"+"\n".join(tests))
        try:
            r=subprocess.run(["docker","run","--rm","--network","none","--memory","128m","--cpus","1","--pids-limit","32","--cap-drop","ALL","--security-opt","no-new-privileges","--read-only","-v",d+":/case:ro","python:3.11-slim","python","-B","/case/case.py"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30)
            return int(r.returncode==0)
        except subprocess.TimeoutExpired: return 0

def main():
    from huggingface_hub import HfApi
    torch.set_num_threads(2); torch.manual_seed(42)
    out=Path("finetune-results"); out.mkdir(exist_ok=False)
    model_id="Qwen/Qwen2.5-Coder-0.5B-Instruct"
    api=HfApi(); mr=api.model_info(model_id).sha; dr=api.dataset_info("google-research-datasets/mbpp").sha
    ds=load_dataset("google-research-datasets/mbpp","sanitized",revision=dr)
    train=list(ds["train"]); held=list(ds["test"]); rng=random.Random(42); rng.shuffle(train); rng.shuffle(held)
    train=train[:32]; held=held[:12]
    assert not {r["task_id"] for r in train}&{r["task_id"] for r in held}
    tok=AutoTokenizer.from_pretrained(model_id,revision=mr)
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=mr)
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    def prompt(r):
        return tok.apply_chat_template([{"role":"user","content":"Write only Python code to solve this task.\n"+r["prompt"]+"\nExample: "+r["test_list"][0]}],tokenize=True,add_generation_prompt=True,return_tensors="pt")
    def rollout(r,sample=False):
        model.eval(); p=prompt(r)
        with torch.no_grad(): ids=model.generate(p,max_new_tokens=192,do_sample=sample,**({"temperature":0.7,"top_p":0.95} if sample else {}),pad_token_id=tok.eos_token_id)
        raw=tok.decode(ids[0,p.shape[1]:],skip_special_tokens=True)
        match=re.search(r"```(?:python)?\s*([\s\S]*?)```",raw)
        code=match.group(1) if match else raw
        reward=verify(code,r["test_list"])
        return {"task_id":r["task_id"],"reward":reward,"completion":raw,"prompt_ids":p[0].tolist(),"action_ids":ids[0,p.shape[1]:].tolist()}
    def save(name,rows): (out/name).write_text(json.dumps(rows,indent=2))
    save("manifest.json",{"model":model_id,"model_revision":mr,"dataset_revision":dr,"train_ids":[r["task_id"] for r in train],"heldout_ids":[r["task_id"] for r in held],"seed":42})
    before=[rollout(r) for r in held]; save("before.json",before)
    traces=[rollout(r,True) for r in train for _ in range(2)]; save("training_rollouts.json",traces)
    good=[r for r in traces if r["reward"]]
    if not good: raise RuntimeError("no verified positive rollouts")
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-4)
    losses=[]; model.train()
    for epoch in range(2):
        for r in good:
            p,a=r["prompt_ids"],r["action_ids"]
            ids=torch.tensor([p+a]); labels=torch.tensor([[-100]*len(p)+a])
            opt.zero_grad(); loss=model(input_ids=ids,labels=labels).loss; loss.backward(); opt.step(); losses.append(float(loss.detach()))
    model.save_pretrained(out/"adapter"); save("losses.json",losses)
    after=[rollout(r) for r in held]; save("after.json",after)
    n=len(held); b=sum(r["reward"] for r in before); a=sum(r["reward"] for r in after)
    save("report.json",{"tasks":n,"before_pass":b,"after_pass":a,"delta":(a-b)/n,"verified_training_rollouts":len(good),"training_rollouts":len(traces),"optimizer_steps":len(losses),"newly_solved":[x["task_id"] for x,y in zip(after,before) if x["reward"]>y["reward"]],"regressions":[x["task_id"] for x,y in zip(after,before) if x["reward"]<y["reward"]]})
if __name__=="__main__": main()

"""Reward-filtered assistant-only SFT on successful rollout traces (not GRPO)."""
import argparse
import json
from pathlib import Path

def examples(rows, train_tasks, heldout_tasks):
    if not train_tasks or not heldout_tasks or train_tasks & heldout_tasks:
        raise ValueError("disjoint nonempty task splits required")
    for row in rows:
        if row["task_id"] not in train_tasks or row.get("reward")!=1 or row.get("termination")!="finish":
            continue
        messages=[{"role":"system","content":row["system"]},{"role":"user","content":row["prompt"]}]
        for step in row["trace"]:
            completion=step.get("completion")
            if not isinstance(completion,str) or not completion: break
            yield list(messages),completion
            messages.extend([{"role":"assistant","content":completion},{"role":"user","content":json.dumps(step["observation"])}])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("rollouts"); p.add_argument("--model",required=True)
    p.add_argument("--train-tasks",nargs="+",required=True); p.add_argument("--heldout-tasks",nargs="+",required=True)
    p.add_argument("--output",required=True); p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--max-length",type=int,default=2048)
    a=p.parse_args()
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,Trainer,TrainingArguments
    from datasets import Dataset
    torch.manual_seed(42)
    rows=[json.loads(line) for line in Path(a.rollouts).read_text().splitlines() if line.strip()]
    tok=AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    records=[]
    for prompt,completion in examples(rows,set(a.train_tasks),set(a.heldout_tasks)):
        prefix=tok.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True)
        full=tok.apply_chat_template(prompt+[{"role":"assistant","content":completion}],tokenize=True,add_generation_prompt=False)
        if full[:len(prefix)]!=prefix or len(full)>a.max_length or len(full)<=len(prefix): continue
        records.append({"input_ids":full,"attention_mask":[1]*len(full),"labels":[-100]*len(prefix)+full[len(prefix):]})
    if not records: raise ValueError("no usable successful training examples")
    def collate(batch):
        n=max(len(x["input_ids"]) for x in batch)
        return {k:torch.tensor([x[k]+[pad]*(n-len(x[k])) for x in batch]) for k,pad in (("input_ids",tok.pad_token_id),("attention_mask",0),("labels",-100))}
    model=AutoModelForCausalLM.from_pretrained(a.model)
    args=TrainingArguments(output_dir=a.output,per_device_train_batch_size=1,gradient_accumulation_steps=4,num_train_epochs=a.epochs,learning_rate=2e-5,report_to=[],seed=42,save_strategy="no",logging_steps=1)
    trainer=Trainer(model=model,args=args,train_dataset=Dataset.from_list(records),data_collator=collate)
    result=trainer.train()
    trainer.save_model(a.output); tok.save_pretrained(a.output)
    Path(a.output,"training_manifest.json").write_text(json.dumps({"base_model":a.model,"train_tasks":a.train_tasks,"heldout_tasks":a.heldout_tasks,"examples":len(records),"metrics":result.metrics},indent=2))
if __name__=="__main__": main()

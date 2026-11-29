"""Exact-token generation and single group optimizer update."""
import torch
from .grpo import advantages,loss

@torch.no_grad()
def generate_action(model,tokenizer,messages,max_new_tokens=256):
    model.eval()
    prompt=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors="pt").to(next(model.parameters()).device)
    result=model.generate(prompt,do_sample=True,temperature=1.,top_p=1.,top_k=0,max_new_tokens=max_new_tokens,return_dict_in_generate=True,output_scores=True,pad_token_id=tokenizer.eos_token_id)
    ids=result.sequences[0,prompt.shape[1]:]
    old=[float(s[0].float().log_softmax(-1)[t]) for s,t in zip(result.scores,ids)]
    return {"prompt_ids":prompt[0].tolist(),"action_ids":ids.tolist(),"old_logprobs":old,"completion":tokenizer.decode(ids,skip_special_tokens=True)}

def score(model,action):
    p,a=action["prompt_ids"],action["action_ids"]
    if not p or not a or len(a)!=len(action["old_logprobs"]): raise ValueError("invalid action tokens")
    ids=torch.tensor([p+a],device=next(model.parameters()).device)
    logits=model(input_ids=ids).logits[0,len(p)-1:-1].float()
    return logits.log_softmax(-1).gather(-1,ids[0,len(p):,None]).squeeze(-1)

def update(model,reference,optimizer,episodes,beta=.01):
    if model is reference or len({e["task_id"] for e in episodes})!=1: raise ValueError("invalid reference or mixed objectives")
    adv=advantages([e["reward"] for e in episodes])
    model.eval(); reference.eval(); optimizer.zero_grad()
    total=0.
    for episode,a in zip(episodes,adv):
        current=[]; old=[]; ref=[]
        for action in episode["actions"]:
            current.append(score(model,action))
            old.extend(action["old_logprobs"])
            with torch.no_grad(): ref.append(score(reference,action))
        if not current: raise ValueError("empty episode")
        cur=torch.cat(current)[None,:]
        objective=loss(cur,torch.tensor(old,device=cur.device)[None,:],torch.cat(ref).to(cur.device)[None,:],torch.ones_like(cur),torch.tensor([a],device=cur.device),beta=beta)
        (objective/len(episodes)).backward()
        total+=float(objective.detach())/len(episodes)
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    optimizer.step()
    return total

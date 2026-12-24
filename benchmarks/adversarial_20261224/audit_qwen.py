import os, json, math, time, hashlib, tempfile, statistics
from pathlib import Path
import torch, numpy as np
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from engramer import EngramAdapter,OnlineMemory
from engramer.intermediate import intermediate_memory
torch.set_num_threads(6)
torch.manual_seed(42)
OUT={}
def save(k,v):
    OUT[k]=v
    Path('qwen_results.json').write_text(json.dumps(OUT,indent=2,ensure_ascii=False,default=lambda x:sorted(x) if isinstance(x,set) else str(x)))
    print(k,str(v)[:1600],flush=True)
def model_hash(m):
    h=hashlib.sha256()
    for k,p in m.named_parameters():
        h.update(k.encode());h.update(p.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
tok=AutoTokenizer.from_pretrained(os.environ.get('ENGRAM_AUDIT_MODEL', 'qwen'),local_files_only=True)
t=time.perf_counter()
m,loading=Qwen3_5ForConditionalGeneration.from_pretrained(os.environ.get('ENGRAM_AUDIT_MODEL', 'qwen'),local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
m.eval()
assert not loading.get('missing_keys'),loading
assert not loading.get('mismatched_keys'),loading
print('loaded',time.perf_counter()-t,loading,flush=True)
vocab=len(tok)
save('environment',dict(model='Qwen/Qwen3.5-0.8B',revision='2fc06364715b967f1860aea9cf38778875588b17',torch=torch.__version__,device='cpu',dtype='bfloat16',vocab=vocab,loading_info=loading,parameters=sum(p.numel() for p in m.parameters()),model_sha256=model_hash(m)))
@torch.inference_mode()
def scores(ids,last=True):
    x=torch.tensor(ids,dtype=torch.long).unsqueeze(0)
    y=m(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1 if last else 0).logits[0].float()
    return y[-1] if last else y
# S7 actual model hook interface.
try:
    layer=next(v for k,v in m.named_modules() if k.endswith('language_model.layers.0'))
    p=tok.encode('The badge for office 042 is',add_special_tokens=False)
    a=EngramAdapter.fit([p+[tok.encode(' red',add_special_tokens=False)[0]]],vocab_size=vocab)
    with intermediate_memory(m,a,layer):
        s=scores(p)
    result={'ok':True,'shape':list(s.shape)}
except Exception as e:
    result={'ok':False,'type':type(e).__name__,'message':str(e)}
save('S7_actual_qwen',{'config_type':type(m.config).__name__,'top_use_cache':hasattr(m.config,'use_cache'),'text_use_cache':hasattr(m.config.text_config,'use_cache'),'actual_hook':result})
# S1: same raw prompt, true fixed model scores, repeated one-token feedback.
prompts=[
    "At the edge of a quiet forest, the traveler saw a",
    "The scientist opened the notebook and wrote down",
    "On Sunday morning, the baker prepared fresh",
    "When the rain stopped, the children went outside to",
    "For a simple lunch, the cook chose to serve",
    "The train arrived late because of",
    "Inside the old library, the librarian found a",
    "The tiny boat drifted toward",
    "After the first race, the runner decided to",
    "The student answered the question by saying",
    "The unexpected result caused the team to",
    "The musician listened carefully and then played",
]
ids=[tok.encode(p,add_special_tokens=False) for p in prompts]
base=torch.stack([scores(q)[:vocab] for q in ids])
assert torch.isfinite(base).all()
suffix=torch.tensor([x[-5:] for x in ids])
specs={'no_update':0.0,'default_feedback':1.0,'weak_feedback':0.3}
traces=[]
with tempfile.TemporaryDirectory() as tmp:
    for seed in [101,203,307]:
        for name,strength in specs.items():
            with OnlineMemory.create(Path(tmp)/f'{seed}_{name}',vocab_size=vocab) as memory:
                draws=[];first=None
                for rnd in range(10):
                    z=base if strength==0 else memory.logits_processor(strength=strength)(suffix,base)
                    pr=z.softmax(-1); logpr=z.log_softmax(-1)
                    ent=(-(pr*logpr).sum(-1)).mean().item()
                    gen=torch.Generator(device='cpu').manual_seed(seed*1000+rnd)
                    sample=torch.multinomial(pr,1,generator=gen).squeeze(1)
                    if first is None:first=sample.clone()
                    draws.append(sample.tolist())
                    traces.append(dict(seed=seed,arm=name,round=rnd,entropy_nats=ent,first_repeat=(sample==first).float().mean().item(),first_prob=pr.gather(1,first[:,None]).mean().item(),tokens=sample.tolist(),texts=[tok.decode([i]) for i in sample.tolist()]))
                    if strength>0:memory.update([q+[int(t)] for q,t in zip(ids,sample)])
                distinct=np.mean([len(set(row)) for row in zip(*draws)])
                print('S1',seed,name,'mean unique/10',distinct,'end_entropy',ent,flush=True)
save('S1',{'prompts':prompts,'rounds':10,'seeds':[101,203,307],'traces':traces,'note':'One token sampled from genuine frozen model logits; no full sequence generation. Shared fixed prompts, identical seed per arm and round.'})
# S2: actual next-token holdout on TinyShakespeare, no tuning on validation.
data=Path(os.environ.get("ENGRAM_AUDIT_CORPUS", "tinyshakespeare.txt")).read_bytes()
tokens=tok.encode(data.decode('utf-8'),add_special_tokens=False)
# contiguous beginning and held-out tail, 20k training tokens; deterministic last 8*128 targets.
train=tokens[:20000]
hold=tokens[-(8*128+1):]
assert len(train)==20000 and len(hold)==1025
docs=[train[i:i+128] for i in range(0,len(train),128)]
methods=[('default',2,1,1.0),('longer',4,1,1.0),('guarded',4,2,.3)]
arms={}
with tempfile.TemporaryDirectory() as tmp:
    for name,min_order,min_count,strength in methods:
        mem=OnlineMemory.create(Path(tmp)/name,vocab_size=vocab,min_order=min_order,max_order=5,min_count=min_count)
        t=time.perf_counter();mem.update(docs);elapsed=time.perf_counter()-t
        arms[name]=(mem,strength)
        print('S2 trained',name,mem.num_contexts,elapsed,flush=True)
    rows=[];base_name='base'
    for w in range(8):
        seq=hold[w*128:w*128+129]
        z=scores(seq[:-1],last=False)
        # evaluate positions after first five context tokens, same position mask all conditions
        z=z[4:128,:]; labels=torch.tensor(seq[5:129])
        suffixes=torch.tensor([seq[i-4:i+1] for i in range(4,128)])
        base_nll=torch.nn.functional.cross_entropy(z,labels,reduction='none')
        base_top=z.argmax(-1)
        rows.append(dict(window=w,arm='base',n=len(labels),nll=base_nll.tolist(),changed=[False]*len(labels),matched=[False]*len(labels),correct=(base_top==labels).tolist()))
        for name,(mem,strength) in arms.items():
            new=mem.logits_processor(strength=strength)(suffixes,z)
            nl=torch.nn.functional.cross_entropy(new,labels,reduction='none')
            matched=[bool(mem.lookup(s)) for s in suffixes.tolist()]
            rows.append(dict(window=w,arm=name,n=len(labels),nll=nl.tolist(),changed=(new.argmax(-1)!=base_top).tolist(),matched=matched,correct=(new.argmax(-1)==labels).tolist()))
        print('S2 window',w,'base',base_nll.mean().item(),flush=True)
    summary={}
    for name in ['base',*arms]:
        a=[r for r in rows if r['arm']==name]
        summary[name]={'n':sum(r['n'] for r in a),'nll':np.mean([x for r in a for x in r['nll']]).item(),'flips':sum(sum(r['changed']) for r in a),'matches':sum(sum(r['matched']) for r in a),'correct':sum(sum(r['correct']) for r in a)}
        if name in arms:summary[name]['contexts']=arms[name][0].num_contexts
    for mem,_ in arms.values():mem.close()
save('S2',{'data_sha256':hashlib.sha256(data).hexdigest(),'train_tokens':len(train),'holdout_tokens':len(hold),'fixed_eval_targets':8*124,'methods':methods,'summary':summary,'rows':rows,'note':'Nonoverlapping contiguous train prefix and heldout suffix, 8 windows reset context, ignore first 4 prediction targets per window. Pretraining overlap unknown.'})
save('weight_hash_after',model_hash(m))

import os
import json, hashlib, time, tempfile
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration
from engramer import OnlineMemory, EngramAdapter, intermediate_memory
torch.set_num_threads(6)
tok=AutoTokenizer.from_pretrained(os.environ.get('ENGRAM_AUDIT_MODEL', 'qwen'),local_files_only=True)
m=Qwen3_5ForConditionalGeneration.from_pretrained(os.environ.get('ENGRAM_AUDIT_MODEL', 'qwen'),local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval()
vocab=len(tok)
@torch.inference_mode()
def scores(ids,last=False):
    x=torch.tensor([ids],dtype=torch.long)
    z=m(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1 if last else 0).logits[0].float()
    return z[-1] if last else z

results={}
# On live Qwen (patched import), test the repaired hook with explicit use_cache=False.
layer=next(v for k,v in m.named_modules() if k.endswith('language_model.layers.0'))
q=tok.encode('The badge for office 042 is',add_special_tokens=False)
fact=q+[tok.encode(' red',add_special_tokens=False)[0]]
a=EngramAdapter.fit([fact],vocab_size=vocab)
before=scores(q,True)
with intermediate_memory(m,a,layer,strength=0):
    zero=scores(q,True)
with intermediate_memory(m,a,layer,strength=1):
    output=scores(q,True)
after=scores(q,True)
results['S7']={'finite':bool(torch.isfinite(output).all()),'zero_identical':bool(torch.equal(zero,before)),'after_identical':bool(torch.equal(after,before)),'max_delta':float((output-before).abs().max())}
print('patched S7',results['S7'],flush=True)
# Fresh, prespecified holdout, disjoint from original audit tail, same training prefix.
data=Path(os.environ.get("ENGRAM_AUDIT_CORPUS", "tinyshakespeare.txt")).read_bytes()
tokens=tok.encode(data.decode('utf8'),add_special_tokens=False)
train=tokens[:20000]
hold=tokens[200000:201025]
assert len(hold)==1025 and 201025<len(tokens)-1025
documents=[train[i:i+128] for i in range(0,len(train),128)]
rows=[]
with tempfile.TemporaryDirectory() as tmp:
    default=OnlineMemory.create(Path(tmp)/'default',vocab_size=vocab)
    guarded=OnlineMemory.create_guarded(Path(tmp)/'guarded',vocab_size=vocab)
    default.update_batched(documents,batch_documents=64)
    guarded.update_batched(documents,batch_documents=64)
    for w in range(8):
        seq=hold[w*128:w*128+129]
        base=scores(seq[:-1])[4:128]
        labels=torch.tensor(seq[5:129])
        suffix=torch.tensor([seq[i-4:i+1] for i in range(4,128)])
        for name,mem,proc in [('base',None,None),('default',default,default.logits_processor()),('guarded',guarded,guarded.guarded_logits_processor())]:
            z=base if proc is None else proc(suffix,base)
            nll=torch.nn.functional.cross_entropy(z,labels,reduction='none')
            rows.append(dict(window=w,arm=name,nll=nll.tolist(),correct=(z.argmax(-1)==labels).tolist(),flips=(z.argmax(-1)!=base.argmax(-1)).tolist(),matched=[bool(mem.lookup(s)) for s in suffix.tolist()] if mem is not None else [False]*len(labels)))
        print('fresh holdout window',w,flush=True)
    default.close();guarded.close()
summary={}
for name in ['base','default','guarded']:
    a=[r for r in rows if r['arm']==name]
    summary[name]=dict(n=sum(len(r['nll']) for r in a),nll=float(np.mean([x for r in a for x in r['nll']])),flips=sum(sum(r['flips']) for r in a),correct=sum(sum(r['correct']) for r in a),matches=sum(sum(r['matched']) for r in a))
results['S2_fresh']={'holdout_offset':200000,'train_tokens':20000,'data_sha256':hashlib.sha256(data).hexdigest(),'summary':summary,'rows':rows}
print('S2 fresh',summary,flush=True)
# Known synthetic registrations (not novel QA generalization).
questions=[f'The official badge color registered for the office number {number} is' for number in (83,104,129,166,201,245,309,347,411,463,516,579)]
colors=[' red',' blue',' green',' yellow']*3
docs=[]; qs=[]; targets=[]
for q,c in zip(questions,colors):
    qi=tok.encode(q,add_special_tokens=False);full=tok.encode(q+c,add_special_tokens=False)
    assert full[:-1]==qi,(q,c,full,qi)
    qs.append(qi);targets.append(full[-1]);docs.append(full)
with tempfile.TemporaryDirectory() as tmp:
    a=OnlineMemory.create(Path(tmp)/'default',vocab_size=vocab)
    b=OnlineMemory.create_guarded(Path(tmp)/'guarded',vocab_size=vocab)
    a.update(docs*2)
    known={tuple(x) for x in docs}
    # Example independent verifier: only the pre-existing registry's known facts.
    # Contradicting samples are rejected; do not interpret this as autonomous truth verification.
    wrong=[q+[targets[(i+1)%len(targets)]] for i,q in enumerate(qs)]
    accepted,rejected=b.update_verified(docs*2+wrong,verifier=lambda seq:seq in known)
    values=[]
    for q,target in zip(qs,targets):
        z=scores(q,True).unsqueeze(0); x=torch.tensor([q])
        for name,output in [('base',z),('default',a.logits_processor()(x,z)),('guarded',b.guarded_logits_processor()(x,z))]:
            values.append(dict(arm=name,target=target,top_id=int(output.argmax(-1)),correct=int(output.argmax(-1))==target,prob=float(output.softmax(-1)[0,target])))
    a.close();b.close()
results['known_facts']={'questions':questions,'accepted':accepted,'rejected':rejected,'n':len(qs),'rows':values,'summary':{k:{'correct':sum(r['correct'] for r in values if r['arm']==k),'mean_prob':float(np.mean([r['prob'] for r in values if r['arm']==k]))} for k in ('base','default','guarded')}}
print('known facts',results['known_facts']['summary'], 'verified',accepted,rejected,flush=True)
Path('patched_results.json').write_text(json.dumps(results,indent=2))

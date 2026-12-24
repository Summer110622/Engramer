import json, os, tempfile, time, threading, hashlib, statistics, tracemalloc, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, AutoTokenizer, AutoConfig, GPT2Config, GPT2LMHeadModel
from engramer import EngramAdapter, SSDMemory, OnlineMemory, PromptIndex, MiniLMEncoder
from engramer.ssd import save_ssd
from engramer.retrieval import _split
from engramer.semantic import _contains, _NEGATION
from engramer.adapter import _vocab_hash
from engramer.intermediate import intermediate_memory
torch.set_num_threads(4)
R={}
def record(key, value):
    R[key]=value
    print(key,json.dumps(value,ensure_ascii=False),flush=True)
    Path("component_results.json").write_text(json.dumps(R,ensure_ascii=False,indent=2))
def capture(f):
    try: return {"ok":True,"value":f()}
    except Exception as e: return {"ok":False,"exception":type(e).__name__,"message":str(e)}
def threaded(f):
    with ThreadPoolExecutor(1) as pool: return pool.submit(lambda:capture(f)).result()
with tempfile.TemporaryDirectory() as tmp:
    t=Path(tmp)
    a=EngramAdapter.fit([[1,2,3]]*4,vocab_size=10)
    save_ssd(a,t/'ssd')
    with SSDMemory(t/'ssd') as mem:
        cross=threaded(lambda:mem.lookup([1,2]))
        cfg=GPT2Config(vocab_size=10,n_layer=1,n_head=1,n_embd=8,n_positions=16,pad_token_id=0,eos_token_id=None,bos_token_id=None)
        m=GPT2LMHeadModel(cfg).eval()
        def generation(memory):
            with torch.no_grad(): return m.generate(torch.tensor([[1,2]]),max_new_tokens=1,do_sample=False,logits_processor=[memory.logits_processor()]).tolist()
        gen=threaded(lambda:generation(mem))
        def worker():
            with SSDMemory(t/'ssd') as separate: return generation(separate)
        good=threaded(worker)
    with OnlineMemory.create(t/'online',vocab_size=10) as o:
        o.update([[1,2,3]])
        online_lookup=threaded(lambda:o.lookup([1,2]))
        online_update=threaded(lambda:o.update([[1,2,4]]) is o)
    record("B1",{"cross_thread_lookup":cross,"cross_thread_generate":gen,"online_lookup":online_lookup,"online_update":online_update,"separate_worker_connection":good,"documented_one_connection_per_worker":True})
    vocab={w:i for i,w in enumerate("[PAD] [UNK] [BOS] badge room 42 is red green".split())}
    backend=Tokenizer(models.WordLevel(vocab,unk_token="[UNK]"))
    backend.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
    backend.post_processor=processors.TemplateProcessing(single="[BOS] $A",special_tokens=[("[BOS]",2)])
    toy=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token="[UNK]",pad_token="[PAD]",bos_token="[BOS]")
    class EncoderA(MiniLMEncoder):
        def __init__(self): pass
        def __call__(self,x): return np.tile([1.,0.],(len(x),1))
    class EncoderB(MiniLMEncoder):
        name="different/model";revision="different-revision"
        def __init__(self): pass
        def __call__(self,x): return np.tile([0.,1.],(len(x),1))
    x=EncoderA(); y=EncoderB()
    index=PromptIndex.fit(["badge room 42 is"],toy,encoder=x)
    index.save_pretrained(t/'index')
    original_match=index.match("badge room 42 is")
    restored=PromptIndex.from_pretrained(t/'index',tokenizer=toy,encoder=y)
    record("B2",{"source_fingerprint":x.fingerprint,"other_fingerprint":y.fingerprint,"other_name":y.name,"other_revision":y.revision,"wrong_encoder_reload_accepted":True,"original_match":original_match,"wrong_encoder_match":restored.match("badge room 42 is"),"synthetic_encoder":True})
    a=EngramAdapter.fit([[1,2,3]]+[[1,2,4]]*9,vocab_size=50,l1=.03)
    lookup=a.lookup([1,2])
    record("B3",{"lookup":lookup,"first":next(iter(lookup)),"max":max(lookup,key=lookup.get)})
    b=EngramAdapter.fit_texts(["badge room red"]*3,toy,min_order=2,max_order=5)
    # Explicit short calibration exposes missing lookup in BOS-prefixed sequence
    ids_raw=toy.encode("badge room",add_special_tokens=False)
    ids_default=toy.encode("badge room")
    # Default max_order can back off and still match, but model features see BOS.
    record("B4",{"toy_BOS_default":ids_default,"toy_no_special":ids_raw,"lookup_default":b.lookup(ids_default),"lookup_raw":b.lookup(ids_raw),"different_model_context":ids_raw!=ids_default})
    # S4: fixed preassigned sizes, synthetic uniformly sampled docs, no corpus generalization claim.
    rows=[]
    for n in [1000,10000,50000]:
        docs=np.random.default_rng(42).integers(1,248000,size=(n//50,50)).tolist()
        tracemalloc.start(); start=time.perf_counter()
        a=EngramAdapter.fit(docs,vocab_size=248000)
        fit_time=time.perf_counter()-start; peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
        with OnlineMemory.create(t/f"scale{n}",vocab_size=248000) as o:
            start=time.perf_counter();o.update(docs);update_time=time.perf_counter()-start
            same=all(o.lookup(d[:5])==a.lookup(d[:5]) for d in docs[:20])
            rows.append(dict(tokens=n,contexts=a.num_contexts,nnz=a.nnz,fit_sec=fit_time,python_peak_mib=peak/2**20,online_sec=update_time,db_mib=(t/f"scale{n}"/'engramer.sqlite3').stat().st_size/2**20,lookup_parity_sample=same))
            print("S4 scale",rows[-1],flush=True)
    record("S4",rows)
    tok=AutoTokenizer.from_pretrained(os.environ.get("ENGRAM_AUDIT_MODEL", "qwen"),local_files_only=True)
    qcfg=AutoConfig.from_pretrained(os.environ.get("ENGRAM_AUDIT_MODEL", "qwen"),local_files_only=True)
    p="The badge for office 042 is"
    train=[p+" red"]*4
    a=EngramAdapter.fit_texts(train,tok)
    raw=tok.encode(p,add_special_tokens=False)
    formatted=tok.apply_chat_template([{"role":"user","content":p}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
    if hasattr(formatted,"input_ids"): formatted=formatted.input_ids
    if isinstance(formatted,torch.Tensor): formatted=formatted.tolist()
    if formatted and isinstance(formatted[0],list): formatted=formatted[0]
    # isolate number-key failure: index exact semantics using a fixed synthetic encoder.
    idx=PromptIndex.fit([p],tok,encoder=lambda q:np.tile([1.,0.],(len(q),1)))
    contaminated=tok.apply_chat_template([{"role":"system","content":"Session 99. Answer briefly."},{"role":"user","content":p}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
    if hasattr(contaminated,"input_ids"):contaminated=contaminated.input_ids
    if isinstance(contaminated,torch.Tensor):contaminated=contaminated.tolist()
    if contaminated and isinstance(contaminated[0],list):contaminated=contaminated[0]
    decoded=tok.decode(contaminated,skip_special_tokens=True)
    record("S3",{"raw_tail":raw[-5:],"chat_tail":formatted[-5:],"raw_lookup":a.lookup(raw),"chat_lookup":a.lookup(formatted),"question_numbers":_split(p)[0],"decoded_chat_numbers":_split(decoded)[0],"explicit_question_match":idx.match(p),"implicit_decoded_match":idx.match(decoded),"Qwen_default_same_as_raw":tok.encode(p)==raw,"semantic_encoder_synthetic":True})
    ts=[]
    for _ in range(8):
        start=time.perf_counter();_vocab_hash(tok);ts.append(time.perf_counter()-start)
    record("S6",{"vocab_size":len(tok),"seconds":ts,"median_sec":statistics.median(ts),"safe_cache_requires_vocabulary_immutability":True})
    # B4 Qwen exact observed; S7 config existence and an actual tiny model hook with top-level config missing use_cache
    was=hasattr(m.config,"use_cache")
    if was: delattr(m.config,"use_cache")
    try:
        def hook_call():
            with intermediate_memory(m,EngramAdapter.fit([[1,2,3]],vocab_size=10),m.transformer.h[0]):
                with torch.no_grad():return list(m(input_ids=torch.tensor([[1,2]]),use_cache=False).logits.shape)
        e=capture(hook_call)
    finally:
        if was: m.config.use_cache=True
    record("S7",{"qwen_config_type":type(qcfg).__name__,"qwen_top_has_use_cache":hasattr(qcfg,"use_cache"),"qwen_text_has_use_cache":hasattr(qcfg.text_config,"use_cache"),"explicit_false_tiny_hook":e})
    texts=["badge for room No. 42","badge for room number 42","badge for room 42","no badge for room 42","not the badge for room 42","badge for room No: 42","No 42 badge"]
    record("S8",[dict(text=s,words=_split(s)[1],negation=_contains(_split(s)[1],_NEGATION)) for s in texts])
    record("S5",{"status":"unverified","reason":"local VM filesystem is not Google Drive FUSE"})

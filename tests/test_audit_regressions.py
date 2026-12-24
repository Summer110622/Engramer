"""Adversarial regression cases for the December 24 audit."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, GPT2Config, GPT2LMHeadModel
from engramer import EngramAdapter, SSDMemory, OnlineMemory, MiniLMEncoder, PromptIndex, SemanticIndex
from engramer.semantic import _negation_feature
from engramer.intermediate import intermediate_memory


def tokenizer():
    vocab = {w:i for i,w in enumerate("[PAD] [UNK] badge room 42 is red green".split())}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")


def test_shared_ssd_connection_generation_thread(tmp_path):
    m = GPT2LMHeadModel(GPT2Config(vocab_size=10, n_embd=8, n_layer=1, n_head=1,
                                  n_positions=10, initializer_range=0.0,
                                  pad_token_id=0, bos_token_id=None, eos_token_id=None)).eval()
    a = EngramAdapter.fit([[1, 2, 3]], vocab_size=10)
    a.save_ssd_pretrained(tmp_path)
    with SSDMemory.from_pretrained(tmp_path) as memory:
        def worker():
            with torch.no_grad():
                return m.generate(torch.tensor([[1,2]]), max_new_tokens=1,
                                  logits_processor=[memory.logits_processor()]).tolist()
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(worker).result() == [[1,2,3]]
    with pytest.raises(Exception):
        memory.lookup([1,2])


def test_shared_writer_serializes_and_preserves_counts(tmp_path):
    docs = [[[1,2,3]] * 15, [[1,2,4]] * 7, [[1,2,3]] * 8, [[3,4,5]] * 5]
    with OnlineMemory.create(tmp_path, vocab_size=10) as memory:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(memory.update, docs))
            results = list(pool.map(lambda _: memory.lookup([1,2]), range(20)))
        expected = EngramAdapter.fit([x for chunk in docs for x in chunk], vocab_size=10)
        # Dict key ordering is not meaningful; weights must agree.
        assert all(result == expected.lookup([1,2]) for result in results)
        assert memory.num_contexts == expected.num_contexts
        assert memory.nnz == expected.nnz
        assert memory.lookup([3,4]) == expected.lookup([3,4])


class A(MiniLMEncoder):
    def __init__(self): pass
    def __call__(self, texts): return np.tile([1.0,0.0],(len(texts),1))


class B(A):
    name = "other/encoder"
    revision = "different"
    def __call__(self,texts): return np.tile([0.0,1.0],(len(texts),1))


@pytest.mark.parametrize("index_type", [PromptIndex, SemanticIndex])
def test_encoder_fingerprint_changes_with_subclass(tmp_path,index_type):
    tok = tokenizer()
    index = index_type.fit(["badge room 42 is"], tok, encoder=A())
    index.save_pretrained(tmp_path)
    assert A().fingerprint != B().fingerprint
    with pytest.raises(ValueError, match="same encoder"):
        index_type.from_pretrained(tmp_path, tokenizer=tok, encoder=B())


def test_guarded_updates_and_batching(tmp_path):
    docs = [[1,2,3,4,5]] * 2 + [[1,2,3,4,6]] * 5
    with OnlineMemory.create_guarded(tmp_path/'guarded',vocab_size=10) as memory:
        assert memory.config.min_order == 4 and memory.config.min_count == 2
        assert memory.update_verified(docs,verifier=lambda seq:seq[-1]==5)==(2,5)
        assert memory.lookup([1,2,3,4])
        assert 6 not in memory.lookup([1,2,3,4])
        assert memory.lookup([3,4]) == {}
        old = memory.lookup([1,2,3,4])
        with pytest.raises(TypeError):
            memory.update_verified(docs,verifier=lambda seq:"yes")
        assert memory.lookup([1,2,3,4]) == old
        assert memory.guarded_logits_processor().strength == .3
        with pytest.raises(ValueError):
            memory.guarded_logits_processor(strength=1)
    with OnlineMemory.create(tmp_path/'batched',vocab_size=10) as memory:
        memory.update_batched(docs,batch_documents=2)
        expected=EngramAdapter.fit(docs,vocab_size=10)
        assert memory.lookup([1,2,3,4]) == expected.lookup([1,2,3,4])
        assert memory.num_contexts==expected.num_contexts
        with pytest.raises(ValueError):
            memory.update_batched(docs,batch_documents=0)


def test_explicit_chat_text_option():
    tok=tokenizer()
    index=PromptIndex.fit(["badge room 42 is"],tok,encoder=A())
    memory=EngramAdapter.fit_texts(["badge room 42 is red"],tok)
    ids=tok("badge room 42 is",return_tensors="pt").input_ids
    with pytest.raises(ValueError,match="explicit query"):
        index.logits_processor(memory,ids,tokenizer=tok,require_explicit_texts=True)
    proc=index.logits_processor(memory,ids,tokenizer=tok,texts=["badge room 42 is"],
                               require_explicit_texts=True)
    assert proc(ids,torch.zeros(1,len(tok))).argmax().item()==tok.convert_tokens_to_ids("red")


@pytest.mark.parametrize("s,expected",[
 ("badge for room No. 42",False),("badge for room No: 42",False),
 ("badge for room number 42",False),("no badge for room 42",True),
 ("not the badge for room 42",True),("room No. 42 without a badge",True),
 ("No 42 badge",True),
])
def test_numbering_is_not_negation(s,expected):
    assert _negation_feature(s) is expected


def test_intermediate_no_top_level_use_cache():
    # A composite-like model with neither an attribute nor a class default.
    # Its forward accepts explicit use_cache, as Qwen3.5 does.
    from types import SimpleNamespace
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config=SimpleNamespace(text_config=SimpleNamespace(use_cache=True))
            self.layer=torch.nn.Identity()
            self.head=torch.nn.Linear(4,10,bias=False)
        def get_output_embeddings(self):return self.head
        def forward(self,input_ids,use_cache=False):
            return self.head(self.layer(torch.zeros(*input_ids.shape,4)))
    m=M();a=EngramAdapter.fit([[1,2,3]],vocab_size=10);ids=torch.tensor([[1,2]])
    before=m(input_ids=ids,use_cache=False)
    with intermediate_memory(m,a,m.layer):
        assert torch.isfinite(m(input_ids=ids,use_cache=False)).all()
        with pytest.raises(ValueError,match="use_cache"):
            m(input_ids=ids,use_cache=True)
    torch.testing.assert_close(before,m(input_ids=ids,use_cache=False))

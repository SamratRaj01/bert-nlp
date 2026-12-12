"""Phase 4 (src.bertlm): framing, BERT input layout, deduplicated scoring, resumable training. No downloads:
every model here is a tiny randomly initialised BertForMaskedLM."""
import numpy as np
import pytest
import torch

from src.bertlm.data import BOS, contexts, encode_pieces, row_keys
from src.bertlm.evaluate import evaluate_corpus, score_conditions
from src.bertlm.model import CLS, MASK, PAD, SEP, BertNextToken, build_random, output_columns
from src.bertlm.run import load_phase4_config
from src.bertlm.store import ScoreCache
from src.bertlm.train import train
from src.lm.vocab import Vocab
from src.neural.data import encode_pieces as p3_encode

BERT = {"a": 10, "b": 11, "c": 12, "[UNK]": 100}
ARCH = {"vocab_size": 110, "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
        "intermediate_size": 16, "max_position_embeddings": 64, "type_vocab_size": 2}


def _vocab():
    return Vocab(name="t", tokens=["</s>", "[UNK]", "a", "b", "c"], unk="[UNK]")


def _corpus(records=(["a", "b", "c"], ["a"], [], ["b", "a"])):
    return encode_pieces("t", [list(r) for r in records], _vocab(), BERT)


def _model(n, K=5, seed=0):
    cols = np.arange(13, 13 + K)                      # any K distinct non-special columns of the tiny vocab
    return BertNextToken(build_random(ARCH, seed), cols, n)


def test_context_two_matches_phase3_framing():
    recs = [["a", "b", "c"], ["a"], [], ["b", "a"]]
    c, s = _corpus(recs), p3_encode(recs, _vocab(), BERT)
    assert (contexts(c, np.arange(c.T), 2) == s.ctx).all() and (c.tgt == s.tgt).all()
    assert c.diagnostics() == s.diagnostics()


def test_long_context_is_padded_and_never_crosses_records():
    c = _corpus()
    ctx = contexts(c, np.arange(c.T), 4)
    assert ctx[3].tolist() == [BOS, 10, 11, 12]           # EOS of record 1 sees all three pieces
    assert ctx[4].tolist() == [BOS] * 4                   # first target of record 2: nothing from record 1
    assert ctx[6].tolist() == [BOS] * 4                   # empty record: (BOS...) -> EOS
    assert c.truncated_share(4) == 1.0 and c.truncated_share(1) == pytest.approx(4 / c.T)


def test_equal_pairs_share_a_key():
    c = _corpus((["a", "b"], ["a", "b"]))
    k = row_keys(c, 2)
    assert (k[:3] == k[3:]).all() and len(np.unique(k[:3])) == 3


def test_input_layout_puts_mask_at_n_plus_one():
    ids, attn = BertNextToken.build_inputs(torch.tensor([[BOS, 10, 11]]))
    assert ids.tolist() == [[CLS, PAD, 10, 11, MASK, SEP]]
    assert attn.tolist() == [[1, 0, 1, 1, 1, 1]]


def test_output_columns_map_eos_to_sep_and_reject_specials():
    assert output_columns([-1, 10, 11]).tolist() == [SEP, 10, 11]
    for bad in ([10, 10], [-1, SEP], [MASK, 10], [PAD]):
        with pytest.raises(ValueError):
            output_columns(bad)


def test_untrained_loss_is_close_to_ln_k():
    c = _corpus()
    r = evaluate_corpus(_model(2).eval(), c, 2, 4, "cpu")
    assert abs(r["H"] - np.log(5)) < 0.5 and r["T"] == c.T


def test_deduplicated_scoring_equals_direct_scoring(tmp_path):
    clean, noisy = _corpus(), _corpus((["a", "c", "c"], ["a"], [], ["b", "a"]))
    m = _model(3).eval()
    res = score_conditions(m, {"clean": clean, "noisy": noisy}, 3, 4, "cpu", ScoreCache(tmp_path / "c.npz"),
                           log=lambda *a: None, eos_id=_vocab().end_id)
    for name, c in (("clean", clean), ("noisy", noisy)):
        d = evaluate_corpus(m, c, 3, 4, "cpu")
        assert res[name]["S"] == pytest.approx(d["S"], abs=1e-9) and res[name]["accuracy"] == d["accuracy"]
    eos = clean.tgt == _vocab().end_id
    assert res["clean"]["H_no_eos"] != res["clean"]["H"] and eos.sum() == 4
    again = score_conditions(m, {"clean": clean}, 3, 4, "cpu", ScoreCache(tmp_path / "c.npz"), log=lambda *a: None)
    assert again["clean"]["S"] == res["clean"]["S"]           # read back from the saved cache


def _tcfg(epochs):
    return {"lr": 1e-2, "batch_size": 4, "micro_batch": 2, "eval_batch": 8, "max_epochs": epochs, "seed": 101,
            "grad_clip": None, "weight_decay": 0.0, "ckpt_optimizer": True}


def test_interrupted_training_resumes_exactly(tmp_path):
    c = _corpus((["a", "b", "c", "a"], ["b", "c"], ["c", "a", "b"]))
    full = train(_model(2), c, c, 2, _tcfg(3), "cpu", tmp_path / "full.pt", log=lambda *a: None)
    part = tmp_path / "part.pt"
    train(_model(2), c, c, 2, _tcfg(1), "cpu", part, log=lambda *a: None)       # "crash" after epoch 1
    resumed = train(_model(2), c, c, 2, _tcfg(3), "cpu", part, log=lambda *a: None)
    assert [h["val_loss"] for h in resumed["history"]] == pytest.approx([h["val_loss"] for h in full["history"]], abs=1e-12)
    assert resumed["best_epoch"] == full["best_epoch"]
    for (k, a), b in zip(full["model"].state_dict().items(), resumed["model"].state_dict().values()):
        assert torch.equal(a, b), k


def test_config_has_no_large_and_smoke_is_reduced():
    cfg, smoke = load_phase4_config(), load_phase4_config(smoke=True)
    assert "large" not in cfg["models"]
    assert all(size != "large" for st in cfg["stages"] for size, _ in st["cells"])
    assert smoke["training"]["max_epochs"] == 1 and cfg["training"]["max_epochs"] == 5
    assert {n for st in smoke["stages"] for n in st["contexts"]} <= {2, 8}

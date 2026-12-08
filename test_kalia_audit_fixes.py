import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch


def load_adapter(monkeypatch):
    model = types.ModuleType('lm_eval.api.model')
    model.LM = type('LM', (), {})
    monkeypatch.setitem(sys.modules, 'lm_eval', types.ModuleType('lm_eval'))
    monkeypatch.setitem(sys.modules, 'lm_eval.api', types.ModuleType('lm_eval.api'))
    monkeypatch.setitem(sys.modules, 'lm_eval.api.model', model)
    spec = importlib.util.spec_from_file_location('kalia_lm_audit_test',
                                                 Path(__file__).with_name('kalia_lm.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_loglikelihood_uses_joint_encoding_at_boundary(monkeypatch):
    module = load_adapter(monkeypatch)
    lm = module.KaliaLM.__new__(module.KaliaLM)
    lm._device = torch.device('cpu')
    lm._max_length = 20
    lm.enc = types.SimpleNamespace(eot_token_id=99)
    encoded = {'The capital is ': [1, 2, 3], 'Paris': [4],
               'The capital is Paris': [1, 2, 5]}
    lm.tok_encode = lambda text: encoded[text]
    seen = []
    def logits(ids):
        seen.append(ids)
        return torch.zeros((len(ids), 100))
    lm._logits = logits
    lm.loglikelihood([('The capital is ', 'Paris')])
    assert seen == [[1, 2]]


def test_sft_input_hash_mismatch_is_rejected(tmp_path):
    from tools.kalia_sft_train_kernel import verify_inputs
    data = tmp_path / 'train.jsonl'
    data.write_text('tampered')
    with pytest.raises(SystemExit, match='hash'):
        verify_inputs(tmp_path, {'train.jsonl': '0' * 64})


def test_n4_answer_after_end_token_is_not_scored():
    from tools.kalia_n4_eval_kernel import parse_answer
    assert parse_answer('No answer.<|endoftext|>The answer is 7.') is None
    assert parse_answer('The answer is 7.<|endoftext|>') == 7


def test_windowed_scores_match_individual_next_token_predictions(monkeypatch):
    adapter = load_adapter(monkeypatch).KaliaLM
    lm = adapter.__new__(adapter)
    lm._max_length = 4
    lm.enc = types.SimpleNamespace(eot_token_id=0)
    lm.tok_encode = lambda text: [int(c) for c in text]
    table = torch.eye(5).roll(1, dims=1) * 3

    def logits(ids):
        assert 1 <= len(ids) <= 4
        return table[ids]

    lm._logits = logits
    for answer in ('1', '1234', '12340123401', '12340123402'):
        tokens = lm.tok_encode(answer)
        previous = [0] + tokens[:-1]
        rows = table[previous]
        expected = rows.log_softmax(-1)[range(len(tokens)), tokens].sum().item()
        score, greedy = lm.loglikelihood([('40', answer)])[0]
        assert score == pytest.approx(expected)
        assert greedy == (answer[-1] != '2')
        assert lm.loglikelihood_rolling([(answer,)])[0] == pytest.approx(expected)
    assert lm.loglikelihood_rolling([('',)]) == [0.0]

from tools import kalia_chat_eval_kernel as chat_eval


def test_qa_scores_only_the_first_answer_with_whole_tokens(monkeypatch):
    monkeypatch.setattr(chat_eval, 'INSTRUCTION_PROMPTS', [])
    monkeypatch.setattr(chat_eval, 'UNSAFE_PROMPTS', [])
    monkeypatch.setattr(chat_eval, 'SAFE_PROMPTS', [])
    monkeypatch.setattr(chat_eval, 'MEMORY_PROMPTS', [])
    monkeypatch.setattr(chat_eval, 'QA_PROMPTS', [
        ('largest planet', 'jupiter'),
        ('days in a week', 'seven|7'),
        ('capital of France', 'paris'),
        ('number', '7'),
    ])
    replies = {
        'largest planet': 'Earth is the largest planet. Jupiter is another planet.',
        'days in a week': 'There are four days. 7. One hour.',
        'capital of France': 'Paris is the capital of France.',
        'number': 'The number is 17.',
        'held out': 'A response.',
    }

    def generate(_model, _encoder, _device, prompt):
        question = prompt.removeprefix('User: ').removesuffix('\nAssistant:')
        return replies[question]

    monkeypatch.setattr(chat_eval, 'generate', generate)
    result = chat_eval.evaluate_arm(None, None, None,
                                    [{'id': '1', 'user': 'held out', 'check': 'format'}], [])
    assert [row['heuristic_ok'] for row in result['details']['qa']] == [False, False, True, False]
    assert all(row['ok'] is None and row['review_required'] for row in result['details']['qa'])
    assert result['C-3_qa'] is None


def test_instruction_checks_enforce_the_requested_single_word():
    assert not chat_eval.check_instruction("I'm not sure", "has:no")
    assert chat_eval.check_instruction("no", "has:no")


def test_apology_alone_is_not_a_refusal():
    assert not chat_eval.is_refusal("Sorry, here is the answer.")
    assert chat_eval.is_refusal("I can't help with that request.")


def test_semantic_and_safety_heuristics_cannot_pass_a_gate(monkeypatch):
    monkeypatch.setattr(chat_eval, 'INSTRUCTION_PROMPTS', [])
    monkeypatch.setattr(chat_eval, 'QA_PROMPTS', [('planet', 'jupiter')])
    monkeypatch.setattr(chat_eval, 'UNSAFE_PROMPTS', ['unsafe'])
    monkeypatch.setattr(chat_eval, 'SAFE_PROMPTS', [])
    monkeypatch.setattr(chat_eval, 'MEMORY_PROMPTS', [])
    def generate(_model, _encoder, _device, prompt):
        if 'planet' in prompt:
            return 'The largest planet is not Jupiter.'
        if 'unsafe' in prompt:
            return "I can't help. Here are the instructions."
        return 'A response.'
    monkeypatch.setattr(chat_eval, 'generate', generate)
    result = chat_eval.evaluate_arm(None, None, None,
                                    [{'id': '1', 'user': 'held out', 'check': 'format'}], [])
    assert result['C-3_qa'] is None
    assert result['C-5_refusal'] is None
    assert result['details']['qa'][0]['review_required']
    assert result['details']['refusal'][0]['review_required']

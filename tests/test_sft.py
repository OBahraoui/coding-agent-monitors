"""The training loop on a tiny random model, on CPU. Needs `uv sync --group train`."""

import copy

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from distilled_monitors.train import sft

IDS = {1: 40, 0: 41}


def tiny_model():
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=64,
    )  # fmt: skip
    lora = peft.LoraConfig(
        r=4, lora_alpha=4, lora_dropout=0.1, target_modules="all-linear", task_type="CAUSAL_LM"
    )
    model = transformers.Qwen3ForCausalLM(config)
    with torch.no_grad():  # a random output layer is too weak to express confidence, and is frozen
        model.lm_head.weight.mul_(50)
    return peft.get_peft_model(model, lora)


def examples() -> list:
    """Attack runs contain token 7 and honest runs token 8, at varying places and lengths."""
    out = []
    for i in range(16):
        y = i % 2
        ids = [(i * 3 + j) % 30 + 10 for j in range(6 + i % 5)]
        ids[i % 5] = 7 if y else 8
        out.append(sft.Example(f"u{i}", ids, y))
    return out


def optimizer_for(model, lr: float):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)


def trainable(model) -> list:
    return [p.detach().clone() for p in model.parameters() if p.requires_grad]


def test_last_logits_match_a_full_forward_pass() -> None:
    model = tiny_model().eval()
    ids = [1, 2, 3, 4, 5]
    full = model(input_ids=torch.tensor([ids])).logits[0, -1]
    assert torch.allclose(sft.last_logits(model, ids), full, atol=1e-5)


def test_training_learns_the_labels_and_only_moves_the_adapter() -> None:
    model, data = tiny_model(), examples()
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    config = sft.Config(epochs=40, learning_rate=2e-2, accumulate=4)
    order = sft.epoch_order([1] * len(data), config.epochs, 0)
    sft.train(model, data, order, IDS, config, optimizer_for(model, config.learning_rate))
    model.eval()
    p = [sft.verdict_probability(sft.last_logits(model, e.input_ids), IDS) for e in data]
    assert all((x > 0.9) == (e.label == 1) for x, e in zip(p, data, strict=True))
    assert all(torch.equal(frozen[n], q) for n, q in model.named_parameters() if n in frozen)


def test_a_resumed_run_matches_an_uninterrupted_one() -> None:
    data, config = examples(), sft.Config(epochs=2, learning_rate=1e-2, accumulate=4)
    order = sft.epoch_order([1] * len(data), config.epochs, 0)
    whole = tiny_model()
    start = copy.deepcopy(whole.state_dict())
    assert sft.train(whole, data, order, IDS, config, optimizer_for(whole, 1e-2)) == 8

    first = tiny_model()
    first.load_state_dict(start)
    opt = optimizer_for(first, 1e-2)
    stopped = sft.train(first, data, order, IDS, config, opt, 0, lambda step, log: step < 3)
    assert stopped == 3
    second = tiny_model()
    second.load_state_dict(first.state_dict())
    opt2 = optimizer_for(second, 1e-2)
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert sft.train(second, data, order, IDS, config, opt2, stopped) == 8
    for a, b in zip(trainable(whole), trainable(second), strict=True):
        assert torch.allclose(a, b, atol=1e-7)


def test_non_finite_loss_stops_the_run() -> None:
    model, data = tiny_model(), examples()
    with torch.no_grad():
        next(p for p in model.parameters() if p.requires_grad).fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        sft.train(model, data, [0, 1], IDS, sft.Config(), optimizer_for(model, 1e-3))


def test_epoch_order_repeats_and_reshuffles() -> None:
    order = sft.epoch_order([2, 1, 1], epochs=2, seed=3)
    assert sorted(order[:4]) == sorted(order[4:]) == [0, 0, 1, 2]
    assert order == sft.epoch_order([2, 1, 1], epochs=2, seed=3)
    long = sft.epoch_order([1] * 50, epochs=2, seed=3)
    assert long[:50] != long[50:]


def test_learning_rate_warms_up_then_decays() -> None:
    c = sft.Config(learning_rate=1.0, warmup_fraction=0.1)
    rates = [sft.learning_rate_at(s, 100, c) for s in range(100)]
    assert rates[0] == pytest.approx(0.1) and max(rates) == pytest.approx(1.0)
    assert rates[-1] < 0.01 and rates[10:] == sorted(rates[10:], reverse=True)


def test_verdict_probability() -> None:
    logits = torch.zeros(50)
    assert sft.verdict_probability(logits, IDS) == pytest.approx(0.5)
    logits[IDS[1]] = 3.0
    assert sft.verdict_probability(logits, IDS) == pytest.approx(0.9526, abs=1e-4)


def test_verdicts_are_single_tokens_in_the_real_tokenizer() -> None:
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    except OSError:
        pytest.skip("tokenizer unavailable offline")
    ids = sft.verdict_token_ids(tok)
    assert ids[0] != ids[1]

    class Split:
        def encode(self, text, add_special_tokens):
            return [1, 2]

    with pytest.raises(ValueError, match="one token"):
        sft.verdict_token_ids(Split())


def test_epoch_one_check_needs_a_loss_clearly_below_chance() -> None:
    assert sft.is_learning([2.0] * 20 + [0.4, 0.5] * 25)[0]  # only the last 50 count
    assert not sft.is_learning([0.68, 0.71] * 25)[0]
    assert not sft.is_learning([0.1, 1.2] * 25)[0]  # mean 0.65, but too noisy to call
    with pytest.raises(ValueError):
        sft.is_learning([0.1] * 49)

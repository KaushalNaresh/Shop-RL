"""Tests for Phase 2's learning code: prompts, advantages, log-probabilities, training and resume.

Model tests use a tiny randomly initialised Qwen2-style model built locally (no download besides
the Qwen tokenizer, which must already be in the Hugging Face cache), so they run in seconds.
"""

import json
import random
import sys

import numpy as np
import pytest

from shoprl.agent.prompts import parse_reply, selected_options, user_message
from shoprl.agent.train_pg import advantages, sample_tasks

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


# ---------- prompts ----------


def test_parse_reply():
    assert parse_reply("I will buy it. click[Buy Now]") == "click[Buy Now]"  # case kept; the env lowercases
    assert parse_reply("search[ navy shirt ]\nmore") == "search[navy shirt]"
    assert parse_reply("no action here") == "no action here"


def test_selected_options_tracks_the_current_product():
    avail = {"has_search_bar": False, "clickables": ["back to search", "< prev", "navy", "large", "buy now"]}
    hist = ["search[shirt]", "click[b01]", "click[navy]", "click[large]"]
    assert selected_options(avail, hist) == ["navy", "large"]
    hist = ["search[shirt]", "click[b01]", "click[navy]", "click[< prev]", "click[b02]"]
    assert selected_options(avail, hist) == []  # opened a different product


def test_last_step_reminder_only_on_product_page():
    avail = {"has_search_bar": False, "clickables": ["back to search", "< prev", "buy now"]}
    obs = "Instruction: [SEP] x [SEP] Back to Search"
    assert "LAST step" in user_message("x", obs, avail, ["search[a]", "click[b]"], 1)
    assert "LAST step" not in user_message("x", obs, avail, ["search[a]", "click[b]"], 2)


# ---------- advantages and task sampling ----------


def test_reinforce_advantage_subtracts_baseline():
    r = np.array([1.0, 0.0, 0.5])
    assert np.allclose(advantages("reinforce", r, np.arange(3), baseline=0.25), r - 0.25)


def test_grpo_advantage_is_normalised_within_each_group():
    r = np.array([1.0, 0.0, 0.0, 0.3, 0.3, 0.3])
    g = np.array([0, 0, 0, 1, 1, 1])
    a = advantages("grpo", r, g, baseline=99.0)
    assert np.allclose(a[:3].mean(), 0) and a[0] > 0 > a[1]
    # a group where everything already scored the same gives no learning signal
    assert np.allclose(a[3:], 0)


def test_sample_tasks_is_uniform_over_products():
    by_asin = {"A": list(range(1000)), "B": [5000]}
    picks = sample_tasks(random.Random(0), by_asin, 4000)
    assert 0.45 < np.mean([p == 5000 for p in picks]) < 0.55


# ---------- a tiny model for the rest ----------


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen tokenizer not in the local Hugging Face cache")
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg)
    d = tmp_path_factory.mktemp("tiny")
    model.save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


def test_completion_logprobs_match_a_direct_computation(tiny_model_dir):
    from shoprl.agent.llm import LLMPolicy

    pol = LLMPolicy(tiny_model_dir, device="cpu")
    prompts = [[1, 2, 3, 4], [5, 6]]
    comps = [[7, 8], [9, 10, 11]]
    got = pol.completion_logprobs(prompts, comps)
    for k, (p, c) in enumerate(zip(prompts, comps)):
        ids = torch.tensor([p + c])
        logp = torch.log_softmax(pol.model(input_ids=ids).logits[0].float(), -1)
        want = sum(logp[len(p) + j - 1, t] for j, t in enumerate(c))
        assert got[k].item() == pytest.approx(want.item(), abs=1e-4)  # padding must not change the answer


def test_generation_is_reproducible_with_a_seed(tiny_model_dir):
    from shoprl.agent.llm import LLMPolicy

    pol = LLMPolicy(tiny_model_dir, device="cpu", max_new_tokens=8)
    a = pol.generate([[1, 2, 3], [4, 5]], temperature=1.0, seed=7)
    b = pol.generate([[1, 2, 3], [4, 5]], temperature=1.0, seed=7)
    assert a == b


def test_positive_advantage_raises_the_reply_probability(tiny_model_dir):
    from shoprl.agent.llm import LLMPolicy
    from shoprl.agent.train_pg import policy_loss

    torch.manual_seed(0)
    pol = LLMPolicy(tiny_model_dir, device="cpu", lora={"r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "v_proj"]})
    ep = {"transcript": [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5]}]}
    before = pol.completion_logprobs([[1, 2, 3]], [[4, 5]]).item()
    opt = torch.optim.SGD([p for p in pol.model.parameters() if p.requires_grad], lr=0.1)
    for _ in range(3):  # small steps: a gradient step that is small enough always helps
        opt.zero_grad()
        policy_loss(pol, [ep], np.array([1.0]), micro_batch=4)
        opt.step()
    assert pol.completion_logprobs([[1, 2, 3]], [[4, 5]]).item() > before


def run_train(monkeypatch, tmp_path, tiny_dir, out, iterations, resume=None):
    import yaml

    from shoprl.agent import train_pg

    cfg = yaml.safe_load(open("configs/phase2.yaml"))
    cfg["train"].update(model=tiny_dir, iterations=iterations, episodes_per_iter=4, group_size=2,
                        gen_batch_size=4, micro_batch=4, eval_every=100, val_tasks=4, save_every=1,
                        lora={"r": 4, "lora_alpha": 8, "target_modules": ["q_proj", "v_proj"]})
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    argv = ["train_pg", "--algo", "grpo", "--out", str(out), "--config", str(cfg_path)]
    if resume:
        argv += ["--resume", str(resume)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr("shoprl.agent.llm.pick_device", lambda: "cpu")
    train_pg.main()
    return [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines()]


def test_resume_reproduces_an_uninterrupted_run(monkeypatch, tmp_path, tiny_model_dir):
    pytest.importorskip("peft")
    straight = run_train(monkeypatch, tmp_path, tiny_model_dir, tmp_path / "a", iterations=2)
    run_train(monkeypatch, tmp_path, tiny_model_dir, tmp_path / "b", iterations=1)
    resumed = run_train(monkeypatch, tmp_path, tiny_model_dir, tmp_path / "c", iterations=2, resume=tmp_path / "b")
    key = lambda r: (r["iteration"], r.get("reward"), r.get("invalid"), r.get("steps"))
    assert [key(r) for r in straight] == [key(r) for r in resumed]
    from safetensors.torch import load_file

    wa = load_file(tmp_path / "a" / "ckpt" / "adapter" / "adapter_model.safetensors")
    wc = load_file(tmp_path / "c" / "ckpt" / "adapter" / "adapter_model.safetensors")
    assert all(torch.allclose(wa[k], wc[k], atol=1e-6) for k in wa)

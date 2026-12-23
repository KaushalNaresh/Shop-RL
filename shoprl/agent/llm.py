"""A small instruct language model used as the shopping policy.

Two jobs:
  generate(prompts)                 sample (or greedily pick) one reply per prompt, in a batch
  completion_logprobs(prompts, cs)  log pi(c | p) = sum of the log-probabilities of the reply's
                                    tokens, WITH gradients; this is what policy-gradient methods
                                    push up or down.

A "policy" in RL is a rule that maps what the agent sees to an action. Here the rule is: format the
page as a chat, let the model write a reply, parse it. Because the model samples its reply token by
token, the policy is random, and the probability of a whole reply is the product of its tokens'
probabilities (a sum, in log space).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class LLMPolicy:
    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        dtype: str = "auto",
        lora: dict | None = None,
        adapter_path: str | Path | None = None,
        max_new_tokens: int = 40,
        gen_batch_size: int = 16,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or pick_device()
        if dtype == "auto":  # T4 GPUs have no bfloat16, so float16 there; float32 on CPU / Mac
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        else:
            torch_dtype = getattr(torch, dtype)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"  # generation needs prompts aligned on the right
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype).to(self.device)
        if adapter_path is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=lora is not None)
        elif lora is not None:
            from peft import LoraConfig, get_peft_model

            model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **lora))
            # LoRA weights train in float32 even when the frozen base model is float16 (stable on T4).
            for p in model.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.gen_batch_size = gen_batch_size

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        out = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        return list(out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out)

    @torch.no_grad()
    def generate(self, prompts: list[list[int]], temperature: float = 1.0, seed: int | None = None) -> list[list[int]]:
        """One reply (token ids, ending with the end-of-turn token if produced) per prompt."""
        if seed is not None:
            torch.manual_seed(seed)
        self.model.eval()
        out: list[list[int]] = []
        eos = {self.tok.eos_token_id} | set(self.model.generation_config.eos_token_id or [] if isinstance(
            self.model.generation_config.eos_token_id, list) else [self.model.generation_config.eos_token_id])
        for i in range(0, len(prompts), self.gen_batch_size):
            chunk = prompts[i : i + self.gen_batch_size]
            batch = self.tok.pad({"input_ids": chunk}, return_tensors="pt").to(self.device)
            kwargs = dict(max_new_tokens=self.max_new_tokens, pad_token_id=self.tok.pad_token_id)
            if temperature > 0:
                kwargs.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
            else:
                kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            gen = self.model.generate(**batch, **kwargs)[:, batch["input_ids"].shape[1] :]
            for row in gen.tolist():
                ids = []
                for t in row:
                    ids.append(t)
                    if t in eos:
                        break
                out.append(ids)
        return out

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def completion_logprobs(self, prompts: list[list[int]], completions: list[list[int]]) -> torch.Tensor:
        """Sum of log-probabilities of each completion given its prompt (differentiable).

        We concatenate prompt + completion, run the model once, and read off the probability the
        model gave to each actual next token, but only at the completion's positions.

        Memory: the model's output at one position is a score for each of ~152k vocabulary tokens.
        Asking for it at every position of a 1,800-token prompt would need gigabytes, so we pad on
        the LEFT (every completion then ends at the last position) and ask the model for outputs at
        the last K+1 positions only (`logits_to_keep`), where K is the longest completion.
        """
        seqs = [p + c for p, c in zip(prompts, completions)]
        width = max(len(s) for s in seqs)
        K = max(len(c) for c in completions)
        ids = torch.full((len(seqs), width), self.tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), width), dtype=torch.long)
        mask = torch.zeros((len(seqs), K), dtype=torch.float32)  # 1 where a completion token is predicted
        for i, (s, c) in enumerate(zip(seqs, completions)):
            ids[i, width - len(s) :] = torch.tensor(s)
            attn[i, width - len(s) :] = 1
            mask[i, K - len(c) :] = 1
        # Positions count from each sequence's first real token, as they did during generation.
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        ids, attn, mask, pos = ids.to(self.device), attn.to(self.device), mask.to(self.device), pos.to(self.device)
        out = self.model(input_ids=ids, attention_mask=attn, position_ids=pos, logits_to_keep=K + 1, use_cache=False)
        logits = out.logits[:, :-1].float()  # outputs at positions width-K-1 .. width-2 predict the last K tokens
        logp = torch.gather(F.log_softmax(logits, dim=-1), 2, ids[:, -K:].unsqueeze(-1)).squeeze(-1)
        return (logp * mask).sum(dim=1)

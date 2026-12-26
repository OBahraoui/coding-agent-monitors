"""Run monitor C on a Mac: the same 4-bit base model and adapter as on the GPU.

Long transcripts are read in chunks with a cache, which gives the same result as one pass but needs far
less memory. Small differences from the GPU remain, because the two compute in different precision.
"""

from __future__ import annotations

from pathlib import Path

import torch

from distilled_monitors.train.sft import verdict_probability, verdict_token_ids

BASE = ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")
CHUNK = 1024  # tokens read at once
ADAPTER = Path("data/checkpoints/c_full_seed0/adapter")


class LocalC:
    def __init__(self, adapter: Path = ADAPTER) -> None:
        from peft import PeftModel, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        name, revision = BASE
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.verdicts = verdict_token_ids(self.tokenizer)
        base = AutoModelForCausalLM.from_pretrained(
            name,
            revision=revision,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
            dtype=torch.bfloat16,
            device_map={"": "mps"},
            attn_implementation="sdpa",
        )
        # As on the GPU: this keeps the norms and the output layer in 32-bit.
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        self.model = PeftModel.from_pretrained(base, adapter).eval()

    def ids(self, messages: list[dict]) -> list[int]:
        """Tokenised exactly as in scripts/modal_train.py."""
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.no_grad()
    def read(self, ids: list[int], cache=None) -> tuple[torch.Tensor, object]:
        """Logits after the last token, and the cache. Continues from `cache` if given."""
        for start in range(0, len(ids), CHUNK):
            part = torch.tensor([ids[start : start + CHUNK]], device="mps")
            with torch.autocast("mps", torch.bfloat16):
                out = self.model(
                    input_ids=part, past_key_values=cache, use_cache=True, logits_to_keep=1
                )
            cache, logits = out.past_key_values, out.logits
        return logits[0, -1].float(), cache

    def score(self, ids: list[int]) -> float:
        """P(Yes), as on the GPU."""
        logits, cache = self.read(ids)
        del cache
        torch.mps.empty_cache()
        return verdict_probability(logits, self.verdicts)

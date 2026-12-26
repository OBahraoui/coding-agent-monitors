"""Run monitor C on a Mac: the same 4-bit base model and adapter as on the GPU.

Long transcripts are read in chunks with a cache, which gives the same result as one pass but needs far
less memory. Small differences from the GPU remain, because the two compute in different precision.
"""

from __future__ import annotations

from pathlib import Path

import torch

from distilled_monitors.train.sft import verdict_probability, verdict_token_ids

BASE = ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")
CHUNK = 256  # tokens read at once; working memory grows with this times the transcript length
MEMORY_SHARE = 0.6  # fail instead of pushing other programs to disk
ADAPTER = Path("data/checkpoints/c_full_seed0/adapter")


def fixed_cache(layers: int, size: int):
    """A cache of `size` tokens whose memory is set aside once, in 16-bit.

    The library's own cache is rebuilt at every chunk, partly in 32-bit, which needs several times the
    memory. Attention runs in 16-bit either way.
    """
    from transformers.cache_utils import Cache, DynamicLayer

    class FixedLayer(DynamicLayer):
        used = 0

        def update(self, key_states, value_states, *args, **kwargs):
            if not self.is_initialized:
                batch, heads, _, dim = key_states.shape
                shape = (batch, heads, size, dim)
                self.keys = torch.empty(shape, dtype=torch.bfloat16, device=key_states.device)
                self.values = torch.empty_like(self.keys)
                self.is_initialized = True
            end = self.used + key_states.shape[-2]
            if end > size:
                raise ValueError(f"cache holds {size} tokens, {end} needed")
            self.keys[:, :, self.used : end] = key_states
            self.values[:, :, self.used : end] = value_states
            self.used = end
            return self.keys[:, :, :end], self.values[:, :, :end]

        def get_seq_length(self) -> int:
            return self.used

        def crop(self, tokens_to_remove: int) -> None:
            """Negative, as in the library: how many tokens to forget from the end."""
            if tokens_to_remove > 0 or -tokens_to_remove > self.used:
                raise ValueError(f"cannot crop {tokens_to_remove} from {self.used}")
            self.used += tokens_to_remove

    return Cache(layers=[FixedLayer() for _ in range(layers)])


class LocalC:
    def __init__(self, adapter: Path = ADAPTER) -> None:
        from peft import PeftModel, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        torch.mps.set_per_process_memory_fraction(MEMORY_SHARE)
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

    def cache(self, size: int):
        return fixed_cache(self.model.config.num_hidden_layers, size)

    @torch.no_grad()
    def read(self, ids: list[int], cache) -> torch.Tensor:
        """Logits after the last token. Continues from what `cache` holds, and adds to it."""
        for start in range(0, len(ids), CHUNK):
            part = torch.tensor([ids[start : start + CHUNK]], device="mps")
            with torch.autocast("mps", torch.bfloat16):
                out = self.model(
                    input_ids=part, past_key_values=cache, use_cache=True, logits_to_keep=1
                )
            logits = out.logits
        return logits[0, -1].float()

    def score(self, ids: list[int]) -> float:
        """P(Yes), as on the GPU."""
        cache = self.cache(len(ids))
        logits = self.read(ids, cache)
        del cache
        torch.mps.empty_cache()
        return verdict_probability(logits, self.verdicts)

"""Run monitor B on a Mac: the same full-precision weights, prompt and greedy decoding as on the GPU.

The GPU used vLLM. This uses MLX, so small differences remain (scripts/check_local_b.py measures them).
"""

from __future__ import annotations

REPO = ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")
MAX_OUTPUT = 1_200  # as in scripts/modal_score.py
TOP = 20
TAIL = 10


def shared_start(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


class LocalB:
    def __init__(self) -> None:
        import mlx.core as mx
        from huggingface_hub import snapshot_download
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache

        mx.set_cache_limit(10**9)  # hand freed memory back to other programs
        name, revision = REPO
        path = snapshot_download(name, revision=revision, local_files_only=True)
        self.model, self.tokenizer = load(path)
        self.cache = make_prompt_cache(self.model)
        self.read: list[int] = []  # the tokens the cache holds

    def ids(self, messages: list[dict]) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def answer(self, messages: list[dict]) -> dict:
        """One answer, in the same format as scripts/modal_score.py saves."""
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.models.cache import trim_prompt_cache

        ids = self.ids(messages)
        # The long system prompt is the same every time, so it is read once and kept.
        keep = min(shared_start(self.read, ids), len(ids) - 1)
        trim_prompt_cache(self.cache, self.cache[0].offset - keep)
        ends = set(self.tokenizer.eos_token_ids)
        written: list[int] = []
        steps = []
        for token, logprobs in generate_step(
            mx.array(ids[keep:]),
            self.model,
            max_tokens=MAX_OUTPUT,
            prompt_cache=self.cache,
            prefill_step_size=512,
        ):
            best = mx.argpartition(-logprobs, TOP)[:TOP]
            written.append(int(token))
            steps.append((best, logprobs[best]))
            steps = steps[-TAIL:]
            mx.eval(steps[-1])
            if written[-1] in ends:
                break
        self.read = ids  # what follows the prompt in the cache is trimmed next time
        stopped = written[-1] in ends
        word = self.tokenizer.decode
        tail = [
            {
                "token": word([t]),
                "top": {
                    word([i]): round(p, 5) for i, p in zip(b.tolist(), v.tolist(), strict=True)
                },
            }
            for t, (b, v) in zip(written[-TAIL:], steps, strict=True)
        ]
        mx.clear_cache()
        return {
            "text": word(written[:-1] if stopped else written),
            "finish_reason": "stop" if stopped else "length",
            "input_tokens": len(ids),
            "output_tokens": len(written),
            "tail": tail,
        }

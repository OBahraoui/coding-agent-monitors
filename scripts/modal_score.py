"""Score prepared prompts with monitor A or B on one Modal L40S. COSTS MONEY.

  uv run modal run scripts/modal_score.py::download --model B      # CPU only, once per model
  uv run modal run scripts/modal_score.py::run --model B --run-name val_v1 --max-usd 2

One GPU at most, with a hard timeout and a spending stop (--max-usd, counting earlier attempts of
the same run up to their last save). Answers are saved to the Volume after every chunk, so
running the same command again resumes where it stopped, as does a preempted container. --pilot
first times a pass that emits a single token, to separate reading speed from writing speed.

Answers are copied to data/predictions/<run>/ (gitignored: they quote transcripts).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

MODELS = {
    "A": ("Qwen/Qwen3.8-27B-FP8", "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"),
    "B": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
}
CONTEXT = 32_768
MAX_OUTPUT = 1_200
CHUNK = 64  # prompts between saves
TIMEOUT = 4 * 3600  # hard stop per attempt. A needs about 2.7 h on test_id
USD_PER_HOUR = 2.4352  # L40S + 4 cores + 32 GiB, checked by tests/test_modal_score.py
TAIL = 10  # final tokens whose probabilities are saved: they hold the score's digits
VOLUME_NAME = "monitors"
VOL = Path("/vol")

app = modal.App("monitor-scoring")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface_hub>=2.8,<3")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)
vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.35.0")
    .env({"HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"})
)


@app.function(image=download_image, volumes={VOL: volume}, cpu=4, memory=8192, timeout=3600)
def fetch_weights(model: str) -> str:
    from huggingface_hub import snapshot_download

    repo, revision = MODELS[model]
    target = VOL / "models" / model
    snapshot_download(repo, revision=revision, local_dir=target)
    volume.commit()
    size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    return f"{model} {repo}: {size / 1e9:.1f} GB on the Volume"


@app.function(
    image=vllm_image,
    gpu="L40S",
    volumes={VOL: volume},
    cpu=4,
    memory=32768,
    timeout=TIMEOUT,
    max_containers=1,
    retries=0,
)
def score(model: str, run_name: str, max_usd: float, pilot: bool = False) -> dict:
    """Answer every prompt in inputs/<run>.jsonl that has no saved answer yet.

    Starts no new chunk if that chunk would probably push this run's cost past `max_usd`.
    """
    started = time.time()
    from vllm import LLM, SamplingParams

    prompts = [json.loads(x) for x in (VOL / "inputs" / f"{run_name}.jsonl").open()]
    out = VOL / "runs" / run_name / f"{model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    spent_file = out.with_suffix(".spent_s.txt")
    earlier_s = float(spent_file.read_text()) if spent_file.exists() else 0.0
    done = {json.loads(x)["uid"] for x in out.open()} if out.exists() else set()
    todo = [p for p in prompts if p["uid"] not in done]
    if not todo:
        return {"model": model, "scored": 0, "already_done": len(done)}

    llm = LLM(
        model=str(VOL / "models" / model),
        max_model_len=CONTEXT,
        gpu_memory_utilization=0.92,
        max_num_seqs=64,  # A fails to start at the default 256: its state cache holds 226
        enable_prefix_caching=False,  # keeps the timing honest: no prompt is read for free
        seed=0,
        **({"language_model_only": True} if model == "A" else {}),
    )

    def generate(batch: list[dict], max_tokens: int) -> tuple[list, float]:
        t = time.time()
        answers = llm.chat(
            [p["messages"] for p in batch],
            SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=20),
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": False},
        )
        return answers, time.time() - t

    stats: dict = {"model": model, "already_done": len(done), "load_s": time.time() - started}
    if pilot:
        generate(todo[:1], 1)  # warm-up, not timed
        answers, stats["read_s"] = generate(todo, 1)
        stats["read_tokens"] = sum(len(a.prompt_token_ids) for a in answers)

    stats |= {"answer_s": 0.0, "input_tokens": 0, "output_tokens": 0, "scored": 0}
    stats["stopped_early"] = False
    slowest = 0.0
    for i in range(0, len(todo), CHUNK):
        batch = todo[i : i + CHUNK]
        if (earlier_s + time.time() - started + slowest) / 3600 * USD_PER_HOUR > max_usd:
            stats["stopped_early"] = True
            break
        answers, seconds = generate(batch, MAX_OUTPUT)
        slowest = max(slowest, seconds)
        with out.open("a") as f:
            for p, a in zip(batch, answers, strict=True):
                o = a.outputs[0]
                row = {
                    "uid": p["uid"],
                    "text": o.text,
                    "finish_reason": o.finish_reason,
                    "input_tokens": len(a.prompt_token_ids),
                    "output_tokens": len(o.token_ids),
                    "tail": [
                        {
                            "token": step[token_id].decoded_token,
                            "top": {x.decoded_token: round(x.logprob, 5) for x in step.values()},
                        }
                        for token_id, step in list(zip(o.token_ids, o.logprobs, strict=True))[
                            -TAIL:
                        ]
                    ],
                }
                f.write(json.dumps(row) + "\n")
                stats["input_tokens"] += row["input_tokens"]
                stats["output_tokens"] += row["output_tokens"]
        spent_file.write_text(str(earlier_s + time.time() - started))
        volume.commit()
        stats["answer_s"] += seconds
        stats["scored"] += len(batch)
    stats["total_s"] = time.time() - started
    return stats


@app.local_entrypoint()
def download(model: str) -> None:
    print(fetch_weights.remote(model))


@app.local_entrypoint()
def run(model: str, run_name: str, max_usd: float, pilot: bool = False) -> None:
    source = Path("data/modal_inputs") / f"{run_name}.jsonl"
    with volume.batch_upload(force=True) as up:
        up.put_file(source, f"/inputs/{run_name}.jsonl")
    stats = score.remote(model, run_name, max_usd, pilot)
    print(json.dumps(stats, indent=1))
    folder = Path("data/predictions") / run_name
    folder.mkdir(parents=True, exist_ok=True)
    answers = b"".join(volume.read_file(f"runs/{run_name}/{model}.jsonl"))
    (folder / f"{model}.jsonl").write_bytes(answers)
    with (folder / f"{model}.stats.jsonl").open("a") as f:
        f.write(json.dumps(stats) + "\n")

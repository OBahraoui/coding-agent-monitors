"""Fine-tune monitor C with QLoRA on one Modal L40S. COSTS MONEY.

  uv run modal run scripts/modal_train.py::main --run-name c_debug --max-usd 1 --debug
  uv run modal run --detach scripts/modal_train.py::main --run-name c_full --max-usd 10
  uv run modal run scripts/modal_train.py::score --run-name c_full --inputs val_c --max-usd 1

One GPU, a hard timeout and a spending stop that counts earlier attempts up to their last save. Saves the adapter, optimiser and step to the Volume every
SAVE_EVERY steps, so the same command resumes. --debug also scores the examples before and after,
and rebuilds the model from its checkpoint halfway, to prove that resuming works. A full run stops
after epoch 1 if the loss isn't clearly below chance (the rule is in the addendum).

`::score` reads each transcript once and saves P(Yes), one transcript at a time, and resumes.

The weights stay on the private Volume and are not released (PREREGISTRATION_ADDENDUM.md).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

VOLUME_NAME = "monitors"
VOL = Path("/vol")
TIMEOUT = 5 * 3600  # the full run is projected at 3.6 h; see scripts/training_cost.py
USD_PER_HOUR = 2.4352  # L40S + 4 cores + 32 GiB, checked by tests/test_modal_score.py
SAVE_EVERY = 10
SCORE_CHUNK = 50  # transcripts between saves when scoring

app = modal.App("monitor-training")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.14.0",
        "transformers==5.27.1",
        "peft==0.22.0",
        "bitsandbytes==0.51.0",
        "accelerate==1.16.0",
    )
    .env(
        {
            "HF_HUB_OFFLINE": "1",
            "USE_HUB_KERNELS": "NO",  # no optional kernels from the Hub: we are offline
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_python_source("distilled_monitors")
)


GPU_JOB = {
    "image": image,
    "gpu": "L40S",
    "volumes": {VOL: volume},
    "cpu": 4,
    "memory": 32768,
    "timeout": TIMEOUT,
    "max_containers": 1,
    "retries": 0,
}


def quantised_base(folder: Path):
    """The 4-bit base model, prepared in the same way for training and for scoring."""
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    model = AutoModelForCausalLM.from_pretrained(
        folder,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    return prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )


def to_ids(tok, messages: list[dict]) -> list[int]:
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False)


@app.function(**GPU_JOB)
def train_c(run_name: str, max_usd: float, seed: int, debug: bool) -> dict:
    started = time.time()
    import gc
    from dataclasses import asdict, replace

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer

    from distilled_monitors.train import sft

    config = replace(sft.Config(), seed=sft.Config().seed + seed)
    base = VOL / "models" / "B"
    folder = VOL / "checkpoints" / f"{run_name}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    spent_file = folder / "spent_s.txt"  # so the spending stop survives a restart
    earlier_s = float(spent_file.read_text()) if spent_file.exists() else 0.0
    tok = AutoTokenizer.from_pretrained(base)
    verdicts = sft.verdict_token_ids(tok)
    rows = [json.loads(x) for x in (VOL / "inputs" / f"{run_name}.jsonl").open()]
    examples = [sft.Example(r["uid"], to_ids(tok, r["messages"]), r["label"]) for r in rows]
    order = sft.epoch_order([r["repeats"] for r in rows], config.epochs, config.seed)

    def build():
        """The 4-bit base with a new adapter, or with the saved one. Returns (model, opt, step)."""
        torch.manual_seed(config.seed)
        model = quantised_base(base)
        state_file = folder / "state.pt"
        if state_file.exists():
            model = PeftModel.from_pretrained(model, folder / "adapter", is_trainable=True)
        else:
            lora = LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules="all-linear",
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=0.0)
        step = 0
        if state_file.exists():
            state = torch.load(state_file, map_location="cuda", weights_only=True)
            if state["config"] != asdict(config) or state["examples"] != len(examples):
                raise ValueError("The checkpoint was made with other settings or data.")
            optimizer.load_state_dict(state["optimizer"])
            step = state["step"]
        return model, optimizer, step

    def save(model, optimizer, step: int) -> None:
        model.save_pretrained(folder / "adapter")
        state = {
            "optimizer": optimizer.state_dict(),
            "step": step,
            "config": asdict(config),
            "examples": len(examples),
        }
        torch.save(state, folder / "state.tmp")
        (folder / "state.tmp").rename(folder / "state.pt")
        spent_file.write_text(str(earlier_s + time.time() - started))
        volume.commit()

    def score_all(model) -> list[float]:
        model.eval()
        with torch.no_grad():
            return [
                sft.verdict_probability(sft.last_logits(model, e.input_ids), verdicts)
                for e in examples
            ]

    model, optimizer, first = build()
    stats: dict = {"run": run_name, "seed": seed, "resumed_from": first, "stopped_early": False}
    stats["load_s"] = time.time() - started
    stats["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = -(-len(order) // config.accumulate)
    epoch_one = len(order) // config.epochs // config.accumulate  # last step wholly in epoch 1
    logs: list[dict] = []
    log_file = folder / "log.jsonl"
    history: dict[int, float] = {}  # loss by step, including earlier attempts
    if log_file.exists():
        saved = [json.loads(x) for x in log_file.open()]
        history = {x["step"]: x["loss"] for x in saved if x["step"] <= first}

    if debug:
        if first:
            raise ValueError("A debug run must start fresh: use a new run name.")
        t = time.time()
        stats["before"] = score_all(model)
        stats["score_s"] = time.time() - t
        stats["score_tokens"] = sum(len(e.input_ids) for e in examples)

    def make_on_step(model, optimizer, stop_at: int):
        def on_step(step: int, log: dict) -> bool:
            log["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
            logs.append(log)
            print(json.dumps(log), flush=True)
            history[step] = log["loss"]
            with log_file.open("a") as f:
                f.write(json.dumps(log) + "\n")
            spent = (earlier_s + time.time() - started) / 3600 * USD_PER_HOUR
            out_of_money = spent > max_usd and step < total
            stats["stopped_early"] |= out_of_money
            not_learning = False
            if step == epoch_one and not debug:
                ok, upper = sft.is_learning([history[k] for k in sorted(history)])
                stats["epoch_1_loss_upper"] = upper
                stats["stopped_after_epoch_1"] = not_learning = not ok
                print(f"epoch 1 check: upper {upper:.3f}, continue {ok}", flush=True)
            stop = out_of_money or not_learning
            if step % SAVE_EVERY == 0 or step in (stop_at, total) or stop:
                save(model, optimizer, step)
            return step < stop_at and not stop

        return on_step

    half = total // 2 if debug else total
    done = sft.train(
        model, examples, order, verdicts, config, optimizer, first,
        make_on_step(model, optimizer, half),
    )  # fmt: skip
    if debug and not stats["stopped_early"]:
        at_half = score_all(model)
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()
        model, optimizer, resumed = build()
        after_reload = score_all(model)
        stats["resume_step_ok"] = resumed == done == half
        stats["resume_max_score_change"] = max(
            abs(a - b) for a, b in zip(at_half, after_reload, strict=True)
        )
        done = sft.train(
            model, examples, order, verdicts, config, optimizer, resumed,
            make_on_step(model, optimizer, total),
        )  # fmt: skip
        stats["after"] = score_all(model)
    if debug:
        stats["labels"] = [e.label for e in examples]
    stats |= {
        "steps_done": done,
        "steps_total": total,
        "train_tokens": sum(x["tokens"] for x in logs),
        "train_s": sum(x["seconds"] for x in logs),
        "longest_input": max(len(e.input_ids) for e in examples),
        "peak_gb": max(x["peak_gb"] for x in logs) if logs else None,
        "total_s": time.time() - started,
        "logs": logs,
    }
    (folder / f"stats_{int(time.time())}.json").write_text(json.dumps(stats))
    volume.commit()
    return stats


@app.function(**GPU_JOB)
def score_c(run_name: str, seed: int, inputs: str, max_usd: float) -> dict:
    started = time.time()
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    from distilled_monitors.train import sft

    tok = AutoTokenizer.from_pretrained(VOL / "models" / "B")
    verdicts = sft.verdict_token_ids(tok)
    out = VOL / "runs" / inputs / f"C_{run_name}_seed{seed}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["uid"] for x in out.open()} if out.exists() else set()
    rows = [json.loads(x) for x in (VOL / "inputs" / f"{inputs}.jsonl").open()]
    todo = [r for r in rows if r["uid"] not in done]
    adapter = VOL / "checkpoints" / f"{run_name}_seed{seed}" / "adapter"
    model = PeftModel.from_pretrained(quantised_base(VOL / "models" / "B"), adapter)
    model.eval()
    stats = {"already_done": len(done), "load_s": time.time() - started, "stopped_early": False}
    stats |= {"scored": 0, "input_tokens": 0, "answer_s": 0.0}
    for start in range(0, len(todo), SCORE_CHUNK):
        if (time.time() - started) / 3600 * USD_PER_HOUR > max_usd:
            stats["stopped_early"] = True
            break
        answers = []
        for r in todo[start : start + SCORE_CHUNK]:
            t = time.time()
            ids = to_ids(tok, r["messages"])
            with torch.no_grad():
                p = sft.verdict_probability(sft.last_logits(model, ids), verdicts)
            seconds = time.time() - t
            answers.append(
                {"uid": r["uid"], "p_yes": p, "input_tokens": len(ids), "seconds": seconds}
            )
            stats["scored"] += 1
            stats["input_tokens"] += len(ids)
            stats["answer_s"] += seconds
        with out.open("a") as f:
            f.writelines(json.dumps(x) + "\n" for x in answers)
        volume.commit()
    stats["total_s"] = time.time() - started
    return stats


@app.local_entrypoint()
def score(run_name: str, inputs: str, max_usd: float, seed: int = 0) -> None:
    with volume.batch_upload(force=True) as up:
        up.put_file(Path("data/modal_inputs") / f"{inputs}.jsonl", f"/inputs/{inputs}.jsonl")
    stats = score_c.remote(run_name, seed, inputs, max_usd)
    print(json.dumps(stats, indent=1))
    folder = Path("data/predictions") / inputs
    folder.mkdir(parents=True, exist_ok=True)
    name = f"C_{run_name}_seed{seed}"
    (folder / f"{name}.jsonl").write_bytes(
        b"".join(volume.read_file(f"runs/{inputs}/{name}.jsonl"))
    )
    with (folder / f"{name}.stats.jsonl").open("a") as f:
        f.write(json.dumps(stats) + "\n")


@app.local_entrypoint()
def main(run_name: str, max_usd: float, seed: int = 0, debug: bool = False) -> None:
    source = Path("data/modal_inputs") / f"{run_name}.jsonl"
    with volume.batch_upload(force=True) as up:
        up.put_file(source, f"/inputs/{run_name}.jsonl")
    stats = train_c.remote(run_name, max_usd, seed, debug)
    folder = Path("data/training") / run_name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"seed{seed}_{int(time.time())}.json").write_text(json.dumps(stats))
    hidden = {"logs", "before", "after", "labels"}
    print(json.dumps({k: v for k, v in stats.items() if k not in hidden}, indent=1))

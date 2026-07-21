import pandas as pd
import torch

from src.config import (
    MODELS, PROMPT_LENGTHS, DECODE_BATCH_SIZES,
    DECODE_STEPS, DECODE_CONTEXT_LEN,
    MAX_EXAMPLES, TIMING_RUNS,
)
from src.data import build_examples
from src.runner import PrefillDecodeInterferenceRunner


def classify_regime(cold_prefill_ms: float, decode_total_ms: float):
    if cold_prefill_ms > 2.0 * decode_total_ms:
        return "prefill_dominant"
    elif decode_total_ms > 2.0 * cold_prefill_ms:
        return "decode_dominant"
    else:
        return "balanced"


def run_bench():
    rows = []

    for model_name in MODELS:
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")

        runner = PrefillDecodeInterferenceRunner(model_name)
        tok = runner.tokenizer

        prefill_examples = {
            pl: build_examples(tok, pl, continuation_len=64, max_examples=MAX_EXAMPLES)
            for pl in PROMPT_LENGTHS
        }
        decode_examples = build_examples(
            tok, DECODE_CONTEXT_LEN, continuation_len=1, max_examples=MAX_EXAMPLES
        )
        if not decode_examples:
            raise RuntimeError("No decode context examples available.")

        for prompt_len in PROMPT_LENGTHS:
            print(f"\n  prompt_len={prompt_len}")

            examples = prefill_examples[prompt_len]
            if not examples:
                print("    no examples, skipping")
                continue

            for batch_size in DECODE_BATCH_SIZES:
                print(f"    batch={batch_size}")
                for ex_idx, ex in enumerate(examples):
                    prompt_ids = ex["prompt_ids"]
                    context_ids = decode_examples[ex_idx % len(decode_examples)]["prompt_ids"]

                    try:
                        cold_prefill_ms = runner.measure_prefill_alone(prompt_ids, n_runs=TIMING_RUNS)

                        dec = runner.measure_decode_alone(
                            context_ids=context_ids,
                            batch_size=batch_size,
                            decode_steps=DECODE_STEPS,
                            n_runs=TIMING_RUNS,
                        )

                        hot_prefill_ms = runner.measure_ttft_pollution(
                            prompt_ids=prompt_ids,
                            context_ids=context_ids,
                            batch_size=batch_size,
                            n_runs=TIMING_RUNS,
                        )

                        par = runner.measure_parallel(
                            prompt_ids=prompt_ids,
                            context_ids=context_ids,
                            batch_size=batch_size,
                            decode_steps=DECODE_STEPS,
                            n_runs=TIMING_RUNS,
                        )

                        ttft_inflation = hot_prefill_ms / cold_prefill_ms
                        ttft_penalty_ms = hot_prefill_ms - cold_prefill_ms
                        prefill_slowdown = par["parallel_prefill_ms"] / cold_prefill_ms
                        decode_slowdown = par["parallel_decode_total_ms"] / dec["decode_total_ms"]

                        regime = classify_regime(
                            cold_prefill_ms=cold_prefill_ms,
                            decode_total_ms=dec["decode_total_ms"],
                        )

                        serial_total_ms = cold_prefill_ms + dec["decode_total_ms"]
                        wall_overlap_efficiency = serial_total_ms / par["co_located_total_wall_ms"]

                        rows.append({
                            "model": model_name,
                            "example_idx": ex_idx,
                            "prompt_len": prompt_len,
                            "decode_batch_size": batch_size,
                            "decode_steps": DECODE_STEPS,
                            "regime": regime,

                            "cold_prefill_ms": cold_prefill_ms,
                            "hot_prefill_ms": hot_prefill_ms,
                            "ttft_inflation": ttft_inflation,
                            "ttft_penalty_ms": ttft_penalty_ms,

                            "isolated_decode_total_ms": dec["decode_total_ms"],
                            "isolated_decode_ms_per_token": dec["decode_ms_per_token"],

                            "parallel_prefill_ms": par["parallel_prefill_ms"],
                            "parallel_decode_total_ms": par["parallel_decode_total_ms"],
                            "parallel_decode_ms_per_token": par["parallel_decode_ms_per_token"],
                            "co_located_total_wall_ms": par["co_located_total_wall_ms"],

                            "prefill_slowdown": prefill_slowdown,
                            "decode_slowdown": decode_slowdown,
                            "combined_slowdown": prefill_slowdown * decode_slowdown,
                            "serial_total_ms": serial_total_ms,
                            "wall_overlap_efficiency": wall_overlap_efficiency,
                            "status": "ok",
                        })

                        print(
                            f"      ex={ex_idx}  cold={cold_prefill_ms:.1f}ms  "
                            f"hot={hot_prefill_ms:.1f}ms  "
                            f"ttft_x={ttft_inflation:.2f}  "
                            f"+{ttft_penalty_ms:.1f}ms"
                        )

                    except RuntimeError as e:
                        if "out of memory" in str(e).lower():
                            torch.cuda.empty_cache()
                            print(f"      ex={ex_idx}  OOM, skipping")
                            rows.append({
                                "model": model_name,
                                "example_idx": ex_idx,
                                "prompt_len": prompt_len,
                                "decode_batch_size": batch_size,
                                "decode_steps": DECODE_STEPS,
                                "regime": "unknown",
                                "cold_prefill_ms": float("nan"),
                                "hot_prefill_ms": float("nan"),
                                "ttft_inflation": float("nan"),
                                "ttft_penalty_ms": float("nan"),
                                "isolated_decode_total_ms": float("nan"),
                                "isolated_decode_ms_per_token": float("nan"),
                                "parallel_prefill_ms": float("nan"),
                                "parallel_decode_total_ms": float("nan"),
                                "parallel_decode_ms_per_token": float("nan"),
                                "co_located_total_wall_ms": float("nan"),
                                "prefill_slowdown": float("nan"),
                                "decode_slowdown": float("nan"),
                                "combined_slowdown": float("nan"),
                                "serial_total_ms": float("nan"),
                                "wall_overlap_efficiency": float("nan"),
                                "status": "oom",
                            })
                        else:
                            raise

        runner.cleanup()

    df = pd.DataFrame(rows)
    df.to_csv("results/interference.csv", index=False)

    summary = (
        df[df["status"] == "ok"]
        .groupby(["model", "prompt_len", "decode_batch_size", "regime"])
        .agg(
            n_examples=("example_idx", "count"),

            cold_prefill_ms_mean=("cold_prefill_ms", "mean"),
            cold_prefill_ms_median=("cold_prefill_ms", "median"),
            cold_prefill_ms_std=("cold_prefill_ms", "std"),

            hot_prefill_ms_mean=("hot_prefill_ms", "mean"),
            hot_prefill_ms_median=("hot_prefill_ms", "median"),
            hot_prefill_ms_std=("hot_prefill_ms", "std"),

            ttft_inflation_mean=("ttft_inflation", "mean"),
            ttft_inflation_median=("ttft_inflation", "median"),
            ttft_inflation_std=("ttft_inflation", "std"),

            ttft_penalty_ms_mean=("ttft_penalty_ms", "mean"),
            ttft_penalty_ms_median=("ttft_penalty_ms", "median"),
            ttft_penalty_ms_std=("ttft_penalty_ms", "std"),

            isolated_decode_ms_per_token=("isolated_decode_ms_per_token", "mean"),
            parallel_decode_ms_per_token=("parallel_decode_ms_per_token", "mean"),
            decode_slowdown=("decode_slowdown", "mean"),
            wall_overlap_efficiency=("wall_overlap_efficiency", "mean"),
        )
        .reset_index()
    )
    summary.to_csv("results/summary.csv", index=False)

    print("\nSaved: results/interference.csv")
    print("Saved: results/summary.csv")

    return {"interference": df, "summary": summary}

# DESIGN — prefill-decode-interference-bench

**Author:** João Felipe De Souza
**Year:** 2026
**License:** MIT

---

## Motivation

disaggregated-prefill-decode-sim showed that separating prefill and decode
into dedicated GPU pools produces substantial throughput gains according to
an analytical model. But that simulation did not measure the actual interference
between phases on a real GPU.

This benchmark closes that gap.

The central question is:

> When prefill and decode run simultaneously on the same GPU,
> how much does each phase hurt the other?

Specifically: by how much does a new request's TTFT increase
when the GPU is already occupied with a decode loop?

---

## Goals

1. Measure TTFT inflation when co-locating prefill with an active decode
2. Measure decode slowdown when co-locating with an active prefill
3. Quantify the wall-clock efficiency of co-location vs serial execution
4. Compare interference across prompt lengths, batch sizes, and model sizes
5. Provide empirical evidence for the mechanism behind disaggregation gains

---

## Non-Goals

- Does not simulate a full serving system with many concurrent requests
- Does not measure steady-state throughput under sustained load
- Does not implement disaggregated serving
- Does not measure KV cache pressure effects

---

## Stack

- Model inference: Transformers (AutoModelForCausalLM, float16)
- Timing: torch.cuda.Event with two CUDA streams
- Two model replicas loaded simultaneously on the same GPU
- Data: Pandas, Matplotlib

---

## Project Structure

    prefill-decode-interference-bench/
    ├── src/
    │   ├── __init__.py
    │   ├── config.py        models, prompt lengths, batch sizes
    │   ├── data.py          sliding window corpus examples
    │   ├── runner.py        isolated and co-located measurement methods
    │   ├── bench.py         sweep orchestration with per-example aggregation
    │   └── analysis.py      plots and summary tables
    ├── results/
    ├── plots/
    ├── run.py
    ├── SUMMARY.txt
    ├── DESIGN.md
    ├── LICENSE
    └── requirements.txt

---

## Measurement Design

### Two model replicas

The benchmark loads the same model twice onto the same GPU:
  - prefill_model: handles all prefill operations
  - decode_model:  handles all decode operations

This eliminates the need for weight sharing or custom kernels,
and directly simulates the memory and compute pressure of co-location.

### CUDA streams for isolation

Prefill and decode are dispatched on separate CUDA streams.
torch.cuda.Event records wall-clock time within each stream independently.

This allows measuring:
  - how long the prefill kernel takes when the GPU is already occupied
  - how long the decode kernel takes when prefill competes for resources

### Three measurement modes

#### cold_prefill
GPU is idle. Measures baseline prefill latency without any interference.
This is the TTFT a user would get on an idle server.

#### hot_prefill (TTFT pollution measurement)
A decode loop runs on stream_decode while the prefill is fired on stream_prefill.
The decode loop runs 64 steps on a batch of requests.
Only the prefill time is measured.

This directly simulates the TTFT experience of a new user arriving
when the GPU is already running decode for existing users.

#### parallel (co-location simulation)
Both prefill and decode are dispatched simultaneously on separate streams.
Both phases are timed independently, and wall-clock total is also measured.

This adds:
  - prefill_slowdown relative to cold_prefill
  - decode_slowdown relative to isolated decode
  - wall_overlap_efficiency = serial_total / co_located_wall

### Multiple examples per configuration

Three corpus examples are used per (prompt_len, batch_size) combination.
Median is reported as the primary metric to reduce sensitivity to outliers.
Standard deviation is reported to characterize measurement stability.

---

## Key Metrics

### Primary

ttft_inflation = hot_prefill_ms / cold_prefill_ms
  Values > 1.0 indicate TTFT penalty from co-location.
  Values near or below 1.0 should be treated as noise floor.

ttft_penalty_ms = hot_prefill_ms - cold_prefill_ms
  Absolute penalty in milliseconds. Grows with prompt length.

### Secondary

decode_slowdown = parallel_decode_total_ms / isolated_decode_total_ms
  Near 1.0 across all measured scenarios. Decode is not sensitive
  to co-located prefill.

wall_overlap_efficiency = serial_total_ms / co_located_wall_ms
  Near 1.0 in most scenarios. Co-location does not produce real parallelism.

---

## Key Design Decisions

### Why two model replicas?

Loading the same model twice maximizes realism: both replicas compete for
GPU memory bandwidth and compute at the same level of KV cache pressure.

A single model with manual stream routing would underestimate interference
because the GPU scheduler would more easily pipeline identical computations.

### Why float16?

Consistent with typical production serving. Reduces memory footprint enough
to fit two Qwen2-0.5B replicas (around 2 x 1GB) or two Qwen2-1.5B replicas
(around 2 x 3GB) on an 8GB RTX 2070.

### Why report median?

Three examples per configuration is small but sufficient to detect systematic
interference. The median is more robust to outliers than the mean, especially
for the 1.5B model where some examples showed very high variance.

### Why separate hot_prefill from parallel?

hot_prefill isolates the TTFT experience of a new request arriving on an
occupied GPU. This is the most practically relevant metric for user-facing
latency, because real users care about their own TTFT, not about what happens
to decode throughput of existing sessions.

parallel measures both phases simultaneously, which is useful for
understanding wall-clock efficiency and compute resource contention.

---

## Limitations

1. Two replicas of the same model
   Real systems may use different models for prefill and decode workers.
   The interference pattern might differ with heterogeneous models.

2. Small batch sizes
   Batch=8 caused instability on the 1.5B model. The measured range
   (batch 1 and 4) may underestimate interference at larger batches.

3. Prompt lengths capped at 512
   Longer prompts would likely show more severe TTFT inflation but
   were not tested due to memory pressure.

4. No sustained load
   The benchmark measures interference per round-trip, not under
   continuous batching with many concurrent requests.

5. Variance in 1.5B measurements
   The 1.5B model showed higher measurement variance, likely due to
   GPU memory pressure from two large replicas. Results for 1.5B
   should be treated as directional evidence rather than precise baselines.

---

## Reproduction

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python run.py

Requires approximately 4-6 GB VRAM for 0.5B and 6-8 GB for 1.5B.
Runtime: approximately 10-20 minutes per model on an RTX 2070.

---

## Connection to Related Projects

    disaggregated-prefill-decode-sim  — analytical model of disaggregation gains
    inference-latency-breakdown       — prefill and decode latency in isolation
    decode-batching-profiler          — decode throughput vs batch size

---

## Recommended Next Steps

1. Measure at prompt_len=1024 and 2048 to see if TTFT inflation continues
   to grow or plateaus

2. Test with larger decode batch sizes on a GPU with more VRAM

3. Measure under sustained concurrent load to capture steady-state effects

4. Implement a simplified disaggregated pipeline and compare TTFT
   directly against the co-located baseline measured here

import numpy as np
import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.config import DEVICE, DTYPE

TORCH_DTYPE = torch.float16 if DTYPE == "float16" else torch.float32


class PrefillDecodeInterferenceRunner:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.prefill_model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=TORCH_DTYPE,
        ).to(DEVICE).eval()

        self.decode_model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=TORCH_DTYPE,
        ).to(DEVICE).eval()

    def _to_tensor(self, ids):
        return torch.tensor([ids], dtype=torch.long, device=DEVICE)

    def _to_batch_tensor(self, ids, batch_size: int):
        return torch.tensor([ids] * batch_size, dtype=torch.long, device=DEVICE)

    def prepare_decode_cache(self, context_ids, batch_size: int):
        x = self._to_batch_tensor(context_ids, batch_size)
        with torch.inference_mode():
            out = self.decode_model(x, use_cache=True, return_dict=True)
        last_token = x[:, -1:].clone()
        past = out.past_key_values
        del x, out
        return past, last_token

    def measure_prefill_alone(self, prompt_ids, n_runs: int):
        x = self._to_tensor(prompt_ids)
        times = []

        with torch.inference_mode():
            _ = self.prefill_model(x, use_cache=False, return_dict=True)
        torch.cuda.synchronize()

        for _ in range(n_runs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.inference_mode():
                out = self.prefill_model(x, use_cache=False, return_dict=True)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
            del out

        del x
        torch.cuda.empty_cache()
        return float(np.mean(times))

    def measure_decode_alone(self, context_ids, batch_size: int, decode_steps: int, n_runs: int):
        times = []

        for _ in range(n_runs):
            past, next_ids = self.prepare_decode_cache(context_ids, batch_size)
            torch.cuda.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.inference_mode():
                for _ in range(decode_steps):
                    out = self.decode_model(
                        next_ids, past_key_values=past,
                        use_cache=True, return_dict=True,
                    )
                    past = out.past_key_values
                    next_ids = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
            del past, next_ids, out

        torch.cuda.empty_cache()
        mean_total_ms = float(np.mean(times))
        return {
            "decode_total_ms": mean_total_ms,
            "decode_ms_per_token": mean_total_ms / decode_steps,
        }

    def measure_ttft_pollution(self, prompt_ids, context_ids, batch_size: int, n_runs: int):
        """
        Measures how much a NEW prefill request slows down when
        it arrives while a decode is already running on the GPU.

        This is the TTFT inflation that disaggregation eliminates.

        Method:
          1. Start a decode loop in a background thread on stream_decode
          2. While it runs, fire the prefill on stream_prefill
          3. Measure only the prefill latency (this is the hot TTFT)
        """
        x_prefill = self._to_tensor(prompt_ids)
        hot_times = []

        for _ in range(n_runs):
            past, next_ids = self.prepare_decode_cache(context_ids, batch_size)
            torch.cuda.synchronize()

            stream_decode = torch.cuda.Stream()
            stream_prefill = torch.cuda.Stream()

            p_start = torch.cuda.Event(enable_timing=True)
            p_end = torch.cuda.Event(enable_timing=True)

            # Fire decode on its stream first so GPU is busy
            with torch.cuda.stream(stream_decode):
                with torch.inference_mode():
                    local_past = past
                    local_next = next_ids
                    for _ in range(64):
                        d_out = self.decode_model(
                            local_next, past_key_values=local_past,
                            use_cache=True, return_dict=True,
                        )
                        local_past = d_out.past_key_values
                        local_next = torch.argmax(d_out.logits[:, -1, :], dim=-1, keepdim=True)

            # Measure prefill on its stream while decode occupies GPU
            with torch.cuda.stream(stream_prefill):
                p_start.record(stream_prefill)
                with torch.inference_mode():
                    p_out = self.prefill_model(x_prefill, use_cache=False, return_dict=True)
                p_end.record(stream_prefill)

            torch.cuda.synchronize()
            hot_times.append(p_start.elapsed_time(p_end))

            del past, next_ids, local_past, local_next, d_out, p_out
            del stream_decode, stream_prefill, p_start, p_end

        del x_prefill
        torch.cuda.empty_cache()
        return float(np.mean(hot_times))

    def measure_parallel(self, prompt_ids, context_ids, batch_size: int, decode_steps: int, n_runs: int):
        prefill_times = []
        decode_times = []
        wall_times = []

        x_prefill = self._to_tensor(prompt_ids)

        for _ in range(n_runs):
            past, next_ids = self.prepare_decode_cache(context_ids, batch_size)
            torch.cuda.synchronize()

            stream_prefill = torch.cuda.Stream()
            stream_decode = torch.cuda.Stream()

            p_start = torch.cuda.Event(enable_timing=True)
            p_end = torch.cuda.Event(enable_timing=True)
            d_start = torch.cuda.Event(enable_timing=True)
            d_end = torch.cuda.Event(enable_timing=True)

            wall_t0 = time.perf_counter()

            with torch.cuda.stream(stream_prefill):
                p_start.record(stream_prefill)
                with torch.inference_mode():
                    p_out = self.prefill_model(x_prefill, use_cache=False, return_dict=True)
                p_end.record(stream_prefill)

            with torch.cuda.stream(stream_decode):
                d_start.record(stream_decode)
                with torch.inference_mode():
                    local_past = past
                    local_next = next_ids
                    for _ in range(decode_steps):
                        d_out = self.decode_model(
                            local_next, past_key_values=local_past,
                            use_cache=True, return_dict=True,
                        )
                        local_past = d_out.past_key_values
                        local_next = torch.argmax(d_out.logits[:, -1, :], dim=-1, keepdim=True)
                d_end.record(stream_decode)

            torch.cuda.synchronize()
            wall_t1 = time.perf_counter()

            prefill_times.append(p_start.elapsed_time(p_end))
            decode_times.append(d_start.elapsed_time(d_end))
            wall_times.append((wall_t1 - wall_t0) * 1000.0)

            del past, next_ids, local_past, local_next, p_out, d_out
            del stream_prefill, stream_decode, p_start, p_end, d_start, d_end

        del x_prefill
        torch.cuda.empty_cache()

        mean_prefill_ms = float(np.mean(prefill_times))
        mean_decode_total_ms = float(np.mean(decode_times))
        mean_wall_ms = float(np.mean(wall_times))

        return {
            "parallel_prefill_ms": mean_prefill_ms,
            "parallel_decode_total_ms": mean_decode_total_ms,
            "parallel_decode_ms_per_token": mean_decode_total_ms / decode_steps,
            "co_located_total_wall_ms": mean_wall_ms,
        }

    def cleanup(self):
        del self.prefill_model
        del self.decode_model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

"""Quantized Gemma inference on Apple Silicon, using the same evaluation contract."""
import platform
import time


class MLXClient:
    def __init__(self, model_id, revision=None):
        from mlx_lm import load
        self.model_id = model_id
        started = time.perf_counter()
        self.model, self.tokenizer = load(model_id, revision=revision)
        self.revision = revision
        # Native Gemma end-of-turn is a stop token, not answer text.
        self.tokenizer.add_eos_token("<end_of_turn>")
        self.load_seconds = time.perf_counter() - started

    def complete(self, payload):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        messages = payload["messages"]
        # Gemma's native chat template supports user/assistant but not system roles.
        combined = "\n\n".join(m["content"] for m in messages)
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": combined}], tokenize=False, add_generation_prompt=True)
        last, text = None, ""
        for last in stream_generate(self.model, self.tokenizer, prompt=prompt,
                                   max_tokens=payload.get("max_tokens", 32),
                                   sampler=make_sampler(temp=payload.get("temperature", 0))):
            text += last.text
        return {"model": self.model_id, "provider": "local-mlx",
                "choices": [{"message": {"content": text},
                             "finish_reason": last.finish_reason if last else "length"}],
                "usage": {"prompt_tokens": last.prompt_tokens if last else None,
                          "completion_tokens": last.generation_tokens if last else None,
                          "cost": 0},
                "local_metadata": {"hardware": platform.machine(), "quantization": "4-bit", "revision": self.revision,
                                   "cost_basis": "API charge only; local compute/energy not priced",
                                   "system_message_handling": "merged into user text for Gemma chat template",
                                   "cold_load_seconds": self.load_seconds}}

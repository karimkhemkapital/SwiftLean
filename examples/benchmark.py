"""Time local greedy generation and compare every generated ID. No network access required."""

import argparse
import json
import statistics
import time


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local full-attention Transformers model folder")
    parser.add_argument("--prompt", default="Describe the water cycle in detail.")
    parser.add_argument("--tokens", type=positive, default=128)
    parser.add_argument("--segment", type=positive, default=512)
    parser.add_argument("--runs", type=positive, default=3)
    args = parser.parse_args()

    if args.tokens < 2:
        parser.error("Use at least two output tokens to measure decode after prefill")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from swiftlean import TextHarness

    if not torch.cuda.is_available():
        parser.error("A CUDA device and CUDA-enabled PyTorch are required")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            dtype=torch.float16,
            attn_implementation="eager",
        )
        .eval()
        .to("cuda")
    )
    ids = tok(args.prompt, return_tensors="pt").input_ids.to(model.device)
    if ids.shape[1] == 0:
        parser.error("Prompt encoded to zero tokens")
    options = {
        "max_new_tokens": args.tokens,
        "min_new_tokens": args.tokens,
        "do_sample": False,
        "num_beams": 1,
        "num_return_sequences": 1,
        "return_dict_in_generate": False,
    }
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        options["pad_token_id"] = tok.eos_token_id
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
                "prompt_tokens": ids.shape[1],
                "requested": args.tokens,
                "runs": args.runs,
            }
        )
    )
    host = TextHarness(model)

    @torch.inference_mode()
    def eager():
        out = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=True,
            disable_compile=True,
            **options,
        )
        return out[:, ids.shape[1] :], {}

    def replay(scope=None):
        out = host.generate(ids, scope=scope, segment=args.segment, **options)
        return out.new_ids, out.receipt

    def measure(label, generate, reference=None):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        output, details = generate()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        actual = output.shape[-1]
        ids_cpu = output.cpu()
        matched = reference is None or torch.equal(ids_cpu, reference)
        print(
            json.dumps(
                {
                    "mode": label,
                    "seconds": elapsed,
                    "generated_tokens": actual,
                    "tokens_per_second": actual / elapsed,
                    "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
                    "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
                    "identical_ids": matched if reference is not None else None,
                    "receipt": details,
                }
            )
        )
        if not matched or actual != args.tokens:
            raise RuntimeError("Token IDs or count differ. No speedup reported.")
        if label.startswith("graph") and (
            not details.get("replayed_tokens") or details.get("eager_fallback")
        ):
            raise RuntimeError("No CUDA graph replay recorded. Inspect eager_fallback.")
        return elapsed, ids_cpu

    try:
        measure("eager_warmup", eager)
        elapsed, reference = measure("eager", eager)
        baseline = [elapsed]
        for _ in range(args.runs - 1):
            baseline.append(measure("eager", eager, reference)[0])
        torch.cuda.empty_cache()
        measure("graph_first_capture", replay, reference)
        steady = [
            measure("graph_no_prefix", replay, reference)[0] for _ in range(args.runs)
        ]
        measure("graph_seed_scope", lambda: replay("benchmark"), reference)
        reuse = [
            measure("graph_same_prompt", lambda: replay("benchmark"), reference)[0]
            for _ in range(args.runs)
        ]
        base = statistics.median(baseline)
        print(
            json.dumps(
                {
                    "eager_median_s": base,
                    "replay_median_s": statistics.median(steady),
                    "prefix_median_s": statistics.median(reuse),
                    "replay_speedup": base / statistics.median(steady),
                    "prefix_speedup": base / statistics.median(reuse),
                }
            )
        )
    finally:
        host.forget()


if __name__ == "__main__":
    main()

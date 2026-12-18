# SwiftLean

**One CUDA graph replay per eligible decode step. A KV cache that grows with the request.**

SwiftLean accelerates an existing PyTorch and Transformers inference harness. Your application keeps its tokenizer, model, generation loop, logits processors, stopping criteria and streamer. SwiftLean captures the repeated forward pass and replays it with fresh token IDs, positions and masks.

[Install](#install) · [Connect a harness](#connect-a-harness) · [Measure performance](#measure-performance) · [Decoder source](graph_decode.py)

## What changes in practice

| Benefit | Original host measurement or behavior |
| --- | --- |
| Shorter generation time | **77 s → 21 s** for 128 output tokens, about **3.7× faster** |
| Higher throughput | **1.66 → 6.10 tokens/s** over the same request, about **3.7×** |
| Controlled VRAM use | On-demand KV capacity, in-place prefix reuse, segmented prefill and explicit graph cleanup |

The original Windows host recorded these timings with the **Gemma vision-language model**. Its language backbone ran inside the graph. Input embeddings and the tiled vocabulary projection stayed eager. The comparison reported identical logits at every step of the 128-token request. The throughput values above come from dividing 128 by each elapsed time. They measure the same improvement.

### 1. Shorter iterations

On the original host, one text decode step involved roughly 3,000 small CUDA kernel launches. A captured forward pass submits that work through a single graph replay. The GPU still executes the kernels with the same weights and operation dependencies. The CPU spends less time dispatching them individually.

For resident text models, a second request can also skip the part of the prompt already in the KV cache. A long new suffix is split into prefill segments. Transformers processes the last segment to produce the first answer token.

### 2. More tokens per second

When CPU launch overhead dominates, reducing it increases throughput directly. Model size, hardware, prompt length, attention backend and cache reuse all affect the ratio. Measure first capture, steady replay and repeated prompts separately. Check generated IDs on your own configuration.

### 3. Controlled VRAM use

| Mechanism | Effect |
| --- | --- |
| Demand-sized KV cache | Capacity rounds up to the next multiple of 1,024 tokens only when more space is needed. A request for 2,050 positions gets 3,072. |
| In-place prefix reuse | Roll back the logical length without cloning the cache. Only a growth allocation copies the shared prefix and requires a new graph. |
| Prefill views | Multi-token attention sees the filled slice `[0:end]`. Single-token replay keeps fixed shapes. |
| Segmented prefill | Between explicit segments, `empty_cache()` returns unused allocator blocks to the driver. This addressed observed spill into WDDM shared memory on the original 4 GB GPU. Live tensors stay allocated. |
| Graph lifetime | `graph.reset()` explicitly retires a graph and releases its private pool when outstanding references are gone. Each live graph has its own capture stream. |
| Optional 4-bit preprocessing | `precompute_nested_absmax` expands nested scales once, avoiding repeated FP32 allocation and dequantization per affected linear layer per token. The expanded scales remain resident. |
| Model unload | `forget()` drops the decoder's graph, cache and token history. Release any output objects that still reference the cache as well. |

**There is no fixed token ceiling in SwiftLean.** The resident cache keeps its largest allocation for reuse until you call `forget()`. Context length still depends on the model and available memory. Growth can temporarily need both allocations. The 4 GB observation describes the original machine.

## Install

Use Python 3.10 or newer and an NVIDIA GPU for graph replay. Start in a fresh environment.

```sh
git clone https://github.com/karimkhemkapital/SwiftLean.git
cd SwiftLean
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux. Install a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) compatible with your driver, then run the following commands from the repository.

```sh
python -m pip install "transformers==5.14.1" .
python -c "import torch, swiftlean; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), swiftlean.VERSION)"
```

Look for `True` in the CUDA availability field. The CPU integration tests use Python 3.12, PyTorch 2.12.0 and Transformers 5.14.1. The decoder uses Transformers cache internals. Run the tests when changing versions. For optional bitsandbytes support, install `python -m pip install ".[nf4]"`.

## Connect a harness

### Resident text model

Create **one** `TextHarness` for each loaded model and reuse it across requests. This example takes a local Transformers checkpoint, such as a full-attention Qwen3 model, and runs two requests in one conversation.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from swiftlean import TextHarness

path = "/path/to/local/model"
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    path, local_files_only=True, dtype=torch.float16, attn_implementation="eager"
).to("cuda").eval()
host = TextHarness(model)

def answer(prompt, conversation, budget):
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    result = host.generate(
        ids, scope=conversation, max_new_tokens=budget, segment=512,
        do_sample=False, num_beams=1, num_return_sequences=1,
    )
    print(result.receipt)
    return tokenizer.decode(result.new_ids[0], skip_special_tokens=True)

try:
    prefix = "A water molecule contains two hydrogen atoms and one oxygen atom.\n"
    print(answer(prefix + "What is its chemical formula?", "session-42", 128))
    print(answer(prefix + "How many atoms does it contain?", "session-42", 128))
finally:
    host.forget()  # At worker shutdown or before unloading the model
```

- Pass the **full** prompt every time, including any chat template. Use an unpadded tensor shaped `[1, length]` on the same device as the resident model. The adapter handles the attention mask, cache and positions.
- `scope` binds reuse to a conversation. Use distinct keys for independent users and sessions. The decoder remembers the last binding only. `None` disables prefix reuse while keeping graph reuse. At least one prompt token is always processed for logits.
- `max_new_tokens` is the caller's output budget. `segment` is the prefill chunk size. Set it to `None` or `0` to let Transformers handle the whole remaining prefill. Both example numbers are configurable.
- `result.output` preserves the Transformers return value. `result.new_ids` contains only generated IDs. Inspect `result.receipt` for actual replay and reuse.
- The adapter serializes calls on its own model. Route all calls on that instance through it. Keep weights and device addresses stable. Before changing adapters, moving or replacing the model, call `forget()` and create a fresh harness.
- Use standard single-sequence causal generation. Padded batches, beam expansion, sliding-window rollback and custom attention masks require a matching host integration. For a shared GPU, coordinate the device across models so a different forward cannot overlap capture. The first decoder installs a process-wide lock around `torch.cuda.empty_cache` during capture.

### Existing custom generation loop

The original [`graph_decode.py`](graph_decode.py) is self-contained apart from its runtime dependencies. You can import it directly without the optional [`TextHarness`](swiftlean.py) adapter. The resident lifecycle is as follows.

1. At model load, construct `decoder = ResidentDecode(model)`. Optionally run `precompute_nested_absmax(model)` once before capture for a compatible bitsandbytes 4-bit model. This changes the in-memory quantization state. Keep the original checkpoint for loading.
2. Under `torch.inference_mode()` on the model's CUDA device, call `decoder.prepare(key, ids[0].tolist(), needed=ids.shape[1] + budget)`. Include the entire output budget so the first capture has room for both warm-up passes.
3. Inside `with decoder:`, call `decoder.prefill(ids, segment)` and pass the **full** IDs, an all-ones attention mask and `past_key_values=decoder.cache` to `model.generate` with `use_cache=True` and `disable_compile=True`. The context temporarily wraps the instance's forward method.
4. Call `decoder.finish(full_sequence_ids)` with the complete flat token list, including the prompt. If the request fails and the cache contents are uncertain, call `decoder.forget()`. At unload, always call `forget()`.

### Gemma vision-language model

`VisionLanguageDecode` works with a host that exposes `base.model.language_model` and a residency manager. The host supplies a static cache, dictionary attention masks, positions and embeddings through its generation path. Its `residency.hold(language, cancel=...)` context manager must keep language weights at fixed CUDA addresses and yield the number of held bytes. The host remains responsible for staging the embedding and vocabulary tiles.

```python
import torch
from graph_decode import VisionLanguageDecode

def run_request(base, residency, generate_request, cancel=None):
    with torch.inference_mode(), VisionLanguageDecode(base, residency, cancel) as decoder:
        output = generate_request()
        return output, decoder.receipt
```

`generate_request` is your existing zero-argument callback for that model. This path captures only the language backbone. Changes in mask shape or sliding-window state can trigger recapture. The original implementation allows three captures per request and continues eagerly after that. Generation continues with the requested budget. Leaving the context restores the forward method, resets the graph and releases the hold.

## Measure performance

Run the [benchmark](examples/benchmark.py) on a local full-attention FP16 text model that fits on your GPU. This exercises the resident path. The original Gemma timing above used the separate vision-language integration.

```sh
python -m examples.benchmark "/path/to/local/model" --tokens 128 --runs 3 --segment 512
```

The script prints JSON records for eager generation, first capture, warm replay with no prefix reuse and replay with the same prompt. It synchronizes CUDA around each run, measures peak allocated and reserved memory, compares every greedy output ID and reports median speedups. A token mismatch or missing replay stops the comparison. Model loading and tokenization are outside the timed region.

| Receipt field | How to interpret it |
| --- | --- |
| `captured`, `captures` | Whether a graph is live and how many captures have succeeded |
| `replayed_tokens` | Actual replays during this request. A prefill-only request can have zero. |
| `eager_fallback` | Capture error if the decoder continued eagerly. Inspect this before claiming a speedup. |
| `prefix_loaded_tokens` | Token positions reused from the previous resident request |
| `max_cache_len`, `cache_grown` | Current allocated capacity and whether it increased on this request |
| `resident_bytes` | KV tensor storage reported by the text adapter, excluding weights and graph pools |
| `segmented_prefill` | Explicit segment count, processed tokens and per-segment timings |

## Tests

```sh
python -m unittest discover -s tests -v
```

The offline suite creates a tiny Qwen3 model from random weights. It checks greedy IDs, step logits within PyTorch tolerances, prefix rollback, scope isolation, growth beyond 2,048 positions, cancellation, fallback and cleanup. CPU tests stub CUDA operations. To exercise real capture and compare GPU outputs, run the suite again with `SWIFTLEAN_TEST_CUDA=1`.

```powershell
$env:SWIFTLEAN_TEST_CUDA = "1"
python -m unittest discover -s tests -v
```

```sh
SWIFTLEAN_TEST_CUDA=1 python -m unittest discover -s tests -v
```

## Further reading

[PyTorch CUDA graphs](https://docs.pytorch.org/docs/2.12/notes/cuda.html#cuda-graphs) · [CUDA allocator and empty_cache](https://docs.pytorch.org/docs/2.12/generated/torch.cuda.memory.empty_cache.html) · [Transformers KV cache strategies](https://huggingface.co/docs/transformers/en/kv_cache)

[MIT License](LICENSE)

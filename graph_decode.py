"""CUDA-graph decoding for the text models: the same forward pass, captured once per cache and replayed per token.

Generating one token launches about 3,000 small CUDA kernels; on this Windows GPU the launches, not the
arithmetic, set the decode time (the GPU itself computes about 28 ms of the ~250 ms per token). A captured
graph replays the whole forward pass in one launch. The numerics are unchanged: same weights, same kernels,
same order; on recorded host prompts the generated tokens are identical to the eager path.

Prefill calls (more than one input token) run eagerly into a static KV cache. Every single-token call then
copies its inputs into fixed buffers and replays the graph. Generation controls (logits processors,
structured output, stopping criteria, streamer) are untouched: ``generate`` still drives every step.

The host uses this module for every text model, whose weights and vocabulary are fixed on CUDA (no file-backed
block a graph could outlive). The three models stay loaded. Gemma, whose weights are file-backed and whose
vocabulary is read in tiles, uses VisionLanguageDecode (2026-11-14): its language model only, held on CUDA for the
request, the vocabulary outside the graph. Measured on the platform's host: the same logits as the eager path at
every step of a 128-token request, 21 s instead of 77 s.

Capture safety in the shared host (several model owners, one process): the owner capturing holds the device turn
for the forward that captures, so no other model runs a forward meanwhile; the capture runs in ``thread_local``
mode, so another thread's allocations do not invalidate it; ``torch.cuda.empty_cache`` waits while a capture is
underway (the caching allocator refuses to release cached blocks during a capture); and every live graph has its
own capture stream, so retiring one graph never frees the cuBLAS workspace another graph replays into.
"""
from __future__ import annotations

import threading

VERSION = 'graph_decode_v1'

_CAPTURE_LOCK = threading.RLock()


def _guard_empty_cache():
    """Make ``torch.cuda.empty_cache`` wait for a capture in progress (installed once, at the first decoder)."""
    import torch
    current = torch.cuda.empty_cache
    if getattr(current, '_swiftlean_capture_guard', False):
        return

    def empty_cache(*args, _release=current, **kwargs):
        with _CAPTURE_LOCK:
            return _release(*args, **kwargs)

    empty_cache._swiftlean_capture_guard = True
    empty_cache.__doc__ = current.__doc__
    import torch.cuda.memory as memory
    if getattr(memory, 'empty_cache', None) is current:
        memory.empty_cache = empty_cache
    torch.cuda.empty_cache = empty_cache


def precompute_nested_absmax(model) -> int:
    """Store the dequantized double-quant scales once, as bitsandbytes recomputes them on every call.

    bitsandbytes rebuilds ``absmax = dequantize_blockwise(absmax, state2) + offset`` (float32) inside every
    4-bit matmul. The values depend only on the weights, so computing them once is exact; it removes one
    dequantization kernel per linear layer per token.
    """
    import torch
    import bitsandbytes.functional as F
    count = 0
    for module in model.modules():
        weight = getattr(module, 'weight', None)
        state = getattr(weight, 'quant_state', None)
        if state is None:
            continue
        # A reload from the serialized NF4 cache can leave the small lookup tables on the CPU; they were
        # then copied to the GPU on every call (and a graph capture refuses that copy). Same values.
        for name in ('code', 'absmax'):
            value = getattr(state, name, None)
            if isinstance(value, torch.Tensor) and value.device != weight.device:
                setattr(state, name, value.to(weight.device))
        nested = getattr(state, 'state2', None)
        if nested is not None:
            for name in ('code', 'absmax'):
                value = getattr(nested, name, None)
                if isinstance(value, torch.Tensor) and value.device != weight.device:
                    setattr(nested, name, value.to(weight.device))
        if not getattr(state, 'nested', False):
            continue
        absmax = F.dequantize_blockwise(state.absmax, state.state2)
        absmax += state.offset
        state.absmax = absmax if absmax.dtype == torch.float32 else absmax.float()
        state.nested, state.state2, state.offset = False, None, None
        count += 1
    return count


_CAPTURE_STREAM = None


def _capture_stream():
    """Side stream whose cuBLAS workspace the host creates at startup; the first decoder to capture adopts it."""
    global _CAPTURE_STREAM
    import torch
    if _CAPTURE_STREAM is None:
        _CAPTURE_STREAM = torch.cuda.Stream()
    return _CAPTURE_STREAM


# cudaStream_t of each live captured graph -> the ResidentDecode owning it (guarded by _CAPTURE_LOCK).
_GRAPH_STREAMS = {}


def _private_capture_stream(owner):
    """A capture stream on which no other live graph was captured.

    cuBLAS keeps one workspace per (handle, stream) and a captured graph embeds that workspace's address. In torch
    2.12, ``CUDAGraph.reset()`` frees the workspace of the graph's capture stream: a second graph captured on the same
    stream would keep replaying into freed memory (illegal address once ``empty_cache`` returns the segment; bench of
    2026-11-09: one stream per graph replays exactly after the other graph's reset). ``torch.cuda.Stream()`` hands out
    a round-robin pool of 32 streams; a stream still holding another live graph is skipped. The registry holds three
    models, two of them text models, so at most two graphs are live and a free stream is always found."""
    import torch
    with _CAPTURE_LOCK:
        taken = {handle for handle, holder in _GRAPH_STREAMS.items() if holder is not owner}
        stream = owner._stream or _capture_stream()
        while stream.cuda_stream in taken:
            stream = torch.cuda.Stream()
        return stream


def _prefill_views(cache) -> None:
    """Prefill attends over the filled positions only (HF "Cache strategies", fixed-size cache).

    A static layer returns its whole ``max_cache_len`` storage, so a prefill chunk would attend over every masked
    position. For a multi-token update, the layer returns the view ``[0:end]`` (a view, not a copy) and reports that
    length to the mask; a single-token step keeps the full static shapes the captured graph replays.
    """
    for layer in getattr(cache, 'layers', ()) or ():
        if getattr(layer, '_swiftlean_prefill_views', False) or not hasattr(layer, 'cumulative_length'):
            continue
        update, mask_sizes = layer.update, layer.get_mask_sizes

        def view_update(key_states, value_states, *args, _layer=layer, _update=update, **kwargs):
            keys, values = _update(key_states, value_states, *args, **kwargs)
            if key_states.shape[-2] > 1:
                end = int(_layer.cumulative_length)
                return keys[..., :end, :], values[..., :end, :]
            return keys, values

        def view_mask_sizes(query_length, *args, _layer=layer, _sizes=mask_sizes, **kwargs):
            if query_length > 1 and getattr(_layer, 'is_initialized', False):
                return int(_layer.cumulative_length) + int(query_length), 0
            if query_length > 1:
                return int(query_length), 0
            return _sizes(query_length, *args, **kwargs)

        layer.update, layer.get_mask_sizes = view_update, view_mask_sizes
        layer._swiftlean_prefill_views = True


class ResidentDecode:
    """Persistent static KV cache and captured decode graph of one resident text model.

    Contract (Hugging Face "Cache strategies": fixed-size cache, prefix caching, iterative generation, crop)
    - The cache belongs to the resident model and survives its requests. A request with the same binding reuses the
      longest common token prefix in place: the cache length is rolled back to it (no copy, no clone), and
      ``generate`` prefills only the remaining tokens.
    - Capacity follows the requests: when a request needs more positions than the cache holds, a larger cache is
      allocated once, the common prefix is copied into it, and the graph is captured again. No size is declared.
    - The decode graph is captured once per cache and replayed by every later request; only the attention mask and
      positions are reset per request.
    - ``finish(tokens)`` records the tokens whose keys/values are in the cache, whatever the request's outcome: a
      rejected or cancelled answer still leaves its prompt reusable.
    - ``forget()`` drops the graph and the cache; the host calls it before the model's memory is released.
    """
    GRANULE = 1024  # capacity grows by whole kilotoken steps, so a growing conversation recaptures rarely

    def __init__(self, base):
        import torch
        _guard_empty_cache()
        self.base = base
        self.dtype = base.dtype
        self._torch = torch
        self.cache = None
        self.capacity = 0
        self.tokens: tuple = ()
        self.key = None
        self.graph = None
        self.failed = None
        self.original = None
        self.inp = self.pos = self.pid = self.mask = self.logits = None
        self.captures = 0
        self.replays = 0
        self._request_replays = 0
        self._fresh = False
        self._reused = 0
        self._grown = False
        self._segmented = None
        self._stream = None

    @property
    def max_cache_len(self):
        return self.capacity

    def nbytes(self) -> int:
        total = 0
        for layer in getattr(self.cache, 'layers', ()) or ():
            for value in (getattr(layer, 'keys', None), getattr(layer, 'values', None)):
                if value is not None and hasattr(value, 'untyped_storage'):
                    total += value.untyped_storage().nbytes()
        return total

    def _layers(self):
        return getattr(self.cache, 'layers', ()) or ()

    def _set_length(self, value: int):
        # The cache tensors were created under inference mode (generate): they are updated under it too.
        with self._torch.inference_mode():
            for layer in self._layers():
                counter = getattr(layer, 'cumulative_length', None)
                if counter is not None and hasattr(counter, 'fill_'):
                    counter.fill_(value)

    def length(self) -> int:
        return int(self.cache.get_seq_length()) if self.cache is not None else 0

    def prepare(self, key, tokens, needed: int) -> dict:
        """Make the cache ready for one request; return the reuse receipt."""
        from transformers import StaticCache
        tokens = list(tokens)
        common = 0
        if key is not None and key == self.key and self.cache is not None:
            for old, new in zip(self.tokens, tokens[:-1]):
                if old != new:
                    break
                common += 1
        self._grown = needed > self.capacity
        if self._grown:
            capacity = -(-int(needed) // self.GRANULE) * self.GRANULE
            grown = StaticCache(config=self.base.config, max_cache_len=capacity)
            _prefill_views(grown)
            if common:
                with self._torch.inference_mode():
                    for index, layer in enumerate(self._layers()):
                        grown.update(layer.keys[..., :common, :], layer.values[..., :common, :], index)
            self._drop_graph()
            self.cache, self.capacity = grown, capacity
            self.failed = None
            if self.cache is not None and not common:
                self._set_length(0)
        else:
            self._set_length(common)
        self.key = key
        self.tokens = tuple(tokens[:common])
        self._reused = common
        self._fresh = True
        self._request_replays = 0
        self._segmented = None
        return {'schema': 'swiftlean_resident_kv_v1', 'reused_tokens': common, 'capacity_tokens': self.capacity,
                'grown': self._grown, 'resident_bytes': self.nbytes(), 'logical_bytes': self.nbytes(),
                'binding_sha256': key, 'full_input_preserved': True,
                **({} if common or key is None else {'reason': 'no_common_prefix'}),
                **({} if key is not None else {'reason': 'no_conversation_scope'})}

    def prefill(self, input_ids, segment, cancel_event=None, step=None) -> int:
        """Prefill the tokens after the cache's current length in segments of ``segment`` tokens (HF chunked prefill).

        Contract: every input token is processed, in order, into this resident cache; the segments stop when at most
        one segment remains, which ``generate`` prefills itself (its logits start the answer). ``step`` runs before
        every segment: the native turn's forward boundary, where another resident model may take its step. From an
        empty cache
        the split is the one Transformers' chunked prefill makes ([0:s], [s:2s], ...); after a reused prefix it
        starts at the prefix, so a long new block is never one dense attention forward.
        Returns the number of tokens prefilled here."""
        torch = self._torch
        if self.cache is None or not segment:
            return 0
        segment = int(segment)
        total = int(input_ids.shape[-1])
        start = position = self.length()
        import logging, time
        log = logging.getLogger("swiftlean.llm_host")
        timings = []
        while total - position > segment:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError('Context preparation canceled')
            if step is not None:
                step()
            began = time.perf_counter()
            end = position + segment
            cache_position = torch.arange(position, end, device=input_ids.device)
            self.original(input_ids=input_ids[:, position:end], past_key_values=self.cache,
                          cache_position=cache_position, position_ids=cache_position.view(1, -1),
                          attention_mask=torch.ones((1, end), device=input_ids.device, dtype=torch.long),
                          use_cache=True, logits_to_keep=1)
            position = end
            # Each segment attends over a longer view, so its transients (repeated keys/values, mask) are a little
            # larger than the previous segment's and the caching allocator cannot reuse those blocks: reserved memory
            # grew past the 4 GB device into WDDM shared memory (observed). expandable_segments is not supported on
            # Windows; the freed blocks are returned to the driver between segments (PyTorch "Memory management").
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            timings.append(round((time.perf_counter() - began) * 1000))
        if self.length() != position:
            raise RuntimeError('Resident cache length differs from the prefilled tokens')
        if timings:
            log.info('segmented_prefill from=%d to=%d of=%d segment=%d segments=%d ms=%d', start, position, total, segment,
                     len(timings), sum(timings))
        self._segmented = {'segment_tokens': segment, 'prefilled_tokens': position - start,
                           'segments': (position - start) // segment, 'segment_ms': timings}
        return position - start

    def finish(self, tokens) -> int:
        """Record the tokens whose keys/values the cache now holds (prompt at least, generated tokens when known)."""
        if self.cache is None:
            return 0
        tokens = list(tokens)
        length = min(self.length(), len(tokens))
        self._set_length(length)
        self.tokens = tuple(tokens[:length])
        return length

    def _drop_graph(self):
        # A captured graph keeps a private memory pool until it is reset (PyTorch CUDA Graphs): reset it explicitly.
        # reset() also frees the cuBLAS workspace of this decoder's capture stream, which no other live graph uses.
        graph, self.graph = self.graph, None
        self.inp = self.pos = self.pid = self.mask = self.logits = None
        if graph is not None:
            handle = self._stream.cuda_stream if self._stream is not None else None
            with _CAPTURE_LOCK:
                try:
                    graph.reset()
                except Exception:
                    pass
                if _GRAPH_STREAMS.get(handle) is self:
                    del _GRAPH_STREAMS[handle]

    def forget(self):
        self._drop_graph()
        self.cache = None
        self.capacity = 0
        self.tokens = ()
        self.key = None

    @property
    def receipt(self):
        return {'version': VERSION + '+resident', 'max_cache_len': self.capacity, 'captured': self.graph is not None,
                'captures': self.captures, 'replayed_tokens': self._request_replays, 'eager_fallback': self.failed,
                'prefix_loaded_tokens': self._reused, 'cache_grown': self._grown,
                'segmented_prefill': self._segmented}

    def __enter__(self):
        # Contract (Accelerate hooks): an instance-level forward may already exist; it is saved and restored as is.
        self._had_instance_forward = 'forward' in self.base.__dict__
        self._instance_forward = self.base.__dict__.get('forward')
        self.original = self.base.forward
        self.base.forward = self._forward
        return self

    def __exit__(self, *_):
        if self._had_instance_forward:
            self.base.forward = self._instance_forward
        else:
            self.base.__dict__.pop('forward', None)
        return False

    def _capture(self, input_ids, position: int):
        torch = self._torch
        self.inp = input_ids.detach().clone()
        self.pos = torch.tensor([position], device=input_ids.device)
        self.pid = self.pos.view(1, 1).clone()
        self.mask = torch.full((1, 1, 1, self.capacity), torch.finfo(self.dtype).min,
                               device=input_ids.device, dtype=self.dtype)
        self.mask[..., :position + 1] = 0
        kwargs = dict(past_key_values=self.cache, cache_position=self.pos, position_ids=self.pid,
                      attention_mask=self.mask, use_cache=True, logits_to_keep=1)
        stream = self._stream = _private_capture_stream(self)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):  # warm-up writes this token's own key/value at `position`
                self.original(self.inp, **kwargs)
        torch.cuda.current_stream().wait_stream(stream)
        self._set_length(position)
        graph = torch.cuda.CUDAGraph()
        # Other model owners' threads may allocate meanwhile (thread_local mode keeps their calls legal); the lock
        # holds back their empty_cache, which the allocator refuses while a capture is underway.
        with _CAPTURE_LOCK, torch.cuda.graph(graph, stream=stream, capture_error_mode='thread_local'):
            self.logits = self.original(self.inp, **kwargs).logits
        with _CAPTURE_LOCK:
            _GRAPH_STREAMS[stream.cuda_stream] = self
        self.graph = graph
        self.captures += 1
        self._fresh = False

    def _forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                 cache_position=None, logits_to_keep=0, **kwargs):
        single = (input_ids is not None and input_ids.dim() == 2 and tuple(input_ids.shape) == (1, 1)
                  and kwargs.get('inputs_embeds') is None
                  and past_key_values is self.cache and self.failed is None)
        if not single:
            return self.original(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                 past_key_values=past_key_values, cache_position=cache_position,
                                 logits_to_keep=logits_to_keep, **kwargs)
        position = int(cache_position[-1]) if cache_position is not None else int(self.cache.get_seq_length())
        if self.graph is None:
            try:
                self._capture(input_ids, position)
            except Exception as error:  # capture unsupported here: this cache continues eagerly
                torch = self._torch
                try:
                    torch.cuda.synchronize()  # surface a deferred CUDA error before continuing
                except Exception as deferred:
                    error = deferred
                self.failed = type(error).__name__ + ': ' + str(error)[:200]
                self.graph = None
                self._set_length(position)
                return self.original(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                     past_key_values=past_key_values, cache_position=cache_position,
                                     logits_to_keep=logits_to_keep, **kwargs)
        if self._fresh:
            # A new request on a kept graph: only positions up to the current one are visible.
            self.mask.fill_(self._torch.finfo(self.dtype).min)
            self.mask[..., :position + 1] = 0
            self._fresh = False
        self.inp.copy_(input_ids)
        self.pos.fill_(position)
        self.pid.fill_(position)
        self.mask[..., position] = 0
        self.graph.replay()
        self.replays += 1
        self._request_replays += 1
        from transformers.modeling_outputs import CausalLMOutputWithPast
        return CausalLMOutputWithPast(logits=self.logits.clone(), past_key_values=self.cache)


def _roll_update(layer, index):
    """The native full-window, single-token update of a StaticSlidingWindowLayer (Transformers 5.14), with its
    ``[-1]`` index tensor allocated once: creating it at every token copies from the host, which a graph cannot
    capture. Same operations, same values; every other update goes to the native method."""
    native = layer.update

    def update(key_states, value_states, *args, **kwargs):
        if not (layer.is_initialized and key_states.shape[-2] == 1
                and layer.cumulative_length_int >= layer.max_cache_len):
            return native(key_states, value_states, *args, **kwargs)
        layer.cumulative_length_int += 1
        new_keys = layer.keys.roll(-1, dims=-2)
        new_values = layer.values.roll(-1, dims=-2)
        new_keys[:, :, index] = key_states
        new_values[:, :, index] = value_states
        layer.keys.copy_(new_keys)
        layer.values.copy_(new_values)
        return layer.keys, layer.values
    return update


class VisionLanguageDecode:
    """Captured decode graph of Gemma's language model for one request (2026-11-14, user decision).

    Gemma's base weights are file-backed (native_residency) and its vocabulary is read in tiles (staged_weights), so
    the resident path above never applied to it. Here, at the request's first decoded token whose sliding layers are
    full, the residency holds the language model's weights on CUDA at fixed addresses (NativeResidency.hold) and the
    language model's forward is captured once; every later token replays it. The vocabulary stays outside the graph:
    the input embedding and the output projection read their tiles eagerly before and after each replay. The masks
    are built by Transformers at every step, exactly as on the eager path, and copied into the graph's buffers. The
    sliding layers keep their native update (index allocated once) and their Python length is advanced after each
    replay. Same weights, same kernels, same order as the eager path; the graph and the hold end with the request.
    A step whose branch or input shapes differ from the captured ones is captured again (the window filling up is
    one such change); past MAX_CAPTURES, or after a failed capture, the request continues on the eager path.
    """
    MAX_CAPTURES = 3

    def __init__(self, base, residency, cancel=None):
        import torch
        _guard_empty_cache()
        self._torch = torch
        self.base = base
        self.language = base.model.language_model
        self.residency = residency
        self.cancel = cancel
        self.graph = self.cache = self.signature = None
        self.failed = None
        self.emb = self.pid = self.out = None
        self.masks = {}
        self.kwargs = {}
        self.captures = self.replays = self.eager_steps = 0
        self.held_bytes = 0
        self._hold = None
        self._patched = []
        self._stream = None
        self.original = None

    @property
    def receipt(self):
        return {'version': VERSION + '+vision_language', 'captured': self.graph is not None,
                'captures': self.captures, 'replayed_tokens': self.replays, 'eager_steps': self.eager_steps,
                'eager_fallback': self.failed, 'held_bytes': self.held_bytes}

    def __enter__(self):
        self._had_instance_forward = 'forward' in self.language.__dict__
        self._instance_forward = self.language.__dict__.get('forward')
        self.original = self.language.forward
        self.language.forward = self._forward
        return self

    def __exit__(self, *_):
        try:
            if self._had_instance_forward:
                self.language.forward = self._instance_forward
            else:
                self.language.__dict__.pop('forward', None)
            self._drop()
        finally:
            hold, self._hold = self._hold, None
            if hold is not None:
                hold.close()
        return False

    def _drop(self):
        graph, self.graph = self.graph, None
        self.emb = self.pid = self.out = None
        self.masks = {}
        if graph is not None:
            handle = self._stream.cuda_stream if self._stream is not None else None
            with _CAPTURE_LOCK:
                try:
                    graph.reset()
                except Exception:
                    pass
                if _GRAPH_STREAMS.get(handle) is self:
                    del _GRAPH_STREAMS[handle]
        for layer in self._patched:
            layer.__dict__.pop('update', None)
        self._patched = []

    @staticmethod
    def _layers(cache):
        return list(getattr(cache, 'layers', ()) or ())

    def _ready(self, cache):
        layers = self._layers(cache)
        return bool(layers) and all(getattr(layer, 'is_initialized', False) for layer in layers)

    def _signature(self, cache, attention_mask, kwargs, use_cache):
        # A sliding layer takes its index-copy branch until its window is full, then its roll branch: each branch
        # has its own graph, so the window state belongs to the signature (one recapture when the window fills).
        return (tuple(layer.cumulative_length_int >= layer.max_cache_len for layer in self._layers(cache)
                      if getattr(layer, 'is_sliding', False)),
                tuple(sorted((key, None if value is None else (tuple(value.shape), str(value.dtype)))
                             for key, value in attention_mask.items())),
                tuple(sorted((key, repr(value)) for key, value in kwargs.items())), use_cache)

    def _state(self, cache):
        """Snapshot of everything an eager warm-up forward changes in the cache."""
        state = []
        for layer in self._layers(cache):
            if getattr(layer, 'is_sliding', False):
                state.append((layer, layer.keys.clone(), layer.values.clone(), layer.cumulative_length_int,
                              layer.cumulative_length.clone()))
            else:
                state.append((layer, None, None, None, layer.cumulative_length.clone()))
        return state

    @staticmethod
    def _restore(state):
        for layer, keys, values, length, counter in state:
            if keys is not None:
                layer.keys.copy_(keys)
                layer.values.copy_(values)
                layer.cumulative_length_int = length
            layer.cumulative_length.copy_(counter)

    def _capture(self, cache, attention_mask, position_ids, inputs_embeds, use_cache, kwargs):
        from contextlib import ExitStack
        torch = self._torch
        if self._hold is None:
            hold = ExitStack()
            self.held_bytes = hold.enter_context(self.residency.hold(self.language, cancel=self.cancel))
            self._hold = hold
        for layer in self._layers(cache):
            if getattr(layer, 'is_sliding', False) and 'update' not in layer.__dict__:
                layer.update = _roll_update(layer, torch.tensor([-1], dtype=int, device=layer.device))
                self._patched.append(layer)
        self.emb = inputs_embeds.detach().clone()
        self.pid = position_ids.detach().clone()
        self.masks = {key: None if value is None else value.detach().clone() for key, value in attention_mask.items()}
        self.kwargs = dict(kwargs)
        call = dict(attention_mask=self.masks, position_ids=self.pid, past_key_values=cache, inputs_embeds=self.emb,
                    use_cache=use_cache, **self.kwargs)
        state = self._state(cache)
        stream = self._stream = _private_capture_stream(self)
        try:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):  # warm-up on the capture stream; its cache writes are undone below
                    self.original(**call)
            torch.cuda.current_stream().wait_stream(stream)
            self._restore(state)
            graph = torch.cuda.CUDAGraph()
            # Other model owners' threads may allocate meanwhile (thread_local mode keeps their calls legal); the lock
            # holds back their empty_cache, which the allocator refuses while a capture is underway.
            with _CAPTURE_LOCK, torch.cuda.graph(graph, stream=stream, capture_error_mode='thread_local'):
                self.out = self.original(**call).last_hidden_state
            # The capture ran the Python side of each update (sliding lengths) without executing its kernels.
            self._restore(state)
        except BaseException:
            try:
                torch.cuda.synchronize()
            finally:
                self._restore(state)
                self.emb = self.pid = self.out = None
                self.masks = {}
            raise
        with _CAPTURE_LOCK:
            _GRAPH_STREAMS[stream.cuda_stream] = self
        self.graph, self.cache = graph, cache
        self.captures += 1

    def _forward(self, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None,
                 use_cache=None, **kwargs):
        def eager():
            return self.original(attention_mask=attention_mask, position_ids=position_ids,
                                 past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                                 use_cache=use_cache, **kwargs)
        torch = self._torch
        single = (self.failed is None and inputs_embeds is not None and kwargs.get('input_ids') is None
                  and tuple(inputs_embeds.shape[:2]) == (1, 1) and isinstance(attention_mask, dict)
                  and position_ids is not None and tuple(position_ids.shape) == (1, 1)
                  and past_key_values is not None
                  and not any(isinstance(value, torch.Tensor) for value in kwargs.values())
                  and all(value is None or isinstance(value, torch.Tensor) for value in attention_mask.values())
                  and self._ready(past_key_values))
        if not single:
            if self.graph is not None:
                self.eager_steps += 1
            return eager()
        signature = self._signature(past_key_values, attention_mask, kwargs, use_cache)
        if self.graph is not None and (signature != self.signature or past_key_values is not self.cache):
            self._drop()  # another branch or input shape: captured again below, at most MAX_CAPTURES per request
        if self.graph is None:
            if self.captures >= self.MAX_CAPTURES:
                self.eager_steps += 1
                return eager()
            try:
                self._capture(past_key_values, attention_mask, position_ids, inputs_embeds, use_cache, kwargs)
                self.signature = signature
            except (InterruptedError, KeyboardInterrupt):
                raise
            except Exception as error:  # capture unsupported here: this request continues eagerly
                self.failed = type(error).__name__ + ': ' + str(error)[:200]
                self._drop()
                return eager()
        self.emb.copy_(inputs_embeds)
        self.pid.copy_(position_ids)
        for key, value in attention_mask.items():
            if value is not None:
                self.masks[key].copy_(value)
        self.graph.replay()
        self.replays += 1
        for layer in self._layers(self.cache):
            if getattr(layer, 'is_sliding', False):
                layer.cumulative_length_int += 1
        from transformers.modeling_outputs import BaseModelOutputWithPast
        return BaseModelOutputWithPast(last_hidden_state=self.out.clone(), past_key_values=self.cache)


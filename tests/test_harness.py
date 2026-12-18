"""A real, tiny Transformers model with CUDA operations stubbed for CPU tests."""

import importlib.util
import os
import threading
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from swiftlean import ResidentDecode, TextHarness, VisionLanguageDecode

HAS_ML = all(importlib.util.find_spec(p) for p in ("torch", "transformers"))


def tiny_model(device):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(99)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=8192,
        bos_token_id=1,
        eos_token_id=None,
        pad_token_id=0,
        use_sliding_window=False,
    )
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).eval().to(device)
    if device == "cuda":
        model.half()
    return model


@unittest.skipUnless(HAS_ML, "Install PyTorch and Transformers to test generation")
class TestHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        cls.model = tiny_model("cpu")

    def setUp(self):
        patches = ExitStack()
        self.addCleanup(patches.close)
        for target in ("_guard_empty_cache",):
            patches.enter_context(patch("graph_decode." + target))
        for name in ("synchronize", "empty_cache"):
            patches.enter_context(patch.object(self.torch.cuda, name))
        patches.enter_context(
            patch.object(
                ResidentDecode, "_capture", side_effect=RuntimeError("CPU fixture")
            )
        )
        self.host = TextHarness(self.model)
        self.addCleanup(self.host.forget)

    def check(self, prompt, scope="demo", n=4, segment=3):
        ids = self.torch.tensor([prompt])
        with self.torch.inference_mode():
            baseline = self.model.generate(
                input_ids=ids,
                attention_mask=self.torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=n,
                disable_compile=True,
            )
        original = self.model.forward
        result = self.host.generate(
            ids, scope=scope, max_new_tokens=n, do_sample=False, segment=segment
        )
        self.assertEqual(self.model.forward, original)
        self.assertEqual(result.output.tolist(), baseline.tolist())
        self.assertEqual(result.new_ids.shape[-1], n)
        return result

    def test_segmented_and_fallback(self):
        x = self.check([1, 4, 2, 9, 5, 7, 8, 10])
        self.assertEqual(x.receipt["segmented_prefill"]["prefilled_tokens"], 6)
        self.assertIn("CPU fixture", x.receipt["eager_fallback"])

    def test_prefix_reuse(self):
        x = self.check([1, 4, 2, 9, 5, 7, 8])
        keys = self.host.decoder.cache.layers[0].keys.data_ptr()
        y = self.check([1, 4, 2, 9, 5, 7, 8])
        self.assertEqual(y.receipt["prefix_loaded_tokens"], 6)
        self.assertEqual(x.output.tolist(), y.output.tolist())
        self.assertEqual(self.host.decoder.cache.layers[0].keys.data_ptr(), keys)
        z = self.check([1, 4, 2, 9, 6, 17, 11, 20, 30, 2])
        self.assertEqual(z.receipt["prefix_loaded_tokens"], 4)

    def test_isolation(self):
        ids = [1, 2, 3, 4]
        self.check(ids)
        for key in ("other", None, None):
            self.assertEqual(
                self.check(ids, scope=key).receipt["prefix_loaded_tokens"], 0
            )

    def test_growth_beyond_two_granules(self):
        self.check([1, 4, 2, 9, 5])
        d = self.host.decoder
        old = d.cache.layers[0].keys[..., :3, :].clone()
        r = d.prepare(d.key, [1, 4, 2, 17], 2050)
        self.assertEqual(r["capacity_tokens"], 3072)
        self.assertEqual(d.length(), 3)
        self.assertTrue(self.torch.equal(old, d.cache.layers[0].keys[..., :3, :]))
        self.check([1, 4, 2, 17])
        self.assertEqual(d.capacity, 3072)

    def test_cancellation(self):
        event = threading.Event()
        original = self.model.forward
        with self.assertRaises(InterruptedError):
            self.host.generate(
                self.torch.tensor([[1, 2, 3, 4, 5]]),
                max_new_tokens=4,
                segment=2,
                cancel_event=event,
                step=event.set,
            )
        self.assertEqual(original, self.model.forward)
        self.assertIsNone(self.host.decoder.cache)

    def test_step_logits(self):
        torch = self.torch
        ids = torch.tensor([[1, 3, 8, 5, 11, 9, 23]])
        opts = {
            "max_new_tokens": 6,
            "output_logits": True,
            "return_dict_in_generate": True,
            "do_sample": False,
        }
        with torch.inference_mode():
            ref = self.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), **opts
            )
        for _ in range(2):
            result = self.host.generate(ids, scope="scores", segment=2, **opts)
            self.assertEqual(len(result.output.logits), 6)
            for a, b in zip(ref.logits, result.output.logits, strict=True):
                torch.testing.assert_close(a, b)
            self.assertTrue(
                torch.equal(result.new_ids, ref.sequences[:, ids.shape[1] :])
            )

    def test_vision_cleanup(self):
        language = SimpleNamespace(forward=Mock())
        base = SimpleNamespace(model=SimpleNamespace(language_model=language))
        fwd = language.forward
        graph, hold = Mock(), Mock()
        with (
            self.assertRaisesRegex(RuntimeError, "host error"),
            VisionLanguageDecode(base, Mock()) as decoder,
        ):
            self.assertIsNot(language.forward, fwd)
            decoder.graph, decoder._hold = graph, hold
            raise RuntimeError("host error")
        graph.reset.assert_called_once_with()
        hold.close.assert_called_once_with()
        self.assertIs(language.forward, fwd)

    def test_resident_reset(self):
        graph = Mock()
        self.host.decoder.graph = graph
        self.host.forget()
        self.host.forget()
        graph.reset.assert_called_once_with()

    def test_no_segment(self):
        self.assertIsNone(
            self.check([1, 2, 3], segment=None).receipt["segmented_prefill"]
        )

    def test_invalid_request(self):
        for kw in ({"max_new_tokens": 0}, {"max_new_tokens": 2, "segment": -1}):
            with self.assertRaises(ValueError):
                self.host.generate(self.torch.tensor([[1, 2]]), **kw)

    def test_forget(self):
        self.check([1, 2])
        self.host.forget()
        self.assertEqual(self.host.decoder.nbytes(), 0)
        self.assertEqual(self.host.decoder.capacity, 0)
        self.assertEqual(self.host.decoder.tokens, ())


@unittest.skipUnless(
    HAS_ML and os.environ.get("SWIFTLEAN_TEST_CUDA") == "1", "Opt-in CUDA test"
)
class TestCUDA(unittest.TestCase):
    def test_real_graph(self):
        import torch

        self.assertTrue(torch.cuda.is_available(), "CUDA was explicitly requested")
        model = tiny_model("cuda")
        host = TextHarness(model)
        self.addCleanup(host.forget)
        for prompt in ([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 8, 7]):
            ids = torch.tensor([prompt], device="cuda")
            with torch.inference_mode():
                ref = model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=8,
                    do_sample=False,
                    disable_compile=True,
                )
            x = host.generate(
                ids, scope="test", max_new_tokens=8, do_sample=False, segment=3
            )
            self.assertTrue(torch.equal(ref, x.output))
            self.assertGreater(x.receipt["replayed_tokens"], 0, x.receipt)
            self.assertIsNone(x.receipt["eager_fallback"])
        self.assertEqual(host.decoder.captures, 1)


if __name__ == "__main__":
    unittest.main()

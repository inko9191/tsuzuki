#!/usr/bin/env python3
"""The native engine against malformed model files and a failed encode (2026-12 audit). macOS with Metal; needs only
NumPy, CMake and the Xcode command line tools (no pybind11, no model download):

    python3 -I -B scripts/test_native_safety.py

Builds egemma-cli and egemma-engine-test into a temporary directory (-DEGEMMA_BUILD_PYTHON=OFF), writes a tiny random
model in the EmbeddingGemma 300m layout (Gemma 3 text model, mean pooling, one Dense module), and checks that
- the model loads and encodes to finite unit vectors;
- an encode that throws while its compute encoder is open leaves the engine working (under the Metal validation layer,
  which aborts on an encoder released without endEncoding);
- malformed files (a modules.json path outside the folder, JSON of the wrong type, oversized or inconsistent Dense
  headers) are refused with a message, never by aborting the process (an Objective-C exception, or reading out of bounds).
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HIDDEN, FFN, HEADS, KV, HEAD_DIM, VOCAB, LAYERS = 64, 128, 2, 1, 32, 100, 2


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], header_override: dict | None = None,
                      length_override: int | None = None) -> None:
    header, blobs, offset = {}, [], 0
    for name, array in tensors.items():
        data = np.ascontiguousarray(array, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    if header_override is not None:
        header = header_override
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", length_override if length_override is not None else len(raw)) + raw + b"".join(blobs))


def tiny_model(directory: Path, seed: int = 0) -> Path:
    """A random EmbeddingGemma 300m-shaped model: small enough to load in a second."""
    rng = np.random.default_rng(seed)
    w = lambda *shape: (rng.standard_normal(shape) * 0.05).astype(np.float32)  # noqa: E731
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps({
        "model_type": "gemma3_text", "use_bidirectional_attention": True, "hidden_size": HIDDEN, "intermediate_size": FFN,
        "num_hidden_layers": LAYERS, "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HEAD_DIM,
        "vocab_size": VOCAB, "max_position_embeddings": 512, "rms_norm_eps": 1e-6, "query_pre_attn_scalar": HEAD_DIM,
        "sliding_window": 16, "_sliding_window_pattern": 2, "rope_theta": 1e6, "rope_local_base_freq": 1e4,
        "hidden_activation": "gelu_pytorch_tanh", "layer_types": ["sliding_attention", "full_attention"]}))
    (directory / "modules.json").write_text(json.dumps([
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.models.Dense"},
        {"idx": 3, "name": "3", "path": "3_Normalize", "type": "sentence_transformers.models.Normalize"}]))
    (directory / "1_Pooling").mkdir(exist_ok=True)
    (directory / "1_Pooling" / "config.json").write_text(json.dumps({"pooling_mode_mean_tokens": True, "include_prompt": True}))
    (directory / "2_Dense").mkdir(exist_ok=True)
    (directory / "2_Dense" / "config.json").write_text(json.dumps({"bias": False, "activation_function": "torch.nn.modules.linear.Identity"}))
    write_safetensors(directory / "2_Dense" / "model.safetensors", {"linear.weight": w(HIDDEN, HIDDEN) + np.eye(HIDDEN, dtype=np.float32)})
    tensors = {"embed_tokens.weight": w(VOCAB, HIDDEN), "norm.weight": w(HIDDEN)}
    for i in range(LAYERS):
        p = f"layers.{i}."
        tensors |= {p + "self_attn.q_proj.weight": w(HEADS * HEAD_DIM, HIDDEN), p + "self_attn.k_proj.weight": w(KV * HEAD_DIM, HIDDEN),
                    p + "self_attn.v_proj.weight": w(KV * HEAD_DIM, HIDDEN), p + "self_attn.o_proj.weight": w(HIDDEN, HEADS * HEAD_DIM),
                    p + "self_attn.q_norm.weight": w(HEAD_DIM), p + "self_attn.k_norm.weight": w(HEAD_DIM),
                    p + "mlp.gate_proj.weight": w(FFN, HIDDEN), p + "mlp.up_proj.weight": w(FFN, HIDDEN), p + "mlp.down_proj.weight": w(HIDDEN, FFN)}
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            tensors[p + n + ".weight"] = w(HIDDEN)
    write_safetensors(directory / "model.safetensors", tensors)
    return directory


@unittest.skipUnless(platform.system() == "Darwin" and shutil.which("cmake"), "macOS with Metal and CMake")
class NativeSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="egemma-safety-"))
        build = cls.tmp / "build"
        for command in (["cmake", "-S", str(ROOT), "-B", str(build), "-DEGEMMA_BUILD_PYTHON=OFF", "-DEGEMMA_BUILD_TESTS=ON"],
                        ["cmake", "--build", str(build), "-j", "8"]):
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"{' '.join(command)} failed:\n{result.stdout[-3000:]}{result.stderr[-3000:]}")
        cls.cli, cls.harness = build / "egemma-cli", build / "egemma-engine-test"
        cls.good = tiny_model(cls.tmp / "good")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def encode(self, model: Path, lines: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(self.cli), "--model-dir", str(model), "--dim", str(HIDDEN)], input=lines, capture_output=True,
                              text=True, timeout=120, env={**os.environ, **env})

    def copy_model(self, name: str) -> Path:
        target = self.tmp / name
        shutil.copytree(self.good, target)
        return target

    def refused(self, model: Path, pattern: str) -> None:
        result = self.encode(model, "[2, 5, 7]\n")
        self.assertEqual(result.returncode, 1, f"refused with a message, not aborted (exit {result.returncode}): {result.stderr}")
        self.assertIn(pattern, result.stderr)

    def test_the_tiny_model_encodes_to_unit_vectors(self) -> None:
        result = self.encode(self.good, "[2, 5, 7, 9]\n{\"input_ids\": [[3, 4], [5]], \"attention_mask\": [[1, 1], [1]]}\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        vectors = [np.array(json.loads(line)) for line in result.stdout.splitlines()]
        self.assertEqual(len(vectors), 3)
        for v in vectors:
            self.assertEqual(v.shape, (HIDDEN,))
            self.assertTrue(np.all(np.isfinite(v)))
            self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=4)

    def test_an_encode_that_fails_with_its_encoder_open_leaves_the_engine_working(self) -> None:
        result = subprocess.run([str(self.harness), str(self.good), str(HIDDEN)], capture_output=True, text=True, timeout=120,
                                env={**os.environ, "MTL_DEBUG_LAYER": "1"})
        self.assertEqual(result.returncode, 0, f"exit {result.returncode}: {result.stderr[-2000:]}")
        self.assertEqual(json.loads(result.stdout.strip())["ok"], True)

    def test_a_token_outside_the_vocabulary_is_refused(self) -> None:
        result = self.encode(self.good, f"[2, {VOCAB + 5}]\n")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Token ID out of vocabulary", result.stderr)

    def test_module_paths_must_stay_inside_the_model_directory(self) -> None:
        for name, path, message in (("dotdot", "../1_Pooling", "must stay inside the model directory"),
                                    ("absolute", str(self.good / "1_Pooling"), "must be a relative path")):
            model = self.copy_model(name)
            modules = json.loads((model / "modules.json").read_text())
            modules[1]["path"] = path
            (model / "modules.json").write_text(json.dumps(modules))
            self.refused(model, message)

    def test_json_of_the_wrong_type_is_refused_not_an_objective_c_exception(self) -> None:
        cases = {
            "module-not-object": ("modules.json", lambda m: m.__setitem__(1, "1_Pooling"), "Expected a JSON object: modules.json entry 1"),
            "type-not-string": ("modules.json", lambda m: m[0].__setitem__("type", 7), "Expected a JSON string: type of modules.json entry 0"),
            "config-array": ("config.json", None, "Expected a JSON object: config.json"),
            "pool-flag-list": ("1_Pooling/config.json", lambda p: p.__setitem__("include_prompt", [True]), "Expected a boolean: include_prompt"),
            "dense-activation-number": ("2_Dense/config.json", lambda d: d.__setitem__("activation_function", 1), "identity activation"),
        }
        for name, (file, change, message) in cases.items():
            model = self.copy_model(name)
            path = model / file
            if change is None:
                path.write_text("[1, 2]")
            else:
                value = json.loads(path.read_text())
                change(value)
                path.write_text(json.dumps(value))
            with self.subTest(name):
                self.refused(model, message)

    def test_safetensors_entries_and_dense_headers_are_checked(self) -> None:
        model = self.copy_model("entry-not-object")
        write_safetensors(model / "model.safetensors", {}, header_override={"embed_tokens.weight": "not an object"})
        self.refused(model, "Expected a JSON object: safetensors entry embed_tokens.weight")

        model = self.copy_model("dense-header-length")
        dense = model / "2_Dense" / "model.safetensors"
        write_safetensors(dense, {"linear.weight": np.eye(HIDDEN, dtype=np.float32)}, length_override=2**40)
        self.refused(model, "Invalid Dense safetensors header length")

        model = self.copy_model("dense-huge-out")
        header = {"linear.weight": {"dtype": "F32", "shape": [2**31, HIDDEN], "data_offsets": [0, 2**31 * HIDDEN * 4]}}
        write_safetensors(model / "2_Dense" / "model.safetensors", {}, header_override=header)
        self.refused(model, "0 < out <= 65536")

        model = self.copy_model("dense-offsets")
        header = {"linear.weight": {"dtype": "F32", "shape": [HIDDEN, HIDDEN], "data_offsets": [HIDDEN * HIDDEN * 4, 0]}}
        write_safetensors(model / "2_Dense" / "model.safetensors", {}, header_override=header)
        self.refused(model, "Invalid Dense data length")


if __name__ == "__main__":
    unittest.main(verbosity=1)

"""egemma-server's HTTP layer, batcher and startup with a fake engine and tokenizer (no Metal build, no model):

    python3 -I -B server/tests/test_app.py

macOS (metrics reads libproc) with NumPy. Covers the 2026-12 audit: HTTP/1.1 framing when the body is not read,
malformed Content-Length / Transfer-Encoding / short or non-UTF-8 bodies, explicit nulls, empty token rows, IPv6
binding, the request queue's limit, cancelled and post-stop jobs, the cold-start clock, and the warmup prompt.
"""
from __future__ import annotations

import contextlib
import io
import json
import platform
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from http import HTTPStatus
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
SERVER = Path(__file__).resolve().parents[1]
REPO = SERVER.parent
sys.path.insert(0, str(SERVER))

if platform.system() == "Darwin":
    import numpy as np

    from egemma_server import app as app_module
    from egemma_server.app import Service, Settings, serve
    from egemma_server.batcher import Batcher, QueueFull, Stopped
    from egemma_server.metrics import Clock


class FakeTokenizer:
    """Token ids: one per word (hashed), BOS 2 first; an empty text has no tokens at all."""
    pad_id = 0

    def __init__(self, prompts=None):
        self.prompts = prompts if prompts is not None else {"query": "q: ", "document": "d: "}

    def task_names(self):
        return sorted(self.prompts)

    def prompt_for(self, task):
        if task is None or task.lower() == "none":
            return None
        if task.lower() == "default":
            return None
        if task not in self.prompts:
            raise KeyError(task)
        return self.prompts[task]

    def encode(self, texts, prompt):
        out = []
        for text in texts:
            words = ((prompt or "") + text).split()
            out.append([2] + [3 + (sum(map(ord, w)) % 90) for w in words] if words else [])
        return out


class FakeEngine:
    """Unit vectors from the ids; `gate` (an Event) holds every call until it is set."""

    def __init__(self, gate=None):
        self.gate, self.calls = gate, []

    def encode(self, ids, mask, dim):
        self.calls.append(ids.shape)
        if self.gate is not None:
            self.gate.wait(10)
        v = np.zeros((ids.shape[0], dim), np.float32)
        v[np.arange(ids.shape[0]), ids[:, 0] % dim] = 1
        return v

    def profile(self):
        return "{}"


def make_service(engine=None, request_timeout=5.0, max_queue=1024, api_key=None):
    service = Service(Settings("m", None, 768, 64, 16, request_timeout, api_key, 0.1), Clock())
    service.tokenizer = FakeTokenizer()
    service.batcher = Batcher(engine or FakeEngine(), 0, service.stats, 768, 4096, 64, 0.5, max_queue)
    service.set_state("ready")
    return service


def raw_request(port, data: bytes, host="127.0.0.1", family=socket.AF_INET, read_all=True, timeout=5.0):
    """Sends raw bytes; returns everything the server sent until it closed the connection (or the timeout)."""
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect((host, port))
        s.sendall(data)
        chunks = []
        try:
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                if not read_all:
                    break
        except socket.timeout:
            chunks.append(b"<<timeout>>")
        return b"".join(chunks)


def post(port, body: bytes, headers: dict[str, str] | None = None, host="127.0.0.1") -> bytes:
    lines = ["POST /v1/embeddings HTTP/1.1"]
    h = {"Host": f"{host}:{port}" if ":" not in host else f"[{host}]:{port}", "Content-Type": "application/json",
         "Content-Length": str(len(body)), "Connection": "close", **(headers or {})}
    lines += [f"{k}: {v}" for k, v in h.items() if v is not None]
    return ("\r\n".join(lines) + "\r\n\r\n").encode() + body


def status_of(response: bytes) -> int:
    return int(response.split(b" ", 2)[1])


def body_of(response: bytes) -> dict:
    return json.loads(response.split(b"\r\n\r\n", 1)[1].split(b"<<timeout>>")[0] or b"{}")


@unittest.skipUnless(platform.system() == "Darwin", "egemma-server runs on macOS (metrics reads libproc)")
class HttpTests(unittest.TestCase):
    def setUp(self):
        self.service = make_service()
        self.server, self.thread = serve("127.0.0.1", 0, self.service)
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.service.batcher.stop()

    def test_an_error_before_the_body_is_read_closes_the_connection(self):
        """The unread body was read as the next request on the kept-alive connection (HTTP/1.1 framing)."""
        body = json.dumps({"input": "GET /stats HTTP/1.1"}).encode()
        first = post(self.port, body, {"Content-Type": "text/plain", "Connection": None})
        second = post(self.port, json.dumps({"input": "hi"}).encode(), {"Connection": None})
        response = raw_request(self.port, first + second, timeout=2)
        self.assertEqual(status_of(response), 415)
        self.assertIn(b"Connection: close", response)
        self.assertEqual(response.count(b"HTTP/1.1 "), 1, "nothing more is read from that connection")
        self.assertNotIn(b"<<timeout>>", response, "the server closed it")
        # A request whose body was read keeps the connection.
        ok = post(self.port, json.dumps({"input": "hi"}).encode(), {"Connection": None})
        both = raw_request(self.port, ok + ok, timeout=1)
        self.assertEqual(both.count(b"HTTP/1.1 200"), 2)

    def test_malformed_lengths_encodings_and_bodies_are_400_not_500(self):
        for name, data in {
            "Content-Length abc": post(self.port, b"{}", {"Content-Length": "abc"}),
            "negative Content-Length": post(self.port, b"{}", {"Content-Length": "-5"}),
            "chunked": b"POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                       b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n2\r\n{}\r\n0\r\n\r\n" % self.port,
            "not UTF-8": post(self.port, b'{"input": "\xff\xfe"}'),
        }.items():
            response = raw_request(self.port, data)
            with self.subTest(name):
                self.assertEqual(status_of(response), 400, response[:300])
                self.assertEqual(body_of(response)["error"]["type"], "invalid_request_error")
        # A body shorter than its Content-Length: the client stops sending.
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(post(self.port, b'{"input": "x"}', {"Content-Length": "100"}))
            s.shutdown(socket.SHUT_WR)
            response = b""
            while chunk := s.recv(65536):
                response += chunk
        self.assertEqual(status_of(response), 400)
        self.assertIn("ended after 14 of 100 bytes", body_of(response)["error"]["message"])
        self.assertEqual(self.service.stats.snapshot()["errors"], 5)

    def test_explicit_nulls_mean_the_defaults(self):
        body = {"input": "a b", "dimensions": None, "encoding_format": None, "task": None, "prompt": None, "prompt_name": None}
        response = raw_request(self.port, post(self.port, json.dumps(body).encode()))
        self.assertEqual(status_of(response), 200, response[:400])
        data = body_of(response)
        self.assertEqual(len(data["data"][0]["embedding"]), 768)
        both = {"input": "a", "prompt": "p: ", "task": None}
        self.assertEqual(status_of(raw_request(self.port, post(self.port, json.dumps(both).encode()))), 200)
        conflict = {"input": "a", "prompt": "p: ", "task": "query"}
        self.assertEqual(body_of(raw_request(self.port, post(self.port, json.dumps(conflict).encode())))["error"]["code"],
                         "conflicting_parameters")

    def test_an_input_without_tokens_is_refused(self):
        response = raw_request(self.port, post(self.port, json.dumps({"input": ["ok", ""], "task": "none"}).encode()))
        self.assertEqual(status_of(response), 400)
        self.assertEqual(body_of(response)["error"]["code"], "empty_input")

    def test_a_failing_stats_answers_500(self):
        with mock.patch.object(self.service, "snapshot", side_effect=OSError("libproc")):
            response = raw_request(self.port, f"GET /stats HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nConnection: close\r\n\r\n".encode())
        self.assertEqual(status_of(response), 500)
        self.assertIn("libproc", body_of(response)["error"]["message"])


@unittest.skipUnless(platform.system() == "Darwin", "egemma-server runs on macOS")
class BindingTests(unittest.TestCase):
    def test_ipv6_loopback_binds_and_takes_its_host_header(self):
        try:
            probe = socket.socket(socket.AF_INET6)
            probe.bind(("::1", 0))
            probe.close()
        except OSError:
            self.skipTest("no IPv6 loopback")
        service = make_service()
        server, _ = serve("::1", 0, service)
        try:
            port = server.server_address[1]
            response = raw_request(port, post(port, json.dumps({"input": "hi"}).encode(), host="::1"), host="::1",
                                   family=socket.AF_INET6)
            self.assertEqual(status_of(response), 200)
            evil = raw_request(port, post(port, b'{"input": "hi"}', {"Host": "evil.example"}), host="::1", family=socket.AF_INET6)
            self.assertEqual(status_of(evil), 403)
        finally:
            server.shutdown()
            server.server_close()
            service.batcher.stop()


@unittest.skipUnless(platform.system() == "Darwin", "egemma-server runs on macOS")
class BatcherTests(unittest.TestCase):
    def test_a_full_queue_and_a_stopped_batcher_refuse_new_jobs(self):
        gate = threading.Event()
        engine = FakeEngine(gate)
        service = make_service(engine, max_queue=2)
        batcher = service.batcher
        first = batcher.submit([[2, 5]], 768)  # taken by the worker, held at the gate
        time.sleep(0.2)
        batcher.submit([[2, 6]], 768)
        batcher.submit([[2, 7]], 768)
        with self.assertRaises(QueueFull):
            batcher.submit([[2, 8]], 768)
        with self.assertRaises(app_module.ApiError) as caught:
            service.embed({"input": "x"})
        self.assertEqual((caught.exception.status, caught.exception.code), (HTTPStatus.SERVICE_UNAVAILABLE, "queue_full"))
        gate.set()
        first.future.result(timeout=5)
        batcher.stop()
        with self.assertRaises(Stopped):
            batcher.submit([[2, 9]], 768)
        with self.assertRaises(app_module.ApiError) as stopped:
            service.embed({"input": "x"})
        self.assertEqual(stopped.exception.status, HTTPStatus.SERVICE_UNAVAILABLE)

    def test_a_request_that_timed_out_is_not_computed(self):
        gate = threading.Event()
        engine = FakeEngine(gate)
        service = make_service(engine, request_timeout=0.3)
        held = service.batcher.submit([[2, 5, 6, 7, 8, 9, 10]], 768)  # occupies the engine
        time.sleep(0.2)
        with self.assertRaises(app_module.ApiError) as caught:
            service.embed({"input": "late request"})
        self.assertEqual(caught.exception.status, HTTPStatus.GATEWAY_TIMEOUT)
        gate.set()
        held.future.result(timeout=5)
        time.sleep(0.3)
        self.assertEqual(len(engine.calls), 1, "the cancelled job never reached the engine")
        self.assertEqual(service.embed({"input": "after"})["object"], "list", "and the batcher still works")
        service.batcher.stop()


@unittest.skipUnless(platform.system() == "Darwin", "egemma-server runs on macOS")
class ClockTests(unittest.TestCase):
    def test_marks_and_reports_from_different_threads(self):
        clock = Clock()
        stop, errors = threading.Event(), []

        def report():
            while not stop.is_set():
                try:
                    clock.report()
                except RuntimeError as error:  # dictionary changed size during iteration
                    errors.append(error)

        reader = threading.Thread(target=report)
        reader.start()
        for k in range(50_000):
            clock.mark(f"m{k}")
        stop.set()
        reader.join()
        self.assertEqual(errors, [])


@unittest.skipUnless(platform.system() == "Darwin", "egemma-server runs on macOS")
class StartupTests(unittest.TestCase):
    def test_the_warmup_uses_the_default_task_not_query(self):
        """A model whose prompts have no "query" failed its warmup, so the server never became ready."""
        from egemma_server import __main__ as main_module

        model = Path(tempfile.mkdtemp(prefix="egemma-model-"))
        (model / "config.json").write_text(json.dumps({"model_type": "gemma3_text"}))
        native = types.SimpleNamespace(Engine=lambda *args: types.SimpleNamespace(
            info=lambda: "{}", profile=lambda: "{}", encode=FakeEngine().encode))

        class Ready(threading.Event):
            def wait(self, timeout=None):  # the server is stopped as soon as it is ready
                return True

        out = io.StringIO()
        with mock.patch("egemma_server.tokenizer.PromptTokenizer", lambda _dir: FakeTokenizer({"Retrieval": "r: "})), \
                mock.patch.object(main_module.importlib, "import_module", lambda name: native), \
                mock.patch.object(main_module.threading, "Event", Ready), contextlib.redirect_stdout(out):
            code = main_module.main(["--model-dir", str(model), "--build-dir", str(model), "--port", "0"])
        self.assertEqual(code, 0, out.getvalue())
        self.assertEqual(json.loads(out.getvalue().splitlines()[-1])["event"], "ready")


class NativeWrapperTests(unittest.TestCase):
    def test_a_model_without_modality_config_is_plain_text(self):
        """EmbeddingGemma 300m's sentence_bert_config.json has no modality_config."""
        sys.path.insert(0, str(REPO / "native"))
        try:
            import egemma_native
        except ImportError as error:  # NumPy missing
            self.skipTest(str(error))
        model = Path(tempfile.mkdtemp(prefix="egemma-model-"))
        (model / "config_sentence_transformers.json").write_text(json.dumps({"prompts": {"query": "q: "}}))
        (model / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": 2048}))
        transformers = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: object()))
        with mock.patch.dict(sys.modules, {"transformers": transformers}), \
                mock.patch.object(egemma_native, "load_extension", lambda *_: types.SimpleNamespace(Engine=lambda *a: object())):
            pipeline = egemma_native.NativePipeline(model)
        self.assertEqual(pipeline.input_format, "plain")


if __name__ == "__main__":
    unittest.main(verbosity=1)

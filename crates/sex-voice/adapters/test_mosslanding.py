"""Run with python3 -m unittest discover -s crates/sex-voice/adapters -p 'test_*.py'."""

import hashlib
import io
import json
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import mosslanding as bridge


def submit(job_id=11, seed=0, voice_id=0, reference_id=0, model="active", text="Hello"):
    language = b"en"
    model = model.encode()
    text = text.encode()
    return (bridge.header(1, job_id) + struct.pack("<B3xQQQIBBH", 2, seed, voice_id,
                                                  reference_id, 8000, len(language), len(model), len(text))
            + language + model + text)


def _start_http_server(adapter: bridge.Adapter, token: str = ""):
    server = bridge.make_server(adapter, "127.0.0.1", 0, token)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", thread


def _read_length_prefixed_frames(raw: bytes) -> list[dict]:
    frames = []
    at = 0
    while at < len(raw):
        size = struct.unpack_from("<I", raw, at)[0]
        at += 4
        frames.append(bridge.decode_v2(raw[at:at + size]))
        at += size
    return frames


class VoiceAdapterTest(unittest.TestCase):
    def setUp(self):
        self.adapter = bridge.Adapter(fixture=True)

    def tearDown(self):
        self.adapter.close()

    def test_fixture_result_and_audio(self):
        queued = self.adapter.handle(submit(seed=42, model="fixture-v1"))
        self.assertEqual(queued[5], 4)
        self.assertEqual(queued[16], 1)
        running = self.adapter.handle(bridge.header(3, 11))
        self.assertEqual(running[16], 2)
        complete = self.adapter.handle(bridge.header(3, 11))
        self.assertEqual(complete[5], 5)
        self.assertEqual(struct.unpack_from("<Q", complete, 16)[0], 11)
        self.assertEqual(self.adapter.asset(11), bridge.FIXTURE_WAV)
        self.assertEqual(complete[40:72], bridge.hashlib.sha256(bridge.FIXTURE_WAV).digest())

    def test_cancel_never_publishes_asset(self):
        self.adapter.handle(submit(job_id=12))
        cancelled = self.adapter.handle(bridge.header(2, 12))
        self.assertEqual(cancelled[16], 4)
        self.assertEqual(self.adapter.handle(bridge.header(3, 12))[16], 4)
        self.assertIsNone(self.adapter.asset(12))

    def test_rejects_malformed_and_duplicate(self):
        frame = bytearray(submit())
        frame[4] = 99
        with self.assertRaises(bridge.ProtocolError):
            self.adapter.handle(bytes(frame))
        frame[4] = 1
        with self.assertRaises(bridge.ProtocolError):
            self.adapter.handle(bytes(frame) + b"trailing")
        self.adapter.handle(bytes(frame))
        with self.assertRaises(bridge.ProtocolError):
            self.adapter.handle(bytes(frame))

    def test_real_backend_mapping_without_model(self):
        class DeferredPool:
            def submit(self, callback, *args):
                self.callback = (callback, args)
            def shutdown(self, wait):
                pass

        real = bridge.Adapter(fixture=False, voices={8: "voice.wav"})
        real.pool.shutdown(wait=True)
        real.pool = DeferredPool()
        self.addCleanup(real.close)
        queued = real.handle(submit(job_id=20, voice_id=8))
        self.assertEqual(queued[16], 1)
        requests = []

        def fake_urlopen(request, timeout):
            url = request.full_url if hasattr(request, "full_url") else request
            if url.endswith("/api/synthesize"):
                requests.append(json.loads(request.data))
                return io.BytesIO(bridge.FIXTURE_WAV)
            return io.BytesIO(json.dumps({"model_id": "MOSS-TTS-v1.5"}).encode())

        with patch.object(bridge.urllib.request, "urlopen", side_effect=fake_urlopen):
            callback, args = real.pool.callback
            callback(*args)
        answer = real.handle(bridge.header(3, 20))
        self.assertEqual(answer[5], 5)
        self.assertEqual(real.asset(20), bridge.FIXTURE_WAV)
        self.assertEqual(requests[0]["voice"], "voice.wav")
        self.assertEqual(requests[0]["mode"], "clone")


class VoiceAdapterV2Test(unittest.TestCase):
    def setUp(self):
        self.adapter = bridge.Adapter(fixture=True)

    def tearDown(self):
        self.adapter.close()

    def test_v2_capabilities_endpoint(self):
        server, base_url, thread = _start_http_server(self.adapter)
        try:
            with urllib.request.urlopen(base_url + "/v2/capabilities", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                caps = json.load(resp)
            self.assertEqual(caps["accelerator"], "fixture")
            self.assertIn("MOSS-TTS-Local-v1.5", caps["models"])
            self.assertIn("MOSS-TTS-v1.5", caps["models"])
            self.assertIn("MOSS-VoiceGenerator", caps["models"])
            self.assertTrue(caps["streaming"])
            self.assertEqual(caps["max_rvq_codebooks"], 32)
            self.assertTrue(caps["supports_voice_bank"])
            self.assertTrue(caps["supports_per_job_seed"])
            self.assertTrue(caps["supports_per_job_model"])
            self.assertTrue(caps["supports_cooperative_cancel"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_v2_codec_round_trip_and_validation(self):
        sub_msg = {
            "version": 2,
            "kind": bridge.KIND_SUBMIT,
            "job_id": 101,
            "operation": bridge.OP_STREAM_SYNTHESIZE,
            "seed": 1337,
            "voice_id": 7,
            "reference_asset_id": 0,
            "kv_snapshot_id": 55,
            "max_frames": 48000,
            "sample_rate": 48000,
            "channels": 2,
            "rvq_codebooks": 24,
            "flags": bridge.FLAG_STREAMING | bridge.FLAG_USE_VOICE_BANK_KV,
            "language": "en-US",
            "model": "MOSS-TTS-Local-v1.5",
            "text": "Hello SXVC v2",
        }
        encoded = bridge.encode_v2(sub_msg)
        self.assertEqual(bridge.decode_v2(encoded), sub_msg)

        for ctrl_kind in (bridge.KIND_CANCEL, bridge.KIND_GET_STATUS):
            ctrl = {"version": 2, "kind": ctrl_kind, "job_id": 101}
            self.assertEqual(bridge.decode_v2(bridge.encode_v2(ctrl)), ctrl)

        st = {"version": 2, "kind": bridge.KIND_STATUS, "job_id": 101, "state": 2, "progress": 4200, "error": 0}
        self.assertEqual(bridge.decode_v2(bridge.encode_v2(st)), st)

        chunk = {
            "version": 2,
            "kind": bridge.KIND_STREAM_CHUNK,
            "job_id": 101,
            "seq": 3,
            "sample_rate": 48000,
            "channels": 2,
            "rvq_depth_used": 24,
            "is_final": 0,
            "is_speculative_preview": 0,
            "ring_offset": 46080,
            "pcm_len": 16,
            "pcm_s16le": b"\x01\x02" * 8,
        }
        self.assertEqual(bridge.decode_v2(bridge.encode_v2(chunk)), chunk)

        vb = {
            "version": 2,
            "kind": bridge.KIND_VOICE_BANK_READY,
            "job_id": 102,
            "snapshot_id": 55,
            "rvq_frames": 125,
            "kv_pages": 4,
            "kv_bytes": 16384,
            "model_arch": 1,
            "content_hash": hashlib.sha256(b"kv-blob").digest(),
        }
        self.assertEqual(bridge.decode_v2(bridge.encode_v2(vb)), vb)

        # Validation failures: RVQ > 32, invalid sample_rate, invalid channels, invalid flags, missing kv_snapshot_id
        with self.assertRaises(bridge.ProtocolError):
            bridge.submit_v2(job_id=1, text="hi", rvq_codebooks=33)
        with self.assertRaises(bridge.ProtocolError):
            bridge.submit_v2(job_id=1, text="hi", sample_rate=44100)
        with self.assertRaises(bridge.ProtocolError):
            bridge.submit_v2(job_id=1, text="hi", channels=4)
        with self.assertRaises(bridge.ProtocolError):
            bridge.submit_v2(job_id=1, text="hi", flags=0x80)
        with self.assertRaises(bridge.ProtocolError):
            bridge.submit_v2(job_id=1, text="hi", flags=bridge.FLAG_USE_VOICE_BANK_KV, kv_snapshot_id=0)
        with self.assertRaises(bridge.ProtocolError):
            bridge.decode_v2(encoded + b"\x00")

    def test_v2_stream_12_5hz_48khz_stereo_and_seed_reproducibility(self):
        server, base_url, thread = _start_http_server(self.adapter)
        try:
            # 3 chunks of 80 ms @ 48 kHz stereo = 3 * 3840 = 11520 frames; 15360 bytes per chunk
            frame_a = bridge.submit_v2(
                job_id=201,
                operation=bridge.OP_STREAM_SYNTHESIZE,
                seed=999,
                max_frames=11520,
                sample_rate=48000,
                channels=2,
                rvq_codebooks=16,
                flags=bridge.FLAG_STREAMING,
                model="MOSS-TTS-Local-v1.5",
                text="Deterministic streaming test",
            )
            req_a = urllib.request.Request(
                base_url + "/v2/stream",
                data=frame_a,
                headers={"Content-Type": "application/octet-stream"},
                method="POST",
            )
            with urllib.request.urlopen(req_a, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                chunks_a = _read_length_prefixed_frames(resp.read())

            self.assertEqual(len(chunks_a), 3)
            for idx, ch in enumerate(chunks_a):
                self.assertEqual(ch["seq"], idx)
                self.assertEqual(ch["sample_rate"], 48000)
                self.assertEqual(ch["channels"], 2)
                self.assertEqual(ch["rvq_depth_used"], 16)
                self.assertEqual(ch["pcm_len"], 15360)
                self.assertEqual(len(ch["pcm_s16le"]), 15360)
                self.assertEqual(ch["is_final"], 1 if idx == 2 else 0)
                self.assertEqual(ch["ring_offset"], idx * 15360)

            # Same seed -> byte-identical PCM
            frame_b = bridge.submit_v2(
                job_id=202,
                operation=bridge.OP_STREAM_SYNTHESIZE,
                seed=999,
                max_frames=11520,
                sample_rate=48000,
                channels=2,
                rvq_codebooks=16,
                flags=bridge.FLAG_STREAMING,
                model="MOSS-TTS-Local-v1.5",
                text="Deterministic streaming test",
            )
            chunks_b = [bridge.decode_v2(c) for c in self.adapter.stream_v2(frame_b)]
            self.assertEqual([c["pcm_s16le"] for c in chunks_a], [c["pcm_s16le"] for c in chunks_b])

            # Different seed -> different PCM
            frame_c = bridge.submit_v2(
                job_id=203,
                operation=bridge.OP_STREAM_SYNTHESIZE,
                seed=1000,
                max_frames=11520,
                sample_rate=48000,
                channels=2,
                rvq_codebooks=16,
                flags=bridge.FLAG_STREAMING,
                model="MOSS-TTS-Local-v1.5",
                text="Deterministic streaming test",
            )
            chunks_c = [bridge.decode_v2(c) for c in self.adapter.stream_v2(frame_c)]
            self.assertNotEqual(chunks_a[0]["pcm_s16le"], chunks_c[0]["pcm_s16le"])

            # Speculative Klatt preview flag emits seq=0 preview chunk
            frame_preview = bridge.submit_v2(
                job_id=204,
                operation=bridge.OP_STREAM_SYNTHESIZE,
                seed=42,
                max_frames=1920,
                sample_rate=24000,
                channels=1,
                rvq_codebooks=8,
                flags=bridge.FLAG_STREAMING | bridge.FLAG_SPECULATIVE_KLATT_PREVIEW,
                text="Preview test",
            )
            chunks_p = [bridge.decode_v2(c) for c in self.adapter.stream_v2(frame_preview)]
            self.assertEqual(len(chunks_p), 2)
            self.assertEqual(chunks_p[0]["is_speculative_preview"], 1)
            self.assertEqual(chunks_p[0]["rvq_depth_used"], 0)
            self.assertEqual(chunks_p[0]["pcm_len"], 3840)  # 1920 frames * 1 ch * 2 bytes
            self.assertEqual(chunks_p[1]["is_speculative_preview"], 0)
            self.assertEqual(chunks_p[1]["is_final"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_v2_voicebank_create_cache_sha256_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            persisted = bridge.Adapter(fixture=True, voicebank_dir=tmpdir)
            self.addCleanup(persisted.close)
            server, base_url, thread = _start_http_server(persisted)
            try:
                vb_req = bridge.submit_v2(
                    job_id=301,
                    operation=bridge.OP_CREATE_VOICE_BANK,
                    seed=77,
                    voice_id=5,
                    kv_snapshot_id=5001,
                    max_frames=48000,
                    sample_rate=48000,
                    channels=2,
                    rvq_codebooks=24,
                    flags=0,
                    model="MOSS-TTS-Local-v1.5",
                    text="",
                )
                post_req = urllib.request.Request(
                    base_url + "/v2/frame",
                    data=vb_req,
                    headers={"Content-Type": "application/octet-stream"},
                    method="POST",
                )
                with urllib.request.urlopen(post_req, timeout=5) as resp:
                    ready = bridge.decode_v2(resp.read())
                self.assertEqual(ready["kind"], bridge.KIND_VOICE_BANK_READY)
                self.assertEqual(ready["snapshot_id"], 5001)
                self.assertGreater(ready["kv_bytes"], 0)

                # Fetch binary blob & verify SHA-256 header + content
                with urllib.request.urlopen(base_url + "/v2/voicebank/5001", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    blob = resp.read()
                    hdr_sha = resp.headers["X-VoiceBank-SHA256"]
                self.assertEqual(hashlib.sha256(blob).digest(), ready["content_hash"])
                self.assertEqual(hdr_sha, ready["content_hash"].hex())

                # Fetch JSON metadata
                meta_req = urllib.request.Request(
                    base_url + "/v2/voicebank/5001",
                    headers={"Accept": "application/json"},
                )
                with urllib.request.urlopen(meta_req, timeout=5) as resp:
                    meta = json.load(resp)
                self.assertEqual(meta["snapshot_id"], 5001)
                self.assertTrue(meta["sha256_verified"])
                self.assertEqual(meta["content_hash"], ready["content_hash"].hex())

                # Use the VoiceBank snapshot in a v2 streaming synthesis job
                use_vb = bridge.submit_v2(
                    job_id=302,
                    operation=bridge.OP_STREAM_SYNTHESIZE,
                    seed=77,
                    kv_snapshot_id=5001,
                    max_frames=3840,
                    sample_rate=48000,
                    channels=2,
                    rvq_codebooks=16,
                    flags=bridge.FLAG_STREAMING | bridge.FLAG_USE_VOICE_BANK_KV,
                    text="Using cached voicebank",
                )
                chunks = [bridge.decode_v2(c) for c in persisted.stream_v2(use_vb)]
                self.assertEqual(len(chunks), 1)
                self.assertEqual(chunks[0]["is_final"], 1)

                # Verify corruption detection returns HTTP 500
                persisted.voice_bank[5001]["blob"] = b"corrupted"
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(base_url + "/v2/voicebank/5001", timeout=5)
                self.assertEqual(ctx.exception.code, 500)
                ctx.exception.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

            # Reload from voicebank_dir in a fresh Adapter instance
            reloaded = bridge.Adapter(fixture=True, voicebank_dir=tmpdir)
            self.addCleanup(reloaded.close)
            snap = reloaded.get_voicebank(5001)
            self.assertIsNotNone(snap)
            self.assertEqual(hashlib.sha256(snap["blob"]).digest(), ready["content_hash"])

    def test_v2_cooperative_mid_stream_cancellation(self):
        # 10 chunks of 80 ms @ 48 kHz stereo = 38400 frames
        sub = bridge.submit_v2(
            job_id=401,
            operation=bridge.OP_STREAM_SYNTHESIZE,
            seed=123,
            max_frames=38400,
            sample_rate=48000,
            channels=2,
            rvq_codebooks=16,
            flags=bridge.FLAG_STREAMING,
            text="Cancel me mid stream",
        )
        gen = self.adapter.stream_v2(sub)
        first = bridge.decode_v2(next(gen))
        second = bridge.decode_v2(next(gen))
        self.assertEqual(first["seq"], 0)
        self.assertEqual(second["seq"], 1)
        self.assertEqual(second["is_final"], 0)

        # Send SXVC v2 Cancel frame mid-stream -> sets job.cancel_event
        cancel_resp = bridge.decode_v2(self.adapter.handle_v2(bridge.header_v2(bridge.KIND_CANCEL, 401)))
        self.assertEqual(cancel_resp["kind"], bridge.KIND_STATUS)
        self.assertEqual(cancel_resp["state"], 4)

        # Generator must stop immediately with zero further chunks emitted
        remaining = list(gen)
        self.assertEqual(remaining, [])

        # GetStatus confirms Cancelled state
        st = bridge.decode_v2(self.adapter.handle_v2(bridge.header_v2(bridge.KIND_GET_STATUS, 401)))
        self.assertEqual(st["state"], 4)

    def test_v2_bearer_token_and_non_loopback_enforcement(self):
        # Non-loopback binding without token must be rejected
        with self.assertRaises(ValueError):
            bridge.make_server(self.adapter, "0.0.0.0", 0, "")

        token = "s3cr3t-v2-token"
        server, base_url, thread = _start_http_server(self.adapter, token=token)
        try:
            # Missing token -> 401 on all /v2/* endpoints
            for method, path, body in [
                ("GET", "/v2/capabilities", None),
                ("GET", "/v2/voicebank/1", None),
                ("POST", "/v2/frame", bridge.header_v2(bridge.KIND_GET_STATUS, 1)),
                ("POST", "/v2/stream", bridge.submit_v2(job_id=501, text="hi", max_frames=3840)),
            ]:
                req = urllib.request.Request(base_url + path, data=body, method=method)
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 401, f"expected 401 for {method} {path}")
                ctx.exception.close()

            # Wrong token -> 401
            bad_req = urllib.request.Request(
                base_url + "/v2/capabilities",
                headers={"Authorization": "Bearer wrong-token"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=5)
            self.assertEqual(ctx.exception.code, 401)
            ctx.exception.close()

            # Valid token -> 200
            ok_req = urllib.request.Request(
                base_url + "/v2/capabilities",
                headers={"Authorization": "Bearer " + token},
            )
            with urllib.request.urlopen(ok_req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertTrue(json.load(resp)["streaming"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_v2_real_backend_forwarding_and_v1_fallback(self):
        real = bridge.Adapter(fixture=False, voices={8: "voice.wav"})
        self.addCleanup(real.close)
        sub = bridge.submit_v2(
            job_id=601,
            operation=bridge.OP_STREAM_SYNTHESIZE,
            seed=777,
            voice_id=8,
            max_frames=3840,
            sample_rate=48000,
            channels=2,
            rvq_codebooks=20,
            flags=bridge.FLAG_STREAMING,
            model="MOSS-TTS-Local-v1.5",
            text="Fallback test",
        )
        seen_urls = []
        seen_v2_payload = []

        def fake_urlopen(request, timeout):
            url = request.full_url if hasattr(request, "full_url") else request
            seen_urls.append(url)
            if url.endswith("/api/v2/stream"):
                seen_v2_payload.append(json.loads(request.data))
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))
            if url.endswith("/api/synthesize"):
                return io.BytesIO(bridge.FIXTURE_WAV)
            return io.BytesIO(json.dumps({"model_id": "MOSS-TTS-v1.5"}).encode())

        with patch.object(bridge.urllib.request, "urlopen", side_effect=fake_urlopen):
            chunks = [bridge.decode_v2(c) for c in real.stream_v2(sub)]

        self.assertEqual(seen_v2_payload[0]["seed"], 777)
        self.assertEqual(seen_v2_payload[0]["model"], "MOSS-TTS-Local-v1.5")
        self.assertEqual(seen_v2_payload[0]["rvq_codebooks"], 20)
        self.assertTrue(seen_v2_payload[0]["stream"])
        self.assertTrue(any(u.endswith("/api/synthesize") for u in seen_urls))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["is_final"], 1)


if __name__ == "__main__":
    unittest.main()

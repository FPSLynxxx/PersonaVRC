#!/usr/bin/env python3
"""Automated verification tests for PersonaVRC PC Bridge framing, OSC padding & loss guard."""

import struct
import unittest
from persona_vrc_bridge import (
    PACKET_SIZE,
    PAYLOAD_SIZE,
    PacketLossGuard,
    encode_osc_face_v1_blob,
    encode_osc_floats,
    is_newer_sequence,
    unpack_108_packet,
)


class TestPersonaVRCBridge(unittest.TestCase):
    def test_unpack_108_packet(self):
        payload = bytes(range(PAYLOAD_SIZE))
        pkt = struct.pack("<IH", 123456, 0x0003) + payload
        self.assertEqual(len(pkt), PACKET_SIZE)
        seq, flags, out = unpack_108_packet(pkt)
        self.assertEqual(seq, 123456)
        self.assertEqual(flags, 0x0003)
        self.assertEqual(out, payload)

    def test_osc_face_v1_blob_alignment(self):
        payload = bytes([i % 256 for i in range(PAYLOAD_SIZE)])
        msg = encode_osc_face_v1_blob(payload)
        # "/tracking/face/v1\0" = 18 bytes -> padded to 20
        # ",b\0\0" = 4 bytes
        # int32 length = 4 bytes
        # 102 payload bytes + 2 zero-pad bytes = 104 bytes
        # Total = 132 bytes (divisible by 4)
        self.assertEqual(len(msg), 132)
        self.assertEqual(len(msg) % 4, 0)
        self.assertTrue(msg.startswith(b"/tracking/face/v1\x00\x00\x00,b\x00\x00"))
        blob_len = struct.unpack_from(">I", msg, 24)[0]
        self.assertEqual(blob_len, 102)
        self.assertEqual(msg[28:130], payload)
        self.assertEqual(msg[130:132], b"\x00\x00")

    def test_legacy_eye_osc_encoding(self):
        msg = encode_osc_floats("/tracking/eye/EyesClosedAmount", [0.75])
        self.assertEqual(len(msg) % 4, 0)
        val = struct.unpack(">f", msg[-4:])[0]
        self.assertAlmostEqual(val, 0.75, places=5)

    def test_sequence_ordering_and_wrap(self):
        self.assertTrue(is_newer_sequence(1, None))
        self.assertTrue(is_newer_sequence(2, 1))
        self.assertFalse(is_newer_sequence(1, 1))
        self.assertFalse(is_newer_sequence(1, 2))
        self.assertTrue(is_newer_sequence(0, 0xFFFFFFFF))

    def test_packet_loss_guard_50ms_hold_150ms_decay(self):
        guard = PacketLossGuard(hold_sec=0.050, decay_sec=0.150)
        raw = bytearray(PAYLOAD_SIZE)
        raw[8] = 200   # EyeClosedRight (preserved)
        raw[36] = 200  # JawOpen (decays after 50 ms)
        guard.on_packet(bytes(raw), now=10.000)

        # Within 50 ms hold: unchanged
        held = guard.sample_on_timeout(now=10.040)
        self.assertIsNotNone(held)
        self.assertEqual(held[36], 200)

        # Halfway through 150 ms decay (50 + 75 = 125 ms): ~50% decay on mouth, eyes held
        mid = guard.sample_on_timeout(now=10.125)
        self.assertIsNotNone(mid)
        self.assertEqual(mid[8], 200)
        self.assertAlmostEqual(mid[36], 100, delta=2)

        # Past 200 ms: mouth fully decayed to 0
        end = guard.sample_on_timeout(now=10.250)
        self.assertIsNotNone(end)
        self.assertEqual(end[36], 0)

    def test_pvrc_record_read_and_sequence_rewrite(self):
        import os
        import tempfile
        from persona_recorder import (
            PVRCRecorder,
            generate_synthetic_frames,
            read_pvrc,
            rewrite_sequence,
        )

        frames = generate_synthetic_frames(duration_sec=0.5, fps=90.0)
        self.assertEqual(len(frames), 45)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sample.pvrc")
            with PVRCRecorder(path) as rec:
                for f in frames:
                    rec.write_at(f.rel_time, f.packet_108)
            _unix, loaded = read_pvrc(path)
            self.assertEqual(len(loaded), 45)
            self.assertAlmostEqual(loaded[-1].rel_time, frames[-1].rel_time, places=5)
            self.assertEqual(loaded[10].packet_108, frames[10].packet_108)

            rewritten = rewrite_sequence(loaded[0].packet_108, 9999)
            seq, flags, payload = unpack_108_packet(rewritten)
            self.assertEqual(seq, 9999)
            self.assertEqual(flags, 0x0003)
            self.assertEqual(payload, loaded[0].packet_108[6:108])


if __name__ == "__main__":
    unittest.main()

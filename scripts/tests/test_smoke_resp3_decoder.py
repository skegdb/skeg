# Copyright 2026 skeg contributors
# SPDX-License-Identifier: Apache-2.0

"""The smoke's RESP3 decoder against the HELLO 3 AUTH reply a strict 0.8
server really sends: since the capabilities map rides in HELLO, the reply
carries booleans (`auth.supported`, `auth.required`) and nested maps and
arrays, and the smoke stopped at its very first HELLO with `unsupported
RESP type b'#'` (found by review on 2e0cac1)."""
import importlib.util
import io
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "smoke-resp3-artifact.py"
spec = importlib.util.spec_from_file_location("smoke_resp3_artifact", SCRIPT)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)

# Captured verbatim from `skeg --protocol resp3 --tenant-auth ... --tenant-strict`
# at 0.8.0, answering `HELLO 3 AUTH u pw` on a fresh connection.
HELLO_3_AUTH_REPLY = b'%8\r\n$6\r\nserver\r\n$4\r\nskeg\r\n$7\r\nversion\r\n$5\r\n0.8.0\r\n$5\r\nproto\r\n:3\r\n$2\r\nid\r\n:1\r\n$4\r\nmode\r\n$10\r\nstandalone\r\n$4\r\nrole\r\n$6\r\nmaster\r\n$7\r\nmodules\r\n*0\r\n$4\r\nskeg\r\n%12\r\n$6\r\nserver\r\n$4\r\nskeg\r\n$7\r\nversion\r\n$5\r\n0.8.0\r\n$4\r\nwire\r\n$4\r\nresp\r\n$13\r\nresp_versions\r\n*2\r\n:2\r\n:3\r\n$5\r\nkinds\r\n*6\r\n$3\r\nf32\r\n$4\r\nint8\r\n$6\r\nbinary\r\n$3\r\ntq1\r\n$3\r\ntq2\r\n$3\r\ntq4\r\n$16\r\nkind_constraints\r\n%6\r\n$3\r\nf32\r\n%1\r\n$12\r\ndim_multiple\r\n:1\r\n$4\r\nint8\r\n%1\r\n$12\r\ndim_multiple\r\n:1\r\n$6\r\nbinary\r\n%1\r\n$12\r\ndim_multiple\r\n:1\r\n$3\r\ntq1\r\n%1\r\n$12\r\ndim_multiple\r\n:8\r\n$3\r\ntq2\r\n%1\r\n$12\r\ndim_multiple\r\n:4\r\n$3\r\ntq4\r\n%1\r\n$12\r\ndim_multiple\r\n:2\r\n$19\r\ncreate_default_kind\r\n$3\r\ntq2\r\n$8\r\nbackends\r\n*2\r\n$4\r\nflat\r\n$4\r\ndisk\r\n$8\r\nfeatures\r\n*7\r\n$11\r\nvindex.info\r\n$22\r\nvindex.create.keywords\r\n$15\r\nvindex.create.l\r\n$25\r\nvindex.create.ifnotexists\r\n$19\r\nvsearch.withpayload\r\n$14\r\nvsearch.filter\r\n$15\r\nvsearch.explain\r\n$6\r\nlimits\r\n%2\r\n$5\r\nmax_k\r\n:4096\r\n$5\r\nmax_l\r\n:8192\r\n$11\r\naccess_mode\r\n$10\r\nread-write\r\n$4\r\nauth\r\n%2\r\n$9\r\nsupported\r\n#t\r\n$8\r\nrequired\r\n#t\r\n'


def decode(raw: bytes):
    conn = smoke.Conn.__new__(smoke.Conn)
    conn.reader = io.BufferedReader(io.BytesIO(raw))
    return conn.reply()


class DecoderTests(unittest.TestCase):
    def test_the_real_hello_3_auth_reply_decodes(self):
        hello = decode(HELLO_3_AUTH_REPLY)
        self.assertIsInstance(hello, dict)
        self.assertEqual(hello[b"server"], b"skeg")
        self.assertEqual(hello[b"proto"], 3)
        skeg = hello[b"skeg"]
        self.assertIsInstance(skeg, dict, "the capabilities map is nested under skeg")
        self.assertEqual(skeg[b"auth"], {b"supported": True, b"required": True})
        self.assertEqual(skeg[b"access_mode"], b"read-write")
        self.assertIn(b"tq2", skeg[b"kinds"])
        self.assertEqual(skeg[b"kind_constraints"][b"tq1"], {b"dim_multiple": 8})

    def test_booleans_decode_and_anything_else_is_refused(self):
        self.assertIs(decode(b"#t\r\n"), True)
        self.assertIs(decode(b"#f\r\n"), False)
        with self.assertRaises(AssertionError):
            decode(b"#x\r\n")


if __name__ == "__main__":
    unittest.main()

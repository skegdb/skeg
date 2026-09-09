"""The arm checker certifies that a match arm became a handler function with
the same body. Each test is a mutation the checker must refuse, or a shape
of legitimate move it must accept: both arm shapes, a multi-line
destructure, a missing or extra handler, a brace in a string, an
unresolvable revision, a function without a match, two handlers for one
variant, and the variant-to-name rule."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "check-arm-bodies.py"
spec = importlib.util.spec_from_file_location("check_arm_bodies", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

# The two arm shapes from shard/mod.rs, verbatim in structure.
PROCESS = """\
async fn process(cx: WorkerCx<'_>, req: ShardReq, read_only: bool) -> ShardResp {
    if read_only && is_mutation(&req) {
        return ShardResp::Err("read-only".to_owned());
    }
    let WorkerCx { vlog, .. } = cx;
    match req {
        ShardReq::Get(key, tenant) => match vlog.tenant(tenant).get(&key).await {
            Ok(v) => ShardResp::Value(v),
            Err(e) => ShardResp::Err(e.to_string()),
        },
        ShardReq::Set(key, val, dur, tenant, disk_limit) => {
            let needed = val.len() as u64;
            match vlog.tenant(tenant).set(&key, &val, dur).await {
                Ok(()) => ShardResp::Done,
                Err(e) => ShardResp::Err(e.to_string()),
            }
        }
        ShardReq::LiveIds { name } => {
            let text = "a { brace } in a string";
            ShardResp::Text(format!("{name}: {text}"))
        }
        ShardReq::Vset {
            name,
            id,
            vector,
        } => {
            let n = vector.len();
            ShardResp::Stored(name, id, n)
        }
    }
}
"""

ON_VSET = """\
pub(super) async fn on_vset(cx: WorkerCx<'_>, name: String, id: u64, vector: Vec<f32>) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    let n = vector.len();
    ShardResp::Stored(name, id, n)
}
"""

ON_GET = """\
pub(super) async fn on_get(cx: WorkerCx<'_>, key: Bytes, tenant: u128) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    match vlog.tenant(tenant).get(&key).await {
        Ok(v) => ShardResp::Value(v),
        Err(e) => ShardResp::Err(e.to_string()),
    }
}
"""

ON_SET = """\
pub(super) async fn on_set(
    cx: WorkerCx<'_>,
    key: Bytes,
    val: Bytes,
    dur: Durability,
    tenant: u128,
    disk_limit: Option<u64>,
) -> ShardResp {
    let WorkerCx { vlog, .. } = cx;

    let needed = val.len() as u64;
    match vlog.tenant(tenant).set(&key, &val, dur).await {
        Ok(()) => ShardResp::Done,
        Err(e) => ShardResp::Err(e.to_string()),
    }
}
"""

ON_LIVE_IDS = """\
pub(super) async fn on_live_ids(cx: WorkerCx<'_>, name: String) -> ShardResp {
    let WorkerCx {
        vlog,
        vindexes,
        ..
    } = cx;

    let text = "a { brace } in a string";
    ShardResp::Text(format!("{name}: {text}"))
}
"""


class ArmCheckerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        (self.repo / "mod.rs").write_text(PROCESS)
        for cmd in (["git", "init", "-q"], ["git", "add", "."],
                    ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base"]):
            subprocess.run(cmd, cwd=self.repo, check=True, capture_output=True)
        self.handlers = self.repo / "worker"
        self.handlers.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def handler(self, name, text):
        (self.handlers / f"{name}.rs").write_text(text)

    def run_checker(self, *extra, rev="HEAD"):
        run = subprocess.run([sys.executable, str(SCRIPT), rev, "mod.rs", "process", "worker", *extra],
                             cwd=self.repo, capture_output=True, text=True)
        return run.returncode, run.stdout + run.stderr

    def test_block_arm_moved_verbatim_passes(self):
        self.handler("kv", ON_GET + "\n" + ON_SET + "\n" + ON_LIVE_IDS + "\n" + ON_VSET)
        code, out = self.run_checker()
        self.assertEqual(code, 0, out)
        self.assertIn("identical: 4 (4 byte-exact, 0 after rustfmt)", out)

    def test_expression_arm_moved_verbatim_passes(self):
        self.handler("kv", ON_GET)
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 0, out)
        self.assertIn("identical: 1 (1 byte-exact, 0 after rustfmt)", out)

    def test_a_changed_line_inside_a_body_fails_and_names_the_variant(self):
        self.handler("kv", ON_GET + "\n" + ON_SET.replace("Ok(()) => ShardResp::Done", "Ok(()) => ShardResp::Ok")
                     + "\n" + ON_LIVE_IDS + "\n" + ON_VSET)
        code, out = self.run_checker()
        self.assertEqual(code, 1, out)
        self.assertIn("changed: Set", out)

    def test_a_missing_handler_fails(self):
        self.handler("kv", ON_GET + "\n" + ON_SET + "\n" + ON_VSET)
        code, out = self.run_checker()
        self.assertEqual(code, 1, out)
        self.assertIn("missing handler: LiveIds", out)

    def test_allow_missing_counts_missing_handlers_but_still_fails_a_changed_body(self):
        self.handler("kv", ON_GET.replace("Ok(v) => ShardResp::Value(v)", "Ok(v) => ShardResp::Bytes(v)"))
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 1, out)
        self.assertIn("missing handler: 3 (allowed)", out)
        self.assertIn("changed: Get", out)

    def test_a_handler_with_no_arm_fails_even_with_allow_missing(self):
        self.handler("kv", ON_GET + "\n" + ON_SET.replace("on_set", "on_delete_everything"))
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 1, out)
        self.assertIn("handler without arm: DeleteEverything", out)

    def test_a_multi_line_destructure_is_skipped_to_its_semicolon(self):
        # rustfmt wraps on_vset's destructure over several lines; ON_LIVE_IDS
        # has that shape and its body must still compare equal.
        self.handler("vector", ON_LIVE_IDS)
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 0, out)
        self.assertIn("identical: 1 (1 byte-exact, 0 after rustfmt)", out)

    def test_a_destructure_that_is_not_the_first_statement_is_body(self):
        # The destructure after the first statement is body, and the body
        # then differs from the arm.
        moved = ON_GET.replace("    let WorkerCx { vlog, .. } = cx;\n\n", "") \
                      .replace("    }\n}\n", "    }\n    let WorkerCx { vlog, .. } = cx;\n}\n")
        self.handler("kv", moved)
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 1, out)
        self.assertIn("changed: Get", out)

    def test_a_string_containing_a_brace_does_not_end_the_arm(self):
        # LiveIds carries "a { brace } in a string"; a naive brace count would
        # end the arm early and the bodies would differ or the arm be lost.
        self.handler("vector", ON_LIVE_IDS)
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 0, out)
        self.assertIn("arms at HEAD: 4", out)

    def test_two_handlers_for_one_variant_exit_2(self):
        self.handler("kv", ON_GET)
        self.handler("kv2", ON_GET)
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 2, out)
        self.assertIn("on_get", out)

    def test_an_unresolvable_revision_exits_2(self):
        self.handler("kv", ON_GET)
        code, _ = self.run_checker("--allow-missing", rev="no-such-rev")
        self.assertEqual(code, 2)

    def test_a_fn_without_a_match_exits_2(self):
        (self.repo / "mod.rs").write_text("async fn process(cx: WorkerCx<'_>) -> ShardResp {\n    ShardResp::Done\n}\n")
        subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "no match"],
                       cwd=self.repo, check=True, capture_output=True)
        code, _ = self.run_checker("--allow-missing")
        self.assertEqual(code, 2)

    def test_a_multi_line_pattern_arm_keeps_its_whole_body(self):
        # `} => {` on the arrow line has a brace delta of zero; a walk that
        # starts counting on that line closes at once and the body is empty.
        # Measured on the real process: Vset came out as one blank line.
        self.handler("vector", ON_VSET)
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 0, out)
        self.assertIn("identical: 1 (1 byte-exact, 0 after rustfmt)", out)
        self.handler("vector", ON_VSET.replace("let n = vector.len();", "let n = 0;"))
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 1, out)
        self.assertIn("changed: Vset", out)

    def test_a_nested_match_before_the_dispatcher_is_not_the_dispatcher(self):
        # Reproduced by the reviewer: the first line that looked like a match
        # was taken, even inside an `if` above the real one.
        src = (
            "async fn process(req: ShardReq) -> ShardResp {\n"
            "    if preflight {\n"
            "        match req {\n"
            "            ShardReq::Wrong => ShardResp::Done,\n"
            "        }\n"
            "    }\n"
            "    match req {\n"
            "        ShardReq::Right => ShardResp::Done,\n"
            "    }\n"
            "}\n"
        )
        self.assertEqual(list(checker.arm_bodies(src, "process")), ["Right"])

    def test_a_match_only_inside_a_nested_block_is_no_dispatcher(self):
        src = (
            "async fn process(req: ShardReq) -> ShardResp {\n"
            "    if preflight {\n"
            "        match req {\n"
            "            ShardReq::Wrong => ShardResp::Done,\n"
            "        }\n"
            "    }\n"
            "    ShardResp::Done\n"
            "}\n"
        )
        with self.assertRaises(checker.ToolError):
            checker.arm_bodies(src, "process")

    def test_a_handler_restricted_to_a_module_path_is_seen(self):
        # The real handlers are `pub(in crate::shard)`: the first run on the
        # kv cut reported zero handlers because the visibility pattern
        # accepted only `pub(super)`-shaped restrictions.
        self.handler("kv", ON_GET.replace("pub(super) async fn on_get", "pub(in crate::shard) async fn on_get"))
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 0, out)
        self.assertIn("handlers in WT: 1", out)

    def test_a_body_rustfmt_reflowed_at_the_shallower_depth_is_identical_after_rustfmt(self):
        # Measured on the vindex cut: an arm at twelve columns wraps a line
        # that fits at four, and rustfmt drops the braces of a match arm
        # whose body became one expression. Both sides go through rustfmt
        # at the same depth; the report says which matches needed that.
        wrapped = ON_SET.replace(
            "    let needed = val.len() as u64;\n",
            "    let needed =\n        val.len() as u64;\n",
        ).replace(
            "        Ok(()) => ShardResp::Done,\n",
            "        Ok(()) => {\n            ShardResp::Done\n        }\n",
        )
        self.handler("kv", wrapped)
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 0, out)
        self.assertIn("identical: 1 (0 byte-exact, 1 after rustfmt)", out)

    def test_a_token_change_is_still_a_change_after_rustfmt(self):
        self.handler("kv", ON_SET.replace("let needed = val.len() as u64;", "let needed = val.len() as u64 + 1;"))
        code, out = self.run_checker("--allow-missing")
        self.assertEqual(code, 1, out)
        self.assertIn("changed: Set", out)

    def test_camel_case_variant_maps_to_snake_case_handler(self):
        self.assertEqual(checker.handler_name("LiveIds"), "on_live_ids")
        self.assertEqual(checker.handler_name("Get"), "on_get")
        self.assertEqual(checker.handler_name("VindexCreate"), "on_vindex_create")
        self.assertEqual(checker.variant_name("on_mget_batch"), "MgetBatch")


if __name__ == "__main__":
    unittest.main()

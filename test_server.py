"""Unit tests for mcp-context-budget-mcp-f6b1 core logic, CLI, and MCP JSON-RPC stdio."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import server


class TokenEstimatorTests(unittest.TestCase):
    def test_empty_and_basic_code(self) -> None:
        self.assertEqual(server.estimate_tokens(""), 0)
        code = "def compute_budget(files: list[str]) -> int:\n    return len(files) * 42\n"
        tokens = server.estimate_tokens(code)
        self.assertGreaterEqual(tokens, 15)
        self.assertLessEqual(tokens, 40)

    def test_cjk_text_estimation(self) -> None:
        text = "上下文预算与热点审计器"
        tokens = server.estimate_tokens(text)
        # 11 CJK characters -> ~17 tokens
        self.assertGreaterEqual(tokens, 11)
        self.assertLessEqual(tokens, 25)


class CoreAuditAndSliceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

        (self.root / ".gitignore").write_text("ignored_dir/\n*.tmp\n", encoding="utf-8")
        (self.root / "ignored_dir").mkdir()
        (self.root / "ignored_dir" / "secret.py").write_text("x = 1\n" * 200, encoding="utf-8")
        (self.root / "scratch.tmp").write_text("temp\n" * 50, encoding="utf-8")

        (self.root / "README.md").write_text("# Sample Repo\nOverview of auth service.\n", encoding="utf-8")
        (self.root / "src").mkdir()
        (self.root / "src" / "main.py").write_text(
            "def start_app():\n    return 'running'\n", encoding="utf-8"
        )
        (self.root / "src" / "auth.py").write_text(
            "def verify_jwt_token(token: str) -> bool:\n    return token.startswith('Bearer ')\n",
            encoding="utf-8",
        )
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_auth.py").write_text(
            "def test_ok():\n    assert True\n", encoding="utf-8"
        )
        # Lockfile hotspot
        (self.root / "package-lock.json").write_text(
            '{\n' + '  "dep": "1.0.0",\n' * 300 + '  "end": true\n}\n',
            encoding="utf-8",
        )
        # Minified single-line hotspot
        (self.root / "src" / "bundle.min.js").write_text(
            "var a=" + "+".join(f"x{i}" for i in range(400)) + ";",
            encoding="utf-8",
        )
        # Binary file (should be skipped)
        (self.root / "logo.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_audit_budget_detects_hotspots_and_ignores_binary_and_gitignore(self) -> None:
        report = server.audit_budget(self.root, budget=2_000, hotspot_threshold_pct=10.0)
        paths = {f["rel_path"] for f in report["top_files"]}

        self.assertIn("src/auth.py", paths)
        self.assertIn("package-lock.json", paths)
        self.assertNotIn("ignored_dir/secret.py", paths)
        self.assertNotIn("scratch.tmp", paths)
        self.assertNotIn("logo.bin", paths)
        self.assertEqual(report["summary"]["skipped"]["binary"], 1)

        hotspot_map = {h["rel_path"]: h["hotspot_reasons"] for h in report["hotspots"]}
        self.assertIn("package-lock.json", hotspot_map)
        self.assertIn("lockfile_or_generated", hotspot_map["package-lock.json"])
        self.assertIn("src/bundle.min.js", hotspot_map)
        self.assertIn("minified_or_long_lines", hotspot_map["src/bundle.min.js"])

    def test_generate_slice_respects_budget_and_focus(self) -> None:
        result = server.generate_slice(
            self.root,
            budget=200,
            focus_terms=["jwt", "auth"],
            strategy="focus_first",
            include_tests=False,
            include_lockfiles=False,
        )
        self.assertLessEqual(result["summary"]["used_tokens"], 200)
        selected_paths = [f["rel_path"] for f in result["selected"]]
        self.assertIn("src/auth.py", selected_paths)
        self.assertEqual(selected_paths[0], "src/auth.py")
        self.assertNotIn("package-lock.json", selected_paths)
        self.assertNotIn("src/bundle.min.js", selected_paths)

    def test_inspect_file_returns_chunks(self) -> None:
        info = server.inspect_file(self.root / "package-lock.json", chunk_lines=100, budget=10_000)
        self.assertEqual(info["category"], "lockfile")
        self.assertGreater(info["tokens"], 300)
        self.assertGreaterEqual(len(info["chunks"]), 3)


class McpJsonRpcTests(unittest.TestCase):
    def test_initialize_and_tools_list_in_process(self) -> None:
        init_resp = server.handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            }
        )
        self.assertIsNotNone(init_resp)
        assert init_resp is not None
        self.assertEqual(init_resp["id"], 1)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], server.SERVER_NAME)

        # Notification returns None
        notif_resp = server.handle_jsonrpc_message(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        self.assertIsNone(notif_resp)

        list_resp = server.handle_jsonrpc_message(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        )
        assert list_resp is not None
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertEqual(
            tool_names,
            ["audit_context_budget", "generate_context_slice", "inspect_file_tokens"],
        )

    def test_tools_call_and_stdio_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sample = Path(tmpdir) / "app.py"
            sample.write_text("def hello(name: str) -> str:\n    return f'hi {name}'\n", encoding="utf-8")

            requests = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "audit_context_budget",
                        "arguments": {"path": tmpdir, "budget": 4096},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "generate_context_slice",
                        "arguments": {"path": tmpdir, "budget": 1024, "focus_terms": ["hello"]},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "inspect_file_tokens",
                        "arguments": {"path": str(sample)},
                    },
                },
            ]
            stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("server.py")), "mcp"],
                input=stdin_payload,
                text=True,
                capture_output=True,
                check=True,
                timeout=15,
            )
            responses = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
            self.assertEqual([r["id"] for r in responses], [1, 2, 3, 4, 5])

            # tools/list response
            self.assertEqual(len(responses[1]["result"]["tools"]), 3)

            # audit_context_budget response
            audit_payload = json.loads(responses[2]["result"]["content"][0]["text"])
            self.assertFalse(responses[2]["result"]["isError"])
            self.assertEqual(audit_payload["summary"]["files_audited"], 1)

            # generate_context_slice response
            slice_payload = json.loads(responses[3]["result"]["content"][0]["text"])
            self.assertEqual(slice_payload["selected"][0]["rel_path"], "app.py")

            # inspect_file_tokens response
            inspect_payload = json.loads(responses[4]["result"]["content"][0]["text"])
            self.assertGreater(inspect_payload["tokens"], 0)

    def test_cli_help_and_audit_json(self) -> None:
        server_py = str(Path(__file__).with_name("server.py"))
        help_proc = subprocess.run(
            [sys.executable, server_py, "--help"],
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        )
        self.assertIn("audit", help_proc.stdout)
        self.assertIn("slice", help_proc.stdout)
        self.assertIn("mcp", help_proc.stdout)


if __name__ == "__main__":
    unittest.main()

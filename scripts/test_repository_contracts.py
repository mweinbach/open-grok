"""Fast repository checks. Run with python3 -m unittest discover -s scripts."""

import json
from pathlib import Path
import re
import subprocess
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[1]
CRATES = ROOT / "crates/codegen"


def toml(path):
    return tomllib.loads((ROOT / path).read_text(encoding="utf-8"))


def tracked():
    output = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return [Path(p) for p in output.decode().split("\0") if p]


class RepositoryContracts(unittest.TestCase):
    def test_public_binary(self):
        manifest = toml(CRATES / "xai-grok-pager-bin/Cargo.toml")
        self.assertEqual([target["name"] for target in manifest["bin"]], ["open-grok"])

    def test_release_uses_workspace_toolchain(self):
        channel = toml("rust-toolchain.toml")["toolchain"]["channel"]
        workflow = (ROOT / ".github/workflows/release.yml").read_text()
        self.assertRegex(workflow, rf'(?m)^  RUSTUP_TOOLCHAIN: "{re.escape(channel)}"$')

    def test_scoped_editor_checks(self):
        settings = json.loads((ROOT / ".vscode/settings.json").read_text())
        self.assertEqual(settings["rust-analyzer.check.command"], "check")
        self.assertIn("--locked", settings["rust-analyzer.check.extraArgs"])
        self.assertFalse(settings["rust-analyzer.check.workspace"])
        self.assertFalse(settings["rust-analyzer.check.allTargets"])
        self.assertEqual(toml(".cargo/config.toml")["build"]["jobs"], "default")

    def test_no_tracked_build_or_session_state(self):
        state = {
            ".env", ".netrc", "auth.json", "codex-auth.json", "chat_history.jsonl",
            "updates.jsonl", "events.jsonl", "prompt_context.json", "system_prompt.txt",
        }
        for path in tracked():
            self.assertNotIn(path.parts[0], {"target", "dist"}, path)
            self.assertFalse({".opengrok", ".grok"} & set(path.parts), path)
            self.assertNotIn(path.name, state, path)

    def test_shell_syntax(self):
        for path in tracked():
            if path.suffix == ".sh" or str(path) in {"bin/setup-dev", "bin/open-grok-dev"}:
                with self.subTest(path=path):
                    subprocess.run(["bash", "-n", str(path)], cwd=ROOT, check=True)

    def check_direct_uses(self, path, pattern):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.lstrip().startswith("//"):
                self.assertNotRegex(line, pattern, f"{path.relative_to(ROOT)}:{number}")

    def test_dispatch_defers_io(self):
        dispatch = CRATES / "xai-grok-pager/src/app/dispatch"
        for path in dispatch.rglob("*.rs"):
            if "tests" not in path.relative_to(dispatch).parts:
                self.check_direct_uses(
                    path,
                    r"\b(?:std|tokio)::(?:fs|net|process::Command)\b|\breqwest::"
                    r"|\btokio::(?:task::)?spawn(?:_blocking|_local)?\b|\.await\b",
                )

    def test_provider_adapters_do_not_acquire_credentials(self):
        self.check_direct_uses(
            CRATES / "xai-grok-sampler/src/provider.rs",
            r"\b(?:AuthManager|BearerResolver|AUTHORIZATION|bearer_auth|basic_auth)\b"
            r"|\.api_key\b|\bstd::env::var(?:_os)?\(",
        )

    def test_code_mode_provenance(self):
        for name in ("xai-grok-code-mode", "xai-grok-code-mode-protocol"):
            package = CRATES / name
            notice = (package / "NOTICE").read_text()
            self.assertIn("OpenAI Codex", notice)
            self.assertIn("Apache License, Version 2.0", notice)
            self.assertIn("2be648ba4a6c159a3d80b1c07e7323cbd5efef8f", notice)
            self.assertEqual(toml(package / "Cargo.toml")["package"]["license"], "Apache-2.0")


if __name__ == "__main__":
    unittest.main()

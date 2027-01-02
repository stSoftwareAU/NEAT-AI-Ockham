#!/usr/bin/env python3
"""Fixture and executable-step regression tests for the routine writers."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("writers", ROOT / "scripts/check-writer-workflows.py")
writers = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(writers)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.fixture = yaml.load(
            (ROOT / "scripts/fixtures/writer-workflows.yml").read_text(),
            Loader=writers.WorkflowLoader,
        )

    def rejected(self, fixture, reason):
        self.assertTrue(any(reason in error for error in writers.validate(fixture)),
                        writers.validate(fixture))

    def test_accepted_yaml_layouts(self):
        self.assertEqual(writers.validate(self.fixture), [])
        text = yaml.dump(self.fixture)
        text = text.replace("${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}", "${{  secrets.ACTIONS_PUSH_APP_CLIENT_ID  }}")
        self.assertEqual(writers.validate(yaml.load(text, Loader=writers.WorkflowLoader)), [])

    def test_live_workflows(self):
        self.assertEqual(writers.validate(writers.load_workflows(ROOT)), [])

    def test_preserved_triggers_and_gating_chain(self):
        for change, reason in [
            (lambda d: d["ci.yml"]["on"]["pull_request"]["types"].remove("synchronize"), "new heads"),
            (lambda d: d["ci.yml"]["on"]["pull_request"].update(paths=["src/**"]), "new heads"),
            (lambda d: d["ci.yml"]["on"]["pull_request"]["branches"].remove("milestone/**"), "new heads"),
            (lambda d: d["ci.yml"]["jobs"]["ci-required"]["needs"].remove("version-commit"), "dependency chain"),
            (lambda d: d["cargo-upgrade.yml"]["on"].pop("schedule"), "weekly schedule"),
            (lambda d: d["cargo-upgrade.yml"]["on"].pop("workflow_dispatch"), "optional dispatch"),
        ]:
            with self.subTest(reason=reason):
                fixture = deepcopy(self.fixture)
                change(fixture)
                self.rejected(fixture, reason)

    def test_minimal_rights_separation_and_short_lifetime(self):
        for file, workflow in self.fixture.items():
            for name in workflow["jobs"]:
                for rights in [None, "write-all", {"contents": "write"}, {"contents": "read", "actions": "write"}]:
                    with self.subTest(file=file, job=name, rights=rights):
                        fixture = deepcopy(self.fixture)
                        fixture[file]["jobs"][name]["permissions"] = rights
                        self.rejected(fixture, "minimal native permissions")
        for change, reason in [
            (lambda d: d["ci.yml"]["jobs"]["version-increment"].update(env={"KEY": "${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}"}), "preparation"),
            (lambda d: d["cargo-upgrade.yml"]["jobs"]["upgrade"]["steps"].clear(), "quarantine"),
            (lambda d: d["cargo-upgrade.yml"]["jobs"]["open-pull-request"].update(**{"timeout-minutes": "60"}), "10 minutes"),
            (lambda d: d["ci.yml"]["jobs"]["version-commit"].update(environment="approval"), "environment gate"),
        ]:
            fixture = deepcopy(self.fixture)
            change(fixture)
            self.rejected(fixture, reason)

    def test_repo_scope_and_permission_ceiling(self):
        for key, value in [("repositories", "other"), ("repositories", ""),
                           ("owner", "${{ github.repository_owner }}"),
                           ("permission-administration", "write"),
                           ("permission-contents", "read"),
                           ("permission-pull-requests", "")]:
            with self.subTest(key=key, value=value):
                fixture = deepcopy(self.fixture)
                fixture["cargo-upgrade.yml"]["jobs"]["open-pull-request"]["steps"][1]["with"][key] = value
                self.rejected(fixture, "repository-scoped")

    def test_fallbacks_in_inline_block_and_folded_yaml(self):
        for value in ["${{ secrets.ACTIONS_PUSH }}", "${{ secrets['ACTIONS_PUSH'] }}",
                      '${{ secrets["ACTIONS_PUSH"] }}', "${{ secrets.\n ACTIONS_PUSH }}"]:
            with self.subTest(value=value):
                fixture = deepcopy(self.fixture)
                fixture["ci.yml"]["jobs"]["version-commit"]["steps"].append({"run": f"set -euo pipefail\ngit push {value}"})
                self.rejected(fixture, "legacy ACTIONS_PUSH")
        for key, value in [("push-pat", ""), ("allow-github-token", "true"),
                           ("app-client-id", ""), ("app-private-key", "${{ secrets.WRONG }}")]:
            fixture = deepcopy(self.fixture)
            fixture["ci.yml"]["jobs"]["version-commit"]["steps"][1]["with"][key] = value
            self.rejected(fixture, "fallback" if key in ("push-pat", "allow-github-token") else "App configuration")

    def test_missing_credentials_cannot_be_hidden_for_dependabot(self):
        for key, value in [("if", "github.actor != 'dependabot[bot]'"), ("continue-on-error", "true")]:
            for index in range(3):
                fixture = deepcopy(self.fixture)
                fixture["cargo-upgrade.yml"]["jobs"]["open-pull-request"]["steps"][index][key] = value
                self.rejected(fixture, "hide credential")
        fixture = deepcopy(self.fixture)
        fixture["ci.yml"]["jobs"]["version-commit"]["steps"].pop(0)
        self.rejected(fixture, "including Dependabot")

    def test_restricted_patch_and_publication(self):
        fixture = deepcopy(self.fixture)
        fixture["ci.yml"]["jobs"]["version-commit"]["steps"][1]["with"]["add-paths"] += " .github/workflows/ci.yml"
        self.rejected(fixture, "version patch paths")
        for key, value in [("token", "${{ github.token }}"), ("base", "main"), ("add-paths", ".")]:
            fixture = deepcopy(self.fixture)
            fixture["cargo-upgrade.yml"]["jobs"]["open-pull-request"]["steps"][2]["with"][key] = value
            self.rejected(fixture, "immediately publish")

    def test_lookalikes_and_hostile_secret_text(self):
        fixture = deepcopy(self.fixture)
        fixture["ci.yml"]["jobs"]["validation"]["steps"] = [
            {"run": "echo ACTIONS_PUSH_APP_CLIENT_ID"},
            {"run": "echo " + " " * 100_000 + "secrets.ACTIONS_PUSH_OTHER"},
        ]
        self.assertEqual(writers.validate(fixture), [])
        fixture["ci.yml"]["jobs"]["validation"]["steps"] = [{"run": "secrets" + " " * 100_000 + "!"}]
        self.assertEqual(writers.validate(fixture), [])

    def test_missing_and_unparseable_files_fail_closed(self):
        self.rejected({}, "missing or malformed")
        for text in ["on: [", "jobs: {}\njobs: {}", "jobs: *missing"]:
            with self.subTest(text=text), self.assertRaises((ValueError, yaml.YAMLError)):
                yaml.load(text, Loader=writers.WorkflowLoader)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                writers.load_workflows(tmp)

    def test_live_credential_guards_fail_for_each_missing_input_and_actor(self):
        for file in ["ci.yml"]:
            job = writers.load_workflows(ROOT)[file]["jobs"]["version-commit"]
            guards = [s for s in job["steps"] if s.get("id") == "credential-check"]
            self.assertEqual(len(guards), 1, f"{file}: missing executable credential guard")
            for actor in ["dependabot[bot]", "github-actions[bot]", "maintainer"]:
                for client, key in [("fixture-client", "fixture-key"), ("", "fixture-key"),
                                    ("fixture-client", ""), ("", "")]:
                    with self.subTest(file=file, actor=actor, client=bool(client), key=bool(key)):
                        result = subprocess.run(["bash", "-c", guards[0]["run"]],
                                                env={"PATH": "/usr/bin:/bin", "GITHUB_ACTOR": actor,
                                                     "APP_CLIENT_ID": client, "APP_PRIVATE_KEY": key},
                                                input="", capture_output=True, text=True, timeout=5)
                        if client and key:
                            self.assertEqual(result.returncode, 0, result.stderr)
                        else:
                            self.assertNotEqual(result.returncode, 0)
                            self.assertIn("::error::", result.stdout + result.stderr)
                            self.assertIn("ACTIONS_PUSH_APP_", result.stdout + result.stderr)
                        self.assertNotIn("fixture-key", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()

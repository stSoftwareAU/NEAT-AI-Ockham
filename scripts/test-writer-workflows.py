#!/usr/bin/env python3
"""Fixture and executable-step regression tests for the routine writers."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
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
            (lambda d: d["ci.yml"]["jobs"]["shell-checks"]["steps"].clear(), "CI must run"),
            (lambda d: d["ci.yml"]["jobs"]["shell-checks"]["steps"].pop(0), "CI must prepare"),
            (lambda d: d["cargo-upgrade.yml"]["on"].pop("schedule"), "weekly schedule"),
            (lambda d: d["cargo-upgrade.yml"]["on"].pop("workflow_dispatch"), "optional dispatch"),
        ]:
            with self.subTest(reason=reason):
                fixture = deepcopy(self.fixture)
                change(fixture)
                self.rejected(fixture, reason)

    def test_refreshed_scripts_are_checked_by_the_next_step(self):
        def drop(text):
            return lambda steps, at: steps[at].update(
                run="\n".join(line for line in steps[at]["run"].splitlines() if text not in line))

        changes = {
            "removed": lambda steps, at: steps.pop(at),
            "not next": lambda steps, at: steps.insert(at, {"run": "echo between"}),
            "conditional": lambda steps, at: steps[at].update({"if": "false"}),
            "allowed to fail": lambda steps, at: steps[at].update({"continue-on-error": "true"}),
            "needs RUNNER_TEMP": lambda steps, at: steps[at].update(
                run=steps[at]["run"] + 'cat "$RUNNER_TEMP/x"\n'),
            "no shellcheck": drop("shellcheck "),
            "no contract test": drop("./scripts/test-"),
        }
        for script in ["scripts/runlib.sh", "scripts/family-pins.sh"]:
            for label, change in changes.items():
                with self.subTest(script=script, change=label):
                    fixture = deepcopy(self.fixture)
                    steps = fixture["ci.yml"]["jobs"]["version-increment"]["steps"]
                    names = [step.get("name") for step in steps]
                    change(steps, names.index(f"Check the refreshed {script}"))
                    self.rejected(fixture, f"refreshed {script} must be checked by the next step")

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
                fixture["cargo-upgrade.yml"]["jobs"]["open-pull-request"]["steps"][0]["with"][key] = value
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
            fixture["ci.yml"]["jobs"]["version-commit"]["steps"][0]["with"][key] = value
            self.rejected(fixture, "fallback" if key in ("push-pat", "allow-github-token") else "App configuration")

    def test_missing_credentials_cannot_be_hidden_for_dependabot(self):
        for key, value in [("if", "github.actor != 'dependabot[bot]'"), ("continue-on-error", "true")]:
            for index in range(2):
                fixture = deepcopy(self.fixture)
                fixture["cargo-upgrade.yml"]["jobs"]["open-pull-request"]["steps"][index][key] = value
                self.rejected(fixture, "hide credential")
        for label, change in {
            "removed": lambda steps: steps.pop(1),
            "not next": lambda steps: steps.insert(1, {"uses": "actions/checkout@v5"}),
            "before the push": lambda steps: steps.reverse(),
            "unnamed push": lambda steps: steps[0].pop("id"),
            "other result": lambda steps: steps[1]["env"].update(PUSHED="true"),
        }.items():
            with self.subTest(change=label):
                fixture = deepcopy(self.fixture)
                change(fixture["ci.yml"]["jobs"]["version-commit"]["steps"])
                self.rejected(fixture, "including Dependabot")
        fixture = deepcopy(self.fixture)
        fixture["ci.yml"]["jobs"]["version-commit"]["steps"][1]["env"]["KEY"] = (
            "${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}")
        self.rejected(fixture, "only the bot-push inputs")

    def test_restricted_patch_and_publication(self):
        fixture = deepcopy(self.fixture)
        fixture["ci.yml"]["jobs"]["version-commit"]["steps"][0]["with"]["add-paths"] += " .github/workflows/ci.yml"
        self.rejected(fixture, "version patch paths")
        for key, value in [("token", "${{ github.token }}"), ("base", "main"), ("add-paths", ".")]:
            fixture = deepcopy(self.fixture)
            fixture["cargo-upgrade.yml"]["jobs"]["open-pull-request"]["steps"][1]["with"][key] = value
            self.rejected(fixture, "immediately publish")

    def test_lookalikes_and_hostile_secret_text(self):
        fixture = deepcopy(self.fixture)
        fixture["ci.yml"]["jobs"]["validation"]["steps"] = [
            {"run": "echo ACTIONS_PUSH_APP_CLIENT_ID"},
            {"run": "echo " + " " * 100_000 + "secrets.ACTIONS_PUSH_OTHER"},
        ]
        self.assertEqual(writers.validate(fixture), [])
        for character, tail in [(" ", "!"), (" ", "['" + "x" * 100_000), (" ", "." + "x" * 100_000)]:
            fixture["ci.yml"]["jobs"]["validation"]["steps"] = [{"run": "secrets" + character * 100_000 + tail}]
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

    def test_publication_cannot_run_repository_code_or_share_secrets(self):
        for step in [{"uses": "./.github/actions/untrusted"},
                     {"run": "cargo test"}, {"run": "./scripts/untrusted.sh"}]:
            fixture = deepcopy(self.fixture)
            fixture["ci.yml"]["jobs"]["version-commit"]["steps"].append(step)
            self.rejected(fixture, "repository")
        for level in ["workflow", "job"]:
            fixture = deepcopy(self.fixture)
            target = fixture["ci.yml"] if level == "workflow" else fixture["ci.yml"]["jobs"]["version-commit"]
            target["env"] = {"KEY": "${{ secrets['ACTIONS_PUSH_APP_PRIVATE_KEY'] }}"}
            self.rejected(fixture, "secrets are forbidden")

    def test_live_aggregator_surfaces_failed_writers(self):
        job = writers.load_workflows(ROOT)["ci.yml"]["jobs"]["ci-required"]
        step = job["steps"][0]
        for failed in [None, "VERSION_INCREMENT_RESULT", "VERSION_COMMIT_RESULT", "SHELL_CHECKS_RESULT"]:
            env = {key: "success" for key in step["env"]}
            if failed:
                env[failed] = "failure"
            result = subprocess.run(["bash", "-c", step["run"]], env={"PATH": "/usr/bin:/bin", **env},
                                    input="", capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 1 if failed else 0, result.stderr)
            self.assertIn("blocking merge" if failed else "All gating jobs succeeded", result.stdout + result.stderr)

    def test_live_dependency_hand_over_limits_paths_and_rejects_empty_patch(self):
        workflow = writers.load_workflows(ROOT)["cargo-upgrade.yml"]
        prepare = next(s["run"] for s in workflow["jobs"]["upgrade"]["steps"] if s.get("id") == "change")
        apply = next(s["run"] for s in workflow["jobs"]["open-pull-request"]["steps"] if s.get("id") == "apply-patch")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "GIT_CONFIG_NOSYSTEM": "1",
                   "GIT_CONFIG_GLOBAL": "/dev/null", "RUNNER_TEMP": tmp,
                   "GITHUB_OUTPUT": str(root / "output")}

            def git(repo, *args):
                return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args], cwd=repo,
                                      env=env, input="", capture_output=True, text=True, check=True, timeout=5).stdout

            def run(repo, body):
                return subprocess.run(["bash", "-c", body], cwd=repo, env=env,
                                      input="", capture_output=True, text=True, timeout=5)

            repos = [root / "preparation", root / "publication"]
            for repo in repos:
                (repo / "ockham").mkdir(parents=True)
                for path in ["Cargo.toml", "Cargo.lock", "ockham/Cargo.toml", "unrelated.txt"]:
                    (repo / path).write_text("before\n")
                git(repo, "init", "-q")
                git(repo, "add", ".")
                git(repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture")
            source, target = repos
            self.assertEqual(run(source, prepare).returncode, 0)
            self.assertFalse((root / "output").exists(), "no changes must not publish")
            for path in ["Cargo.toml", "Cargo.lock", "ockham/Cargo.toml", "unrelated.txt"]:
                (source / path).write_text("after\n")
            self.assertEqual(run(source, prepare).returncode, 0)
            self.assertEqual((root / "output").read_text(), "changed=true\n")
            patch_dir = root / "cargo-upgrade"
            patch_dir.mkdir()
            (patch_dir / "change.patch").write_text((root / "change.patch").read_text()
                                                   + git(source, "diff", "--binary", "--", "unrelated.txt"))
            result = run(target, apply)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(git(target, "diff", "--cached", "--name-only").splitlines(),
                             ["Cargo.lock", "Cargo.toml", "ockham/Cargo.toml"])
            self.assertEqual((target / "unrelated.txt").read_text(), "before\n")
            # Also reject a downloaded artefact containing only a forbidden file.
            (patch_dir / "change.patch").write_text(git(source, "diff", "--binary", "--", "unrelated.txt"))
            # Use the clean source HEAD as a separate target, without discarding state.
            only_forbidden = root / "forbidden-target"
            only_forbidden.mkdir()
            git(only_forbidden, "init", "-q")
            (only_forbidden / "unrelated.txt").write_text("before\n")
            result = run(only_forbidden, apply)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("dependency patch changes no permitted file", result.stdout + result.stderr)
            self.assertEqual((only_forbidden / "unrelated.txt").read_text(), "before\n")

    def test_live_push_check_fails_only_an_unpushed_dependabot_run(self):
        job = writers.load_workflows(ROOT)["ci.yml"]["jobs"]["version-commit"]
        checks = [s for s in job["steps"] if s.get("id") == "push-check"]
        self.assertEqual(len(checks), 1, "ci.yml: missing executable push check")
        for actor in ["dependabot[bot]", "github-actions[bot]", "maintainer"]:
            for pushed in ["true", "false", ""]:
                with self.subTest(actor=actor, pushed=pushed):
                    result = subprocess.run(["bash", "-c", checks[0]["run"]],
                                            env={"PATH": "/usr/bin:/bin", "GITHUB_ACTOR": actor,
                                                 "PUSHED": pushed},
                                            input="", capture_output=True, text=True, timeout=5)
                    if actor == "dependabot[bot]" and pushed != "true":
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("::error::", result.stdout + result.stderr)
                        self.assertIn("ACTIONS_PUSH_APP_", result.stdout + result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)

if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Validate Ockham's two routine writers from parsed GitHub Actions YAML."""

import argparse
from pathlib import Path
import re
import sys

import yaml


class WorkflowLoader(yaml.BaseLoader):
    """Keep YAML's `on` key and reject ambiguous duplicate mappings."""

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ValueError("duplicate or non-string YAML mapping key")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


BOT_PUSH = "stSoftwareAU/NEAT-AI-core/.github/actions/bot-push@"
APP_TOKEN = "actions/create-github-app-token@"
DEPENDENCIES = {"Cargo.toml", "ockham/Cargo.toml", "Cargo.lock"}
VERSION_PATHS = DEPENDENCIES - {"Cargo.toml"} | {
    "scripts/runlib.sh", "scripts/family-pins.sh", "scripts/cargo-build-cleanup.sh"
}
APP_INPUTS = {
    "app-client-id": "${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}",
    "app-private-key": "${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}",
}
PUSH_CHECK_ENV = {"PUSHED": "${{ steps.push.outputs.pushed }}"}
SECRET_REF = re.compile(
    r"secrets\s*(?:\.\s*([A-Za-z_][A-Za-z_0-9]*)|\[\s*['\"]([^'\"]+)['\"]\s*\])",
    re.IGNORECASE,
)


def normalise(value):
    return "".join(str(value).split())


def same_mapping(actual, expected):
    return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
        normalise(actual[k]) == normalise(v) for k, v in expected.items()
    )


def secret_names(value):
    if isinstance(value, dict):
        return set().union(set(), *(secret_names(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(set(), *(secret_names(v) for v in value))
    return {(a or b).upper() for a, b in SECRET_REF.findall(str(value))}


def validate(documents):
    """Return actionable contract failures; malformed or missing input fails closed."""
    errors = []

    def require(ok, location, rule):
        if not ok:
            errors.append(f"{location}: {rule}")

    for filename in ("ci.yml", "cargo-upgrade.yml"):
        workflow = documents.get(filename)
        if not isinstance(workflow, dict) or not isinstance(workflow.get("jobs"), dict):
            errors.append(f"{filename}: missing or malformed workflow/jobs")
            continue
        require(workflow.get("permissions") == {"contents": "read"}, filename,
                "native workflow token must be contents: read")
        require(not secret_names(workflow.get("env", {})), filename,
            "workflow-wide secrets are forbidden")
        require("ACTIONS_PUSH" not in secret_names(workflow), filename, "legacy ACTIONS_PUSH credential")
        jobs = workflow["jobs"]
        for name, job in jobs.items():
            location = f"{filename}/{name}"
            if not isinstance(job, dict):
                errors.append(f"{location}: malformed job")
                continue
            expected = ({"contents": "read", "checks": "write", "pull-requests": "write"}
                        if filename == "ci.yml" and name == "security" else
                        {} if filename == "ci.yml" and name == "ci-required" else {"contents": "read"})
            require(job.get("permissions") == expected, location,
                    "job must declare its minimal native permissions")
            require(not job.get("environment"), location, "routine jobs must not require an environment gate")
            for step in job.get("steps", []):
                require("ACTIONS_PUSH" not in secret_names(step), location, "legacy ACTIONS_PUSH credential")

        if filename == "ci.yml":
            trigger = workflow.get("on", {}).get("pull_request", {})
            require(isinstance(trigger, dict) and set(trigger.get("types", [])) == {
                "opened", "synchronize", "reopened", "ready_for_review"
            } and set(trigger.get("branches", [])) == {"Develop", "milestone/**"}
                and not any(k in trigger for k in ("paths", "paths-ignore", "branches-ignore")),
                filename, "PR checks must run on new heads into Develop and milestone branches")
            require("workflow_dispatch" in workflow.get("on", {}), filename, "optional dispatch must remain")
            required = jobs.get("ci-required", {})
            require(set(required.get("needs", [])) == {
                "validation", "quality", "security", "shell-checks", "spell-check",
                "version-increment", "version-commit"
            } and normalise(required.get("if")) == "always()", filename,
                "ci-required must retain the complete dependency chain")
            increment = jobs.get("version-increment")
            prepared = increment.get("steps") if isinstance(increment, dict) else None
            prepared = [s if isinstance(s, dict) else {} for s in prepared] if isinstance(prepared, list) else []
            for script, contract in (("scripts/runlib.sh", "./scripts/test-runlib.sh"),
                                     ("scripts/family-pins.sh", "./scripts/test-family-pins.sh")):
                found = [i for i, s in enumerate(prepared)
                         if s.get("name") == f"Refresh {script} from NEAT-AI-core"]
                check = prepared[found[0] + 1] if len(found) == 1 and found[0] + 1 < len(prepared) else {}
                run = str(check.get("run", ""))
                require(check.get("name") == f"Check the refreshed {script}"
                        and "shellcheck " in run and contract in run
                        and not check.keys() & {"if", "continue-on-error", "env"}
                        and "RUNNER_TEMP" not in run and "${{" not in run,
                        filename, f"refreshed {script} must be checked by the next step, without workflow-only inputs")
            writer = jobs.get("version-commit", {})
            checks = jobs.get("shell-checks", {}).get("steps", [])
            require(any(normalise(s.get("run", "")) == 'set-euopipefail./scripts/prepare-writer-test-provider.sh>"$RUNNER_TEMP/writer-app-token.cjs"'
                        and "if" not in s and "continue-on-error" not in s for s in checks),
                    filename, "CI must prepare the pinned public issuer separately")
            require(any(normalise(s.get("run", "")) == './scripts/test-writer-credentials.sh"$RUNNER_TEMP/writer-app-token.cjs"</dev/null'
                        and "if" not in s and "continue-on-error" not in s for s in checks),
                    filename, "CI must run the workflow and credential fixtures")
            require(writer.get("needs") == "version-increment" and normalise(writer.get("if")) ==
                    "needs.version-increment.outputs.changed=='true'", filename, "version patch hand-over required")
            calls = [s for s in writer.get("steps", []) if str(s.get("uses", "")).startswith(BOT_PUSH)]
            require(len(calls) == 1, filename, "one canonical bot-push call required")
            if calls:
                inputs = calls[0].get("with", {})
                require(inputs.get("allow-github-token") == "false" and "push-pat" not in inputs,
                        filename, "bot-push must disable native fallback and omit push-pat")
                require(all(normalise(inputs.get(k)) == normalise(v) for k, v in APP_INPUTS.items()),
                        filename, "bot-push must receive the App configuration")
                require(set(inputs.get("add-paths", "").split()) == VERSION_PATHS
                        and inputs.get("patch-artifact") == "version-increment", filename,
                        "version patch paths must remain restricted")
        else:
            require(workflow.get("on") == {
                "schedule": [{"cron": "0 6 * * 1"}], "workflow_dispatch": ""
            }, filename, "weekly schedule and optional dispatch must remain")
            prepare = jobs.get("upgrade", {})
            require(any("./scripts/family-pins.sh --hold-fresh" in s.get("run", "")
                        for s in prepare.get("steps", [])), filename, "dependency quarantine must remain")
            writer = jobs.get("open-pull-request", {})
            require(writer.get("needs") == "upgrade" and normalise(writer.get("if")) ==
                    "needs.upgrade.outputs.changed=='true'", filename, "dependency patch hand-over required")
            calls = [s for s in writer.get("steps", []) if str(s.get("uses", "")).startswith(APP_TOKEN)]
            require(len(calls) == 1, filename, "one canonical App token issuer required")
            if calls:
                mint = calls[0]
                require(mint.get("id") == "push-token", filename, "issuer output must feed publication")
                require(same_mapping(mint.get("with"), {
                    "client-id": APP_INPUTS["app-client-id"], "private-key": APP_INPUTS["app-private-key"],
                    "repositories": "${{ github.event.repository.name }}",
                    "permission-contents": "write", "permission-pull-requests": "write"
                }), filename, "App token must be repository-scoped with contents/PR write only")
                steps = writer.get("steps", [])
                index = steps.index(mint)
                publish = steps[index + 1] if index + 1 < len(steps) else {}
                require(str(publish.get("uses", "")).startswith("peter-evans/create-pull-request@")
                        and publish.get("with", {}).get("token") == "${{ steps.push-token.outputs.token }}"
                        and publish.get("with", {}).get("base") == "Develop"
                        and publish.get("with", {}).get("branch") == "chore/cargo-upgrade"
                        and set(publish.get("with", {}).get("add-paths", "").split()) == DEPENDENCIES,
                        filename, "fresh App token must immediately publish only dependency files to Develop")

        steps = writer.get("steps", [])
        require(not secret_names(writer.get("env", {})), filename, "job-wide publication secrets are forbidden")
        require("continue-on-error" not in writer, filename, "publication job must not hide failures")
        if filename == "ci.yml":
            index = steps.index(calls[0]) if calls else len(steps)
            check = steps[index + 1] if index + 1 < len(steps) else {}
            require(bool(calls) and calls[0].get("id") == "push" and check.get("id") == "push-check"
                    and same_mapping(check.get("env"), PUSH_CHECK_ENV) and bool(check.get("run")),
                    filename, "bot-push result must be checked by the next step, including Dependabot")
            require(not any(secret_names(s) for s in steps if s not in calls), filename,
                    "App configuration must reach only the bot-push inputs")
        require(isinstance(writer.get("timeout-minutes"), str)
                and writer["timeout-minutes"].isdigit() and 0 < int(writer["timeout-minutes"]) <= 10,
                filename, "publication must finish within 10 minutes of fresh issuance")
        for step in steps:
            require("if" not in step and "continue-on-error" not in step, filename,
                    "publication steps must not hide credential or push failures")
            allowed_actions = ("actions/checkout@", "actions/download-artifact@", BOT_PUSH) if filename == "ci.yml" else (
                "actions/checkout@", "actions/download-artifact@", APP_TOKEN, "peter-evans/create-pull-request@"
            )
            if "uses" in step:
                require(str(step["uses"]).startswith(allowed_actions), filename,
                        "publication must use trusted actions, without executing repository actions")
            else:
                require(step.get("id") == ("push-check" if filename == "ci.yml" else "apply-patch"), filename,
                        "publication must not execute preparation or repository scripts")
        for name, job in jobs.items():
            if job is not writer:
                require(not any(n.startswith("ACTIONS_PUSH_APP_") for n in secret_names(job)), f"{filename}/{name}",
                        "preparation and checks must not receive App configuration")
    return errors


def load_workflows(root):
    documents = {}
    for name in ("ci.yml", "cargo-upgrade.yml"):
        with (Path(root) / ".github/workflows" / name).open() as stream:
            documents[name] = yaml.load(stream, Loader=WorkflowLoader)
    return documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    try:
        errors = validate(load_workflows(args.root))
    except (OSError, ValueError, yaml.YAMLError, TypeError, AttributeError) as error:
        print(f"writer workflows: not checked: {error}", file=sys.stderr)
        return 1
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        return 1
    print("writer workflows: passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

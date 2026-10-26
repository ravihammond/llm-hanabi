"""Opt-in real Docker coverage for dependency reuse after local source edits."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from hanabi_live.source_identity import source_fingerprint

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DOCKERFILE = Path("docker/hanabi-live.Dockerfile")
SOURCE_DIRECTORY = Path("third_party/hanabi-live")


def _snapshot_context(destination: Path) -> Path:
    """Copy the current source into an independent Docker build context.

    Args:
        destination: Scenario value for destination.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the snapshot context behavior used by this scenario.
    source = REPOSITORY_ROOT / SOURCE_DIRECTORY
    tracked = subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")
    for relative in tracked:
        if not relative or not (source / relative).is_file():
            continue
        target = destination / SOURCE_DIRECTORY / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    for relative in (DOCKERFILE, Path(".dockerignore")):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPOSITORY_ROOT / relative, target)
    return destination


def _offline_compilation(context: Path) -> None:
    """Deny network only to the unchanged production compilation instructions.

    Args:
        context: Scenario value for context.
    """
    # Preserve the offline compilation behavior used by this scenario.
    path = context / DOCKERFILE
    lines = iter(path.read_text().splitlines(keepends=True))
    output = []
    for line in lines:
        instruction = [line]
        while instruction[-1].rstrip().endswith("\\"):
            instruction.append(next(lines))
        text = "".join(instruction)
        scripts = ("packages/client/build_client.sh", "server/build_server.sh")
        if text.startswith("RUN ") and any(script in text for script in scripts):
            text = text.replace("RUN ", "RUN --network=none ", 1)
        output.append(text)
    path.write_text("".join(output))


def _build(
    context: Path, tag: str, revision: str, fingerprint: str, log: Path
) -> list[dict]:
    """Build the real image and retain final BuildKit cache facts for each step.

    Args:
        context: Scenario value for context.
        tag: Scenario value for tag.
        revision: Scenario value for revision.
        fingerprint: Scenario value for fingerprint.
        log: Scenario value for log.

    Returns:
        The value expected by this scenario's caller.
    """
    # Preserve the build behavior used by this scenario.
    command = [
        "docker",
        "buildx",
        "build",
        "--load",
        "--tag",
        tag,
        "--file",
        str(DOCKERFILE),
        "--target",
        "server",
        "--progress",
        "rawjson",
        "--build-arg",
        f"HANABI_LIVE_COMMIT={revision}",
        "--build-arg",
        f"HANABI_LIVE_SOURCE_FINGERPRINT={fingerprint}",
        ".",
    ]
    with log.open("w") as output:
        completed = subprocess.run(
            command,
            cwd=context,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=1200,
        )
    assert completed.returncode == 0, (
        f"Docker build failed; see {log}\n{log.read_text()[-6000:]}"
    )
    vertices = {}
    for line in log.read_text().splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        for vertex in payload.get("vertexes", [payload]):
            identity = vertex.get("id", vertex.get("digest"))
            if identity and vertex.get("name"):
                vertices[identity] = {**vertices.get(identity, {}), **vertex}
    return list(vertices.values())


def _assert_cached_dependencies(vertices: list[dict]) -> None:
    """Require cached dependencies and executed source compilation instructions.

    Args:
        vertices: Scenario value for vertices.
    """
    # Preserve the assert cached dependencies behavior used by this scenario.
    for dependency in ("apt-get install", "npm install", "go mod download"):
        steps = [vertex for vertex in vertices if dependency in vertex["name"]]
        assert steps, f"No dependency step observed for {dependency}"
        assert all(step.get("cached") for step in steps), steps
    for script in ("packages/client/build_client.sh", "server/build_server.sh"):
        steps = [vertex for vertex in vertices if script in vertex["name"]]
        assert steps, f"No source build observed for {script}"
        assert all(
            step.get("completed") and not step.get("cached") for step in steps
        ), steps


def _assert_image_identity(tag: str, revision: str, fingerprint: str) -> None:
    """Verify the rebuilt image retains the requested current source identity.

    Args:
        tag: Scenario value for tag.
        revision: Scenario value for revision.
        fingerprint: Scenario value for fingerprint.
    """
    # Preserve the assert image identity behavior used by this scenario.
    inspected = subprocess.run(
        ["docker", "image", "inspect", tag, "--format", "{{json .Config.Labels}}"],
        check=True,
        capture_output=True,
        text=True,
    )
    labels = json.loads(inspected.stdout)
    assert labels["org.opencontainers.image.revision"] == revision
    assert labels["io.llm-hanabi.hanabi-live.source-fingerprint"] == fingerprint


def test_source_edits_reuse_dependencies_and_compile_offline(tmp_path: Path) -> None:
    """A fresh source revision rebuilds current code without reinstalling packages.

    Args:
        tmp_path: Temporary workspace isolated for this scenario.
    """
    # Exercise the source edits reuse dependencies and compile offline scenario and check
    # its observable outcome.
    if os.environ.get("RUN_HANABI_LIVE_BUILD_CACHE") != "1":
        pytest.skip("set RUN_HANABI_LIVE_BUILD_CACHE=1 to build real Docker images")
    context = _snapshot_context(tmp_path / "context")
    revision = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT / SOURCE_DIRECTORY), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    fingerprint = source_fingerprint(REPOSITORY_ROOT / SOURCE_DIRECTORY)
    tag = f"hanabi-live-build-cache-test:{uuid4().hex}"
    try:
        _build(context, tag, revision, fingerprint, tmp_path / "baseline.log")
        source = context / SOURCE_DIRECTORY / "server/src/main.go"
        # A repeated run must not reuse the previous run's edited source layer.
        source.write_text(
            source.read_text() + f"\n// Local source cache regression: {tag}.\n"
        )
        revision, fingerprint = revision + "-edited", fingerprint + "-edited"
        _offline_compilation(context)
        vertices = _build(context, tag, revision, fingerprint, tmp_path / "edited.log")
        _assert_cached_dependencies(vertices)
        _assert_image_identity(tag, revision, fingerprint)
    finally:
        subprocess.run(
            ["docker", "image", "rm", tag],
            capture_output=True,
            check=False,
            timeout=30,
        )

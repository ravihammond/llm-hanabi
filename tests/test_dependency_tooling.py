import json
import re
import subprocess
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
LEGACY_TOOL = "po" + "etry"
LEGACY_LOCK = f"{LEGACY_TOOL}.lock"
HISTORICAL_DOC_DIRS = {
    REPO_ROOT / "docs",
    REPO_ROOT / "docs" / "adr",
}


def _is_historical_doc(path: Path) -> bool:
    return any(path.is_relative_to(doc_dir) for doc_dir in HISTORICAL_DOC_DIRS)


def _tracked_files() -> list[Path]:
    return [
        REPO_ROOT / path
        for path in subprocess.check_output(
            ["git", "ls-files"],
            cwd=REPO_ROOT,
            text=True,
        ).splitlines()
    ]


def test_active_tooling_has_no_legacy_dependency_manager_references() -> None:
    offenders: list[str] = []

    for path in _tracked_files():
        if (
            not path.is_file()
            or _is_historical_doc(path)
            or "__pycache__" in path.parts
        ):
            continue

        if path.name == LEGACY_LOCK:
            offenders.append(str(path.relative_to(REPO_ROOT)))
            continue

        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue

        if LEGACY_TOOL in text.lower():
            offenders.append(str(path.relative_to(REPO_ROOT)))

    assert offenders == []


def test_project_metadata_uses_one_uv_dependency_model() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    jaxmarl_dependencies = [
        dependency
        for dependency in pyproject["project"]["dependencies"]
        if dependency.startswith("jaxmarl @ ")
    ]

    assert "dependency-groups" in pyproject
    assert LEGACY_TOOL not in pyproject.get("tool", {})
    assert jaxmarl_dependencies == [
        "jaxmarl @ git+https://github.com/ravihammond/JaxMARL.git@"
        "hanabi-seat-order-v1"
    ]


def test_project_uv_python_policy_avoids_active_conda_interpreters() -> None:
    uv_config = tomllib.loads((REPO_ROOT / "uv.toml").read_text())
    python_pin = (REPO_ROOT / ".python-version").read_text().strip()

    assert python_pin == "cpython@3.11"
    assert uv_config["python-preference"] == "only-managed"


def test_project_metadata_exposes_gpu_extra_without_cuda_in_default_deps() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    dependencies = pyproject["project"]["dependencies"]
    optional_dependencies = pyproject["project"]["optional-dependencies"]
    default_cuda_dependencies = [
        dependency
        for dependency in dependencies
        if "cuda" in dependency.lower()
        or "pjrt" in dependency.lower()
        or dependency.lower().startswith("nvidia-")
    ]

    assert "jax==0.4.33" in dependencies
    assert "jaxlib==0.4.33" in dependencies
    assert optional_dependencies["gpu"] == ["jax[cuda12]==0.4.33"]
    assert default_cuda_dependencies == []


def test_jaxmarl_lock_uses_explicit_commit_not_mutable_branch() -> None:
    lock_text = (REPO_ROOT / "uv.lock").read_text()

    assert "rev=hanabi-seat-order#" not in lock_text
    assert "FLAIROx/JaxMARL" not in lock_text
    assert re.search(
        r"ravihammond/JaxMARL\.git\?rev=hanabi-seat-order-v1"
        r"#4ac5fbd76f74420341c49ead2fb3ed35e2fde0bc",
        lock_text,
    )


def test_uv_lock_captures_cuda_jax_extra_without_changing_default_jax() -> None:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    packages_by_name = {package["name"]: package for package in lock["package"]}
    root_package = packages_by_name["llm-hanabi"]
    gpu_dependencies = root_package["optional-dependencies"]["gpu"]
    package_names = packages_by_name.keys()

    assert any(
        dependency.get("name") == "jax"
        and (
            dependency.get("extra") == ["cuda12"]
            or dependency.get("extras") == ["cuda12"]
        )
        for dependency in gpu_dependencies
    )
    assert "jax-cuda12-plugin" in package_names
    assert "jax-cuda12-pjrt" in package_names
    assert "nvidia-cuda-runtime-cu12" in package_names
    assert {
        "name": "jax",
        "specifier": "==0.4.33",
    } in root_package["metadata"]["requires-dist"]
    assert {
        "name": "jaxlib",
        "specifier": "==0.4.33",
    } in root_package["metadata"]["requires-dist"]
    assert {
        "name": "jax",
        "extras": ["cuda12"],
        "marker": "extra == 'gpu'",
        "specifier": "==0.4.33",
    } in root_package["metadata"]["requires-dist"]


def test_training_dockerfile_installs_with_uv() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()

    assert "FROM ghcr.io/astral-sh/uv:python3.11-bookworm" in dockerfile
    assert "uv sync --frozen" in dockerfile
    assert "tmux" in dockerfile
    assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in dockerfile
    assert LEGACY_TOOL not in dockerfile.lower()


def test_training_dockerfile_selects_gpu_extra_with_use_cuda_build_arg() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()

    assert "ARG USE_CUDA=1" in dockerfile
    assert "uv sync --frozen --extra gpu --no-install-project" in dockerfile
    assert "uv sync --frozen --extra gpu" in dockerfile
    assert 'if [ "$USE_CUDA" = "0" ]' in dockerfile
    assert "import jax, jax_cuda12_plugin" in dockerfile


def test_shared_test_base_image_owns_agent_and_hanabi_live_toolchain() -> None:
    dockerfile_path = REPO_ROOT / "docker" / "test-base.Dockerfile"
    hanabi_live_dockerfile = (
        REPO_ROOT / "docker" / "hanabi-live.Dockerfile"
    ).read_text()
    go_version = re.search(
        r"(?m)^FROM golang:(?P<version>\d+\.\d+)-", hanabi_live_dockerfile
    )
    postgres_major = re.search(
        r"FROM postgres:(?P<major>\d+)", hanabi_live_dockerfile
    )

    assert go_version is not None
    assert postgres_major is not None
    assert dockerfile_path.exists()

    dockerfile = dockerfile_path.read_text()

    assert "FROM ghcr.io/astral-sh/uv:python3.11-bookworm" in dockerfile
    assert f"FROM postgres:${{POSTGRES_MAJOR}}-bookworm" in dockerfile
    assert re.search(
        rf"(?m)^ARG GO_VERSION={re.escape(go_version.group('version'))}\.\d+$",
        dockerfile,
    )
    assert f"ARG POSTGRES_MAJOR={postgres_major.group('major')}" in dockerfile
    assert "ARG NODE_MAJOR=22" in dockerfile
    assert "/usr/lib/postgresql/${POSTGRES_MAJOR}/bin" in dockerfile
    assert "mkdir -p /tmp/postgres-data /var/run/postgresql" in dockerfile
    assert "chmod 1777 /tmp/postgres-data /var/run/postgresql" in dockerfile
    assert "PGDATA=/tmp/postgres-data/data" in dockerfile
    assert "mkdir -p /tmp/postgres-data/data" not in dockerfile
    assert "ENTRYPOINT []" in dockerfile
    assert "playwright install --with-deps chromium" in dockerfile
    assert "npm install -g playwright@" in dockerfile
    assert "libosmesa6" in dockerfile
    assert "libglx-mesa0" in dockerfile
    assert "JAX_PLATFORMS=cpu" in dockerfile
    assert "MUJOCO_GL=osmesa" in dockerfile
    assert "PYGAME_HIDE_SUPPORT_PROMPT=1" in dockerfile
    assert "WANDB_MODE=disabled" in dockerfile


def test_sandcastle_image_builds_single_agent_image_from_test_base() -> None:
    dockerfile = (REPO_ROOT / ".sandcastle" / "Dockerfile").read_text()
    duplicated_toolchain_fragments = [
        "ghcr.io/astral-sh/uv",
        "node:",
        "libosmesa6",
        "libglx-mesa0",
        "postgresql-",
        "golang",
        "playwright install",
        "uv python install",
    ]

    assert re.search(r"(?m)^FROM test-base(?::latest)?$", dockerfile)
    assert "npm install -g @openai/codex" in dockerfile
    assert re.search(r"apt-get install -y(?: --no-install-recommends)? gh", dockerfile)
    assert "ARG AGENT_UID=1000" in dockerfile
    assert "ARG AGENT_GID=1000" in dockerfile
    assert 'getent group "${AGENT_GID}"' in dockerfile
    assert 'groupadd --gid "${AGENT_GID}" agent' in dockerfile
    assert "useradd" in dockerfile
    assert "CODEX_HOME=/home/agent/.codex" in dockerfile
    assert "mkdir -p /home/agent/.codex" in dockerfile
    assert 'CMD ["sleep", "infinity"]' in dockerfile
    assert "ENTRYPOINT" not in dockerfile
    assert all(fragment not in dockerfile for fragment in duplicated_toolchain_fragments)


def test_sandcastle_image_does_not_prewarm_project_uv_environment() -> None:
    dockerfile = (REPO_ROOT / ".sandcastle" / "Dockerfile").read_text()

    assert "UV_PROJECT_ENVIRONMENT=/home/agent/.cache/llm-hanabi/venv" not in dockerfile
    assert "UV_CACHE_DIR=/home/agent/.cache/uv" not in dockerfile
    assert "pyproject.toml uv.lock README.md LICENSE /tmp/llm-hanabi/" not in dockerfile
    assert "uv sync --locked --no-install-project" not in dockerfile
    assert "chown -R \"${AGENT_UID}:${AGENT_GID}\" /home/agent/.cache" not in dockerfile


def test_single_sandcastle_image_installs_only_docker_client_tooling() -> None:
    dockerfile = (REPO_ROOT / ".sandcastle" / "Dockerfile").read_text()
    service_dependency_fragments = [
        "postgresql-",
        "golang",
        "cloudflared",
        "willflame",
        "playwright install",
        "libosmesa6",
        "libglx-mesa0",
    ]

    assert re.search(r"(?m)^FROM test-base(?::latest)?$", dockerfile)
    assert "download.docker.com/linux/debian" in dockerfile
    assert "docker-ce-cli" in dockerfile
    assert "docker-compose-plugin" in dockerfile
    assert "docker-ce " not in dockerfile
    assert "containerd.io" not in dockerfile
    assert "docker-buildx-plugin" not in dockerfile
    assert "USER ${AGENT_UID}:${AGENT_GID}" in dockerfile
    assert all(fragment not in dockerfile for fragment in service_dependency_fragments)


def test_sandcastle_has_no_derived_docker_capable_dockerfile() -> None:
    dockerfile = (REPO_ROOT / ".sandcastle" / "Dockerfile").read_text()

    assert not (REPO_ROOT / ".sandcastle" / "Dockerfile.docker").exists()
    assert "FROM sandcastle:llm-hanabi" not in dockerfile


def test_sandcastle_scripts_keep_single_public_run_command() -> None:
    package_json = json.loads((REPO_ROOT / "package.json").read_text())
    scripts = package_json["scripts"]

    assert scripts["sandcastle"] == "tsx .sandcastle/main.mts"
    assert (
        scripts["sandcastle:docker-reset"]
        == "tsx .sandcastle/main.mts docker-reset"
    )
    assert (
        scripts["test:sandcastle"]
        == "node --import tsx --test .sandcastle/*.test.mts .sandcastle/*.test.ts"
    )
    assert "sandcastle:docker" not in scripts


def test_docker_capable_sandcastle_docs_cover_compose_lifecycle_reset_and_followups() -> None:
    text = (REPO_ROOT / "docs" / "sandcastle.md").read_text()
    adr = (
        REPO_ROOT
        / "docs"
        / "adr"
        / "0068-docker-capable-sandcastle-uses-ephemeral-dind-sidecar.md"
    ).read_text()
    required_fragments = [
        "Standard Sandcastle Sandbox",
        "Docker-capable Sandcastle Sandbox",
        "`npm run sandcastle -- --docker`",
        "`npm run sandcastle:docker-reset`",
        "explicitly trusted mode",
        "Compose owns the Docker-capable `dindtest` topology and lifecycle",
        "sandcastle-llm-hanabi-dindtest",
        "sandcastle-llm-hanabi-dind-cache",
        "`/var/lib/docker`",
        "repo-scoped named volume",
        "loopback-only inside the sandbox pair",
        "not published to the host or LAN",
        "Compose uses provider-local `compose.yaml`",
        "npm run sandcastle_dindtest -- --config path/to/config.yaml --exec",
        "`docker compose down --remove-orphans`",
        "`docker compose up --wait --remove-orphans`",
        "does not pre-remove fixed container names",
        "does not remove the `sandcastle-llm-hanabi-dind-cache` volume",
        "remove only the `sandcastle-llm-hanabi-dind-cache` volume",
        "broad Docker prune commands are out of scope",
        "worker concurrency",
        "Docker-capable mode is limited to one worker",
        "Remaining #36 work",
        "#62",
        "#66",
    ]

    for fragment in required_fragments:
        assert fragment in text

    assert "docker system prune" not in text
    assert "docker container prune" not in text
    assert "docker volume prune" not in text
    assert "npm run sandcastle_dindtest -- --docker" not in text
    assert "startup uses the deterministic sidecar as the concurrency signal" not in text
    assert "direct sidecar prototype" not in text
    assert "untrusted security boundary" not in text

    for fragment in [
        "Compose owns the Docker-capable `dindtest` topology and lifecycle",
        "explicitly trusted mode",
        "loopback-only inside the sandbox pair",
        "not published to the host or LAN",
        "does not pin service `container_name` values",
        "Compose uses provider-local `compose.yaml`",
        "up --wait --remove-orphans",
        "rather than pre-removing fixed container names",
        "Normal close uses `docker compose down --remove-orphans`",
        "without removing the repo-scoped named cache volume",
        "broad Docker prune commands stay out of scope",
    ]:
        assert fragment in adr

    assert "untrusted security boundary" not in adr


def test_sandcastle_dindtest_configures_provider_owned_submodules() -> None:
    dindtest = (REPO_ROOT / ".sandcastle" / "dindtest.mts").read_text()

    assert "--config <path-to-yaml>" in dindtest
    assert "--config is required; requires a value." in dindtest
    assert "requires a value." in dindtest
    assert "submodules: 'recursive'" in dindtest
    assert "submodules: {" not in dindtest
    assert "mode: 'auto'" not in dindtest
    assert "recursive: true" not in dindtest
    assert "sync: true" not in dindtest
    assert "jobs: 4" not in dindtest
    assert "timeoutMs:" not in dindtest
    assert "verify: true" not in dindtest
    assert "onHead: 'allow'" not in dindtest
    assert "composeFile:" not in dindtest
    assert "const PREPARE_SUBMODULES_COMMAND =" not in dindtest
    assert "GIT_TERMINAL_PROMPT=0 git submodule" not in dindtest
    assert "onWorktreeReady" not in dindtest
    assert "hooks:" not in dindtest
    assert "git submodule sync --recursive --" not in dindtest
    assert "git submodule update --init --recursive --" not in dindtest
    assert "third_party/hanabi-live/install/database_schema.sql" not in dindtest
    assert "third_party/willflame-bot/package.json" not in dindtest
    assert "SUBMODULE_TIMEOUT_MS = 300_000" not in dindtest
    assert "dockerCompose({" in dindtest
    assert "--docker" not in dindtest
    assert "buildProvider" not in dindtest
    assert "configs/hanabi_live/local_willflame.yaml" not in dindtest
    assert "--exec" in dindtest
    assert "sandbox.exec(command" in dindtest


def test_dockerignore_excludes_generated_local_build_contexts() -> None:
    dockerignore = (REPO_ROOT / ".dockerignore").read_text().splitlines()

    assert ".cache/" in dockerignore
    assert ".local/" in dockerignore
    assert "**/.venv" in dockerignore
    assert "node_modules/" in dockerignore
    assert "**/outputs/" in dockerignore
    assert "**/models/" in dockerignore
    assert ".sandcastle/worktrees/" in dockerignore
    assert ".sandcastle/logs/" in dockerignore


def test_make_lock_target_uses_uv_lock() -> None:
    makefile = (REPO_ROOT / "Makefile").read_text()

    assert re.search(r"(?m)^lock:\n\tuv lock$", makefile)
    assert "export-lock" not in makefile
    assert LEGACY_TOOL not in makefile.lower()


def test_make_build_defaults_to_gpu_and_exposes_runtime_gpu_assertion() -> None:
    makefile = (REPO_ROOT / "Makefile").read_text()
    assertion_script = (REPO_ROOT / "scripts" / "assert_gpu_jax.py").read_text()

    assert re.search(r"(?m)^USE_CUDA \?= 1$", makefile)
    assert "--build-arg USE_CUDA=$(USE_CUDA)" in makefile
    assert re.search(
        r"(?m)^verify-gpu-jax:\n\t\$\(UV_RUN\) --extra gpu python scripts/assert_gpu_jax.py$",
        makefile,
    )
    assert 'devices = jax.devices("gpu")' in assertion_script
    assert "assert devices" in assertion_script


def test_mutagen_sync_tracks_uv_lock_bidirectionally() -> None:
    sync_script = (REPO_ROOT / "scripts" / "mutagen_sync.sh").read_text()

    assert "--ignore=\"$IGNORES,uv.lock," in sync_script
    assert '--ignore="*,!uv.lock"' in sync_script
    assert LEGACY_LOCK not in sync_script


def test_mutagen_sync_ignores_sandcastle_runtime_dirs() -> None:
    sync_script = (REPO_ROOT / "scripts" / "mutagen_sync.sh").read_text()

    assert ".sandcastle/logs" in sync_script
    assert ".sandcastle/worktrees" in sync_script
    assert ".sandcastle/artifacts" in sync_script


def test_make_and_shell_entrypoints_run_python_through_uv() -> None:
    checked_paths = [
        REPO_ROOT / "Makefile",
        *sorted((REPO_ROOT / "scripts").glob("run_*.sh")),
        REPO_ROOT / "scripts" / "test.sh",
        REPO_ROOT / "scripts" / "test_ah2ac2.sh",
        *sorted((REPO_ROOT / "src" / "obl" / "obl_train" / "willflame").glob("*.sh")),
    ]
    python_call = re.compile(r"\bpython(?:3)?\b")
    offenders = []

    for path in checked_paths:
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if python_call.search(line) and "uv run" not in line and "$(UV_RUN)" not in line:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{line_number}")

    assert offenders == []

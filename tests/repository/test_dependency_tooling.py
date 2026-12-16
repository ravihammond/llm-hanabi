import re
import subprocess
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_TOOL = "po" + "etry"
LEGACY_LOCK = f"{LEGACY_TOOL}.lock"
HISTORICAL_DOC_DIRS = {
    REPO_ROOT / "docs",
    REPO_ROOT / "docs" / "adr",
}


def _is_historical_doc(path: Path) -> bool:
    """Identify documentation exempt from active dependency naming rules.

    Args:
        path: Repository file being classified.

    Returns:
        Whether the path lies under a historical documentation directory.
    """

    # Keep historical dependency descriptions outside the active-tooling scan.
    return any(path.is_relative_to(doc_dir) for doc_dir in HISTORICAL_DOC_DIRS)


def _tracked_files() -> list[Path]:
    """List tracked files within the supported operational roots.

    Returns:
        Absolute paths of supported tracked files in Git listing order.
    """

    # Enumerate active roots and root metadata without traversing retired source trees.
    return [
        REPO_ROOT / path
        for path in subprocess.check_output(
            [
                "git",
                "ls-files",
                "--",
                ":(top,glob)*",
                "src/rl",
                "src/hanabi_live",
                "src/willflame_interface",
                "tests",
                "scripts",
                "configs",
                "docs",
                ".agents",
                ".codex",
            ],
            cwd=REPO_ROOT,
            text=True,
        ).splitlines()
    ]


def test_active_tooling_has_no_legacy_dependency_manager_references() -> None:
    """Check active files for retired dependency tooling."""

    # Skip historical or absent files before reading active text resources.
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
    """Check the declared dependency model and pinned JAXMARL source."""

    # Inspect project metadata without importing or installing its dependencies.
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
    """Check the managed Python selection policy."""

    # Let uv select a managed interpreter without depending on a deleted local pin.
    uv_config = tomllib.loads((REPO_ROOT / "uv.toml").read_text())

    assert uv_config["python-preference"] == "only-managed"


def test_project_metadata_exposes_gpu_extra_without_cuda_in_default_deps() -> None:
    """Check that CUDA dependencies remain an explicit optional extra."""

    # Separate optional GPU dependencies from the default installation requirements.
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
    """Check the locked JAXMARL revision."""

    # Verify the recorded commit without resolving the upstream repository.
    lock_text = (REPO_ROOT / "uv.lock").read_text()

    assert "rev=hanabi-seat-order#" not in lock_text
    assert "FLAIROx/JaxMARL" not in lock_text
    assert re.search(
        r"ravihammond/JaxMARL\.git\?rev=hanabi-seat-order-v1"
        r"#4ac5fbd76f74420341c49ead2fb3ed35e2fde0bc",
        lock_text,
    )


def test_uv_lock_captures_cuda_jax_extra_without_changing_default_jax() -> None:
    """Check locked CPU and optional CUDA JAX dependencies."""

    # Index the lock entries before checking the project extra and exact versions.
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    packages_by_name = {package["name"]: package for package in lock["package"]}
    root_package = packages_by_name["llm-hanabi"]
    requirements = root_package["metadata"]["requires-dist"]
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
    } in requirements
    assert {
        "name": "jaxlib",
        "specifier": "==0.4.33",
    } in requirements
    assert {
        "name": "jax",
        "extras": ["cuda12"],
        "marker": "extra == 'gpu'",
        "specifier": "==0.4.33",
    } in requirements


def test_training_dockerfile_installs_with_uv() -> None:
    """Check the training image installation toolchain."""

    # Inspect the image recipe without building or running Docker.
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()

    assert "FROM ghcr.io/astral-sh/uv:python3.11-bookworm" in dockerfile
    assert "uv sync --frozen" in dockerfile
    assert "tmux" in dockerfile
    assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in dockerfile
    assert LEGACY_TOOL not in dockerfile.lower()


def test_training_dockerfile_selects_gpu_extra_with_use_cuda_build_arg() -> None:
    """Check the training image GPU build switch."""

    # Verify both dependency installation stages retain the optional GPU branch.
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()

    assert "ARG USE_CUDA=1" in dockerfile
    assert "uv sync --frozen --extra gpu --no-install-project" in dockerfile
    assert "uv sync --frozen --extra gpu" in dockerfile
    assert 'if [ "$USE_CUDA" = "0" ]' in dockerfile
    assert "import jax, jax_cuda12_plugin" in dockerfile


def test_shared_test_base_image_owns_agent_and_hanabi_live_toolchain() -> None:
    """Check shared image ownership and matching service versions."""

    # Derive service versions from the Live image before checking the common base.
    dockerfile_path = REPO_ROOT / "docker" / "test-base.Dockerfile"
    hanabi_live_dockerfile = (
        REPO_ROOT / "docker" / "hanabi-live.Dockerfile"
    ).read_text()
    go_version = re.search(
        r"(?m)^FROM golang:(?P<version>\d+\.\d+)-", hanabi_live_dockerfile
    )
    postgres_major = re.search(r"FROM postgres:(?P<major>\d+)", hanabi_live_dockerfile)

    assert go_version is not None
    assert postgres_major is not None
    assert dockerfile_path.exists()

    dockerfile = dockerfile_path.read_text()

    assert "FROM ghcr.io/astral-sh/uv:python3.11-bookworm" in dockerfile
    assert "FROM postgres:${POSTGRES_MAJOR}-bookworm" in dockerfile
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


def test_dockerignore_excludes_generated_local_build_contexts() -> None:
    """Check generated files stay outside Docker build contexts."""

    # Compare complete ignore lines so required directory patterns remain explicit.
    dockerignore = (REPO_ROOT / ".dockerignore").read_text().splitlines()

    assert ".cache/" in dockerignore
    assert ".local/" in dockerignore
    assert "**/.venv" in dockerignore
    assert "node_modules/" in dockerignore
    assert "**/outputs/" in dockerignore
    assert "**/models/" in dockerignore


def test_make_lock_target_uses_uv_lock() -> None:
    """Check the Make lock target uses the current dependency manager."""

    # Check the exact recipe as well as removal of legacy lock commands.
    makefile = (REPO_ROOT / "Makefile").read_text()

    assert re.search(r"(?m)^lock:\n\tuv lock$", makefile)
    assert "export-lock" not in makefile
    assert LEGACY_TOOL not in makefile.lower()


def test_make_build_defaults_to_gpu_and_exposes_runtime_gpu_assertion() -> None:
    """Check the Make GPU default and runtime verification launcher."""

    # Inspect both the launcher and its assertion script without probing a GPU.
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
    """Check bidirectional synchronization of the current lockfile."""

    # Inspect lockfile inclusion rules without starting a synchronization session.
    sync_script = (REPO_ROOT / "scripts" / "mutagen_sync.sh").read_text()

    assert '--ignore="$IGNORES,uv.lock,' in sync_script
    assert '--ignore="*,!uv.lock"' in sync_script
    assert LEGACY_LOCK not in sync_script


def test_make_and_shell_entrypoints_run_python_through_uv() -> None:
    """Check Make and shell Python invocations use the repository environment."""

    # Enumerate launcher files before checking each Python invocation in context.
    checked_paths = [
        REPO_ROOT / "Makefile",
        *sorted((REPO_ROOT / "scripts").glob("run_*.sh")),
        *sorted((REPO_ROOT / "src" / "rl" / "willflame").glob("*.sh")),
    ]
    python_call = re.compile(r"\bpython(?:3)?\b")
    offenders = []

    for path in checked_paths:
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if (
                python_call.search(line)
                and "uv run" not in line
                and "$(UV_RUN)" not in line
            ):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{line_number}")

    assert offenders == []

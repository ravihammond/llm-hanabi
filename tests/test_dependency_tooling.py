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
        r"(?m)^verify-gpu-jax:\n\tuv run --extra gpu python scripts/assert_gpu_jax.py$",
        makefile,
    )
    assert 'devices = jax.devices("gpu")' in assertion_script
    assert "assert devices" in assertion_script


def test_mutagen_sync_tracks_uv_lock_bidirectionally() -> None:
    sync_script = (REPO_ROOT / "scripts" / "mutagen_sync.sh").read_text()

    assert "--ignore=\"$IGNORES,uv.lock," in sync_script
    assert '--ignore="*,!uv.lock"' in sync_script
    assert LEGACY_LOCK not in sync_script


def test_make_and_shell_entrypoints_run_python_through_uv() -> None:
    checked_paths = [
        REPO_ROOT / "Makefile",
        *sorted((REPO_ROOT / "scripts").glob("run_*.sh")),
        REPO_ROOT / "scripts" / "test.sh",
        REPO_ROOT / "scripts" / "test_ah2ac2.sh",
        *sorted((REPO_ROOT / "src" / "obl" / "obl_train" / "wilflame").glob("*.sh")),
    ]
    bare_python = re.compile(
        r"(?<!uv run )(?<!uv run --extra gpu )(?<!\$\(UV_RUN\) )\bpython(?:3)?\b"
    )
    offenders = []

    for path in checked_paths:
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if bare_python.search(line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{line_number}")

    assert offenders == []

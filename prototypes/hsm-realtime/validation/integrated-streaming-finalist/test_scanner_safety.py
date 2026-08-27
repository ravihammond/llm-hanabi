"""Pure output, capability, quarantine, and import-ownership tests."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent


def _load(filename: str, name: str):
    """Load one standard-library-only scanner module by exact path."""

    module_spec = importlib.util.spec_from_file_location(name, HERE / filename)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(filename)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


contract = _load("scanner_contract.py", "safety_streaming_scanner_contract")
guard = _load("scanner_guard.py", "safety_streaming_scanner_guard")
scanner = _load("scan_legal_action_envelope.py", "safety_streaming_legal_scanner")


def _worker_spec(temporary: Path, spec_path: Path, child: Path, progress: Path) -> dict:
    """Build the private path subset needed by the pure worker guard."""

    return {
        "worker_protocol": {
            "temporary_root": str(temporary.resolve()),
            "spec_path": str(spec_path.resolve()),
            "child_result": str(child.resolve()),
            "progress": str(progress.resolve()),
        }
    }


def test_every_repository_output_coordinate_is_forbidden(tmp_path: Path) -> None:
    """Reject existing/nonexistent source, .git, candidate, and unrelated paths."""

    corpora = [contract.PRESET_CORPUS]
    jaxmarl_root, _, _ = contract.jaxmarl_inventory()
    targets = (
        contract.REPO / "scanner-result.json",
        contract.REPO / ".git/scanner-result.json",
        contract.REPO / "unrelated-root/scanner-result.json",
        contract.FINALIST / "scanner-result.json",
        contract.PRESET_CORPUS,
        jaxmarl_root / "scanner-result.json",
    )
    for target in targets:
        with pytest.raises(ValueError):
            contract.validate_output_path(target, corpora)
    assert contract.validate_output_path(tmp_path / "safe.json", corpora).is_absolute()


def test_output_alias_into_repository_is_rejected(tmp_path: Path) -> None:
    """Resolve parent aliases before containment and reject file symlinks."""

    parent_alias = tmp_path / "repo-alias"
    parent_alias.symlink_to(contract.REPO, target_is_directory=True)
    with pytest.raises(ValueError, match="forbidden"):
        contract.validate_output_path(parent_alias / "future.json", [contract.PRESET_CORPUS])
    file_alias = tmp_path / "file.json"
    file_alias.symlink_to(contract.PRESET_CORPUS)
    with pytest.raises(ValueError):
        contract.validate_output_path(file_alias, [contract.PRESET_CORPUS])


def test_external_corpus_sibling_output_is_safe_but_corpus_itself_is_not(tmp_path: Path) -> None:
    """Handle external corpora without treating their whole parent as protected."""

    external_corpus = tmp_path / "corpus.json"
    external_corpus.write_text("{}")
    output = tmp_path / "result.json"
    assert contract.validate_output_path(output, [external_corpus]) == output.resolve()
    with pytest.raises(ValueError, match="overwrite manifest input"):
        contract.validate_output_path(external_corpus, [external_corpus])


def test_private_worker_requires_capability_before_any_output(tmp_path: Path) -> None:
    """An ordinary direct worker descriptor cannot authorize evidence writes."""

    child = tmp_path / "child.json"
    progress = tmp_path / "progress.json"
    with pytest.raises(PermissionError, match="descriptor"):
        guard.read_supervisor_capability(-1, "0" * 64, os.getppid())
    assert not child.exists() and not progress.exists()


def test_direct_worker_cli_fails_before_writing(tmp_path: Path) -> None:
    """Exercise the private dispatch with no inherited supervisor capability."""

    spec_path = tmp_path / "spec.json"
    child, progress = tmp_path / "child.json", tmp_path / "progress.json"
    child.write_bytes(b"child-sentinel")
    progress.write_bytes(b"progress-sentinel")
    spec_path.write_text(json.dumps({
        "attempt_id": "direct", "preset_seeds": [], "max_seeds": [],
        "worker_protocol": {
            "capability_sha256": "0" * 64, "supervisor_pid": os.getpid(),
        },
    }))
    command = (
        sys.executable, str(HERE / "scan_legal_action_envelope.py"), "--worker",
        "--spec", str(spec_path), "--expected-spec-sha256",
        contract.sha256_file(spec_path), "--expected-manifest-sha256", "0" * 64,
        "--child-result", str(child), "--progress", str(progress),
        "--supervisor-fd", "-1",
    )
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert completed.returncode != 0
    assert "rejected before output" in completed.stderr
    assert child.read_bytes() == b"child-sentinel"
    assert progress.read_bytes() == b"progress-sentinel"


def test_direct_worker_cannot_overwrite_any_protected_target(tmp_path: Path) -> None:
    """Leave scanner, protected source, corpus, and Git bytes unchanged."""

    spec_path = tmp_path / "direct-spec.json"
    spec_path.write_text(json.dumps({
        "attempt_id": "direct", "preset_seeds": [], "max_seeds": [],
        "worker_protocol": {
            "capability_sha256": "0" * 64, "supervisor_pid": os.getpid(),
        },
    }))
    protected = (
        HERE / "scan_legal_action_envelope.py",
        contract.REPO / "src/obl/obl_train/conventions/h_group/profiler/preset.py",
        contract.PRESET_CORPUS,
        contract.REPO / ".git/HEAD",
    )
    for target in protected:
        before = target.read_bytes()
        for child, progress in (
            (target, tmp_path / "progress.json"),
            (tmp_path / "child.json", target),
        ):
            command = (
                sys.executable, str(HERE / "scan_legal_action_envelope.py"),
                "--worker", "--spec", str(spec_path),
                "--expected-spec-sha256", contract.sha256_file(spec_path),
                "--expected-manifest-sha256", "0" * 64,
                "--child-result", str(child), "--progress", str(progress),
                "--supervisor-fd", "-1",
            )
            completed = subprocess.run(command, check=False, capture_output=True)
            assert completed.returncode != 0
            assert target.read_bytes() == before


def test_worker_paths_require_signed_temp_child_and_distinct_progress(tmp_path: Path) -> None:
    """Accept only fresh child and progress paths in the signed temp root."""

    temporary = tmp_path / "hsm-legal-envelope-test"
    temporary.mkdir()
    spec_path = temporary / "spec.json"
    spec_path.write_text("{}")
    child = temporary / "child.json"
    progress = temporary / "progress.json"
    spec = _worker_spec(temporary, spec_path, child, progress)
    observed = guard.validate_worker_paths(
        contract, spec_path, child, progress, spec, [contract.PRESET_CORPUS]
    )
    assert observed == (child.resolve(), progress.resolve())
    child.write_bytes(b"private-child-sentinel")
    with pytest.raises(FileExistsError, match="fresh"):
        guard.validate_worker_paths(
            contract, spec_path, child, progress, spec, [contract.PRESET_CORPUS]
        )
    assert child.read_bytes() == b"private-child-sentinel"
    child.unlink()
    forged = _worker_spec(temporary, spec_path, contract.REPO / "src/bad.json", progress)
    with pytest.raises(ValueError):
        guard.validate_worker_paths(
            contract, spec_path, contract.REPO / "src/bad.json", progress,
            forged, [contract.PRESET_CORPUS],
        )
    duplicate = _worker_spec(temporary, spec_path, child, child)
    with pytest.raises(ValueError, match="distinct"):
        guard.validate_worker_paths(
            contract, spec_path, child, child, duplicate, [contract.PRESET_CORPUS]
        )
    external = tmp_path / "external-progress.json"
    outside = _worker_spec(temporary, spec_path, child, external)
    with pytest.raises(ValueError, match="outside"):
        guard.validate_worker_paths(
            contract, spec_path, child, external, outside, [contract.PRESET_CORPUS]
        )


@pytest.mark.parametrize("name", ("result.json", "result.json.progress.json"))
def test_atomic_publication_never_replaces_a_post_quarantine_sentinel(
    tmp_path: Path, name: str,
) -> None:
    """Refuse to clobber either public target after stale quarantine."""

    target = tmp_path / name
    assert contract.quarantine_existing_many((target,), "attempt") == []
    target.write_bytes(b"external-sentinel")
    with pytest.raises(FileExistsError):
        contract.atomic_create_json(target, {"status": "failed"})
    assert target.read_bytes() == b"external-sentinel"


def _signed_direct_spec(temporary: Path, capability: bytes) -> tuple[Path, Path, Path]:
    """Create one internally consistent but self-issued private worker request."""

    spec_path = temporary / "spec.json"
    child, progress = temporary / "child.json", temporary / "progress.json"
    corpus_path = scanner.contract.PRESET_CORPUS.resolve()
    spec = {
        "attempt_id": "direct", "preset_seeds": [0], "max_seeds": [],
        "preset_corpus": str(corpus_path), "max_corpus": "/unused/max.json",
        "corpus_inputs": {"preset": {
            "path": str(corpus_path), "label": scanner.contract.path_label(corpus_path),
            "sha256": scanner.contract.sha256_file(corpus_path),
            "size_bytes": corpus_path.stat().st_size,
        }},
        "requested_games": [{"kind": "preset", "seed": 0}],
        "inspect_boundaries": [0], "mcvp_enabled": False,
        "worker_protocol": {
            "supervisor_pid": os.getppid(),
            "capability_sha256": scanner.contract.sha256_bytes(capability),
            "temporary_root": str(temporary.resolve()),
            "spec_path": str(spec_path.resolve()),
            "child_result": str(child.resolve()), "progress": str(progress.resolve()),
        },
    }
    scanner.contract.atomic_create_json(spec_path, spec)
    return spec_path, child, progress


def test_self_issued_capability_cannot_clobber_external_progress_on_manifest_failure(
    tmp_path: Path,
) -> None:
    """Confine a forged-parent manifest failure to its fresh private directory."""

    temporary = tmp_path / "hsm-legal-envelope-direct"
    temporary.mkdir()
    external = tmp_path / "allowed-external-progress.json"
    external.write_bytes(b"external-sentinel")
    capability = b"self-issued-capability"
    spec_path, child, progress = _signed_direct_spec(temporary, capability)
    read_descriptor, write_descriptor = os.pipe()
    os.write(write_descriptor, capability)
    os.close(write_descriptor)
    status = scanner._run_worker(
        spec_path, scanner.contract.sha256_file(spec_path), "0" * 64,
        child, progress, read_descriptor,
    )
    assert status == 1 and child.is_file() and progress.is_file()
    assert external.read_bytes() == b"external-sentinel"


def test_quarantine_many_rolls_back_partial_move(tmp_path: Path, monkeypatch) -> None:
    """A later quarantine failure must restore every earlier source."""

    first, second = tmp_path / "first.json", tmp_path / "second.json"
    first.write_text("first")
    second.write_text("second")
    real_replace = contract.os.replace

    def replace(source, target):
        if Path(source) == second and ".stale-attempt" in str(target):
            raise OSError("injected second move failure")
        return real_replace(source, target)

    monkeypatch.setattr(contract.os, "replace", replace)
    with pytest.raises(OSError, match="injected"):
        contract.quarantine_existing_many((first, second), "attempt")
    assert first.read_text() == "first" and second.read_text() == "second"
    assert not (tmp_path / "first.json.stale-attempt").exists()


def test_module_owner_rejects_shadow_and_resolution_inputs_are_bound(tmp_path: Path) -> None:
    """Bind owner labels/hashes and all Python resolution-control channels."""

    owner = tmp_path / "owner.py"
    shadow = tmp_path / "shadow.py"
    owner.write_text("OWNER = True\n")
    shadow.write_text("OWNER = False\n")
    label = contract.path_label(owner)
    manifest = {
        "executable_files": {
            label: {"sha256": contract.sha256_file(owner)}
        }
    }
    record = guard._module_record(
        contract, "synthetic.owner", SimpleNamespace(__file__=str(owner)), manifest
    )
    assert record["label"] == label
    with pytest.raises(ImportError, match="not manifested"):
        guard._module_record(
            contract, "synthetic.owner", SimpleNamespace(__file__=str(shadow)), manifest
        )
    resolution = contract.python_resolution_coordinate()
    assert list(resolution) == [
        "sys_path", "meta_path", "site_roots", "site_enable_user_site",
        "python_no_user_site_flag", "customization_modules", "resolution_files",
    ]


def _assert_shadow_package_rejected(
    tmp_path: Path, package: str, real_owner: Path
) -> None:
    """Resolve one shadow in a disposable pure subprocess and require rejection."""

    shadow_root = tmp_path / f"shadow-{package}"
    package_root = shadow_root / package
    package_root.mkdir(parents=True)
    (package_root / "__init__.py").write_text("SHADOW = True\n")
    script = """
import importlib, importlib.util, pathlib, sys
here, shadow, package, real_owner = map(pathlib.Path, sys.argv[1:])
def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, here / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
contract = load('scanner_contract.py', 'shadow_contract')
guard = load('scanner_guard.py', 'shadow_guard')
sys.path.insert(0, str(shadow))
importlib.import_module(str(package))
label = contract.path_label(real_owner)
manifest = {
    'expected_module_owners': {str(package): label},
    'executable_files': {label: {'sha256': contract.sha256_file(real_owner)}},
}
try:
    guard.imported_module_owners(contract, manifest)
except ImportError:
    raise SystemExit(0)
raise SystemExit(9)
"""
    completed = subprocess.run(
        (
            sys.executable, "-c", script, str(HERE), str(shadow_root), package,
            str(real_owner),
        ),
        check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_shadow_llm_hanabi_and_jaxmarl_packages_are_rejected(tmp_path: Path) -> None:
    """Reject earlier-path shadows despite real repository/distribution hashes."""

    _assert_shadow_package_rejected(
        tmp_path, "llm_hanabi", contract.REPO / "src/llm_hanabi/__init__.py"
    )
    jaxmarl_root, _, _ = contract.jaxmarl_inventory()
    _assert_shadow_package_rejected(
        tmp_path, "jaxmarl", jaxmarl_root / "__init__.py"
    )


def test_resolution_coordinate_records_pth_and_customization(tmp_path: Path, monkeypatch) -> None:
    """Expose path-order, .pth, and customization changes to the manifest digest."""

    pth = tmp_path / "editable-shadow.pth"
    customization = tmp_path / "sitecustomize.py"
    pth.write_text("/shadow/package/root\n")
    customization.write_text("SHADOW = True\n")
    monkeypatch.setattr(contract, "_site_roots", lambda: (tmp_path,))
    monkeypatch.setitem(
        sys.modules, "sitecustomize", SimpleNamespace(__file__=str(customization))
    )
    monkeypatch.setattr(sys, "path", ["/first", "/second"])
    resolution = contract.python_resolution_coordinate()
    assert resolution["sys_path"] == ["/first", "/second"]
    assert resolution["customization_modules"]["sitecustomize"]["loaded"]
    expected = {
        contract.path_label(pth): contract.sha256_file(pth),
        contract.path_label(customization): contract.sha256_file(customization),
    }
    assert {
        record["path"]: record["sha256"]
        for record in resolution["resolution_files"]
    } == expected


class _FirstFinder:
    """Synthetic original finder used only by pure guard tests."""

    def find_spec(self, fullname, path=None, target=None):
        """Return no import while giving the synthetic type a real code owner."""

        return None


class _SecondFinder:
    """Synthetic original finder used only by pure guard tests."""

    def find_spec(self, fullname, path=None, target=None):
        """Return no import while giving the synthetic type a real code owner."""

        return None


class _RuntimeFinder:
    """Synthetic source-grounded runtime addition used by pure guard tests."""

    def find_spec(self, fullname, path=None, target=None):
        """Return no import while giving the runtime type a real code owner."""

        return None


def _pseudo_find_spec(self, fullname, path=None, target=None):
    """Provide an exported file-backed method for pseudo-owner negatives."""

    return None


class _PseudoFilenameFinder:
    """Finder whose method is replaced by a compiled pseudo-source negative."""

    find_spec = _pseudo_find_spec


def _finder_record(finder: object) -> dict[str, object]:
    """Authenticate one test-defined finder through the production recorder."""

    return contract.manifest_stability.finder_coordinate(
        finder, contract.path_label, contract.sha256_file
    )


def _resolution(
    meta_path: list[dict[str, object]], sys_path: list[str] | None = None,
) -> dict[str, object]:
    """Return a complete synthetic Python-resolution coordinate."""

    return {
        "sys_path": ["/venv"] if sys_path is None else sys_path,
        "meta_path": meta_path,
        "site_roots": ["/venv/site-packages"],
        "site_enable_user_site": False, "python_no_user_site_flag": 1,
        "customization_modules": {
            "sitecustomize": {"loaded": False, "path": None},
            "usercustomize": {"loaded": False, "path": None},
        },
        "resolution_files": [],
    }


def _manifest(
    meta_path: list[dict[str, object]],
    role: str,
    sys_path: list[str] | None = None,
) -> dict[str, object]:
    """Build a minimal self-authenticating manifest for pure guard tests."""

    coordinate = {
        "executable_files": {}, "git": {"commit": "synthetic"},
        "host": {"python": "synthetic"}, "jaxmarl": {"version": "synthetic"},
        "python_resolution": _resolution(meta_path, sys_path),
        "expected_module_owners": {}, "corpus_labels": [],
    }
    return {
        **coordinate, "files": {}, "narrative_files": {}, "role": role,
        "invocation": ["scanner", "--worker"], "observed_unix_ns": 1,
        "coordinate_sha256": contract.manifest_stability._canonical_digest(coordinate),
    }


def _guard_fixture(
    monkeypatch,
    post_finders: list[object],
    mutated_resolution_field: str | None = None,
):
    """Capture one sealed baseline and arrange a later runtime observation."""

    first, second = _FirstFinder(), _SecondFinder()
    pre_records = [_finder_record(first), _finder_record(second)]
    baseline = _manifest(pre_records, "worker_pre_import")
    after = [
        first if item == "first" else second if item == "second" else item
        for item in post_finders
    ]
    post_records = [_finder_record(finder) for finder in after]
    observed = _manifest(post_records, "worker_post_scan")
    if mutated_resolution_field is not None:
        observed["python_resolution"][mutated_resolution_field] = "mutated"
        coordinate = {
            name: observed[name]
            for name in contract.manifest_stability.COORDINATE_FIELDS
        }
        observed["coordinate_sha256"] = (
            contract.manifest_stability._canonical_digest(coordinate)
        )
    queued = iter((baseline, observed))
    monkeypatch.setattr(contract, "build_manifest", lambda *args, **kwargs: next(queued))
    monkeypatch.setattr(contract.sys, "meta_path", [first, second])
    captured, finish = contract.prepare_worker_manifest(
        (), invocation=("scanner", "--worker"),
        expected_coordinate_sha256=baseline["coordinate_sha256"],
    )
    contract.sys.meta_path[:] = after
    return captured, finish, post_records


def test_post_runtime_guard_accepts_source_grounded_finder_growth(monkeypatch) -> None:
    """Normalize legitimate additions while recording their exact raw sequence."""

    added = _RuntimeFinder()
    baseline, finish, records = _guard_fixture(
        monkeypatch, ["first", added, "second"]
    )
    post = finish()
    observation = post[contract.manifest_stability.POST_RESOLUTION_FIELD]
    assert post["coordinate_sha256"] == baseline["coordinate_sha256"]
    assert post["python_resolution"]["meta_path"] == baseline["python_resolution"]["meta_path"]
    assert observation["meta_path"] == records
    assert records[1]["source"]["path"] == str(Path(__file__).resolve())
    assert records[1]["source"]["sha256"] == contract.sha256_file(Path(__file__))
    contract.manifest_stability.validate_post_runtime_pair(
        baseline, post, contract.path_label, contract.sha256_file
    )


def _pytest_rewriting_hook() -> object:
    """Return the single real pytest assertion-rewriting meta-path finder."""

    matches = [
        finder for finder in sys.meta_path
        if type(finder).__module__ == "_pytest.assertion.rewrite"
        and type(finder).__qualname__ == "AssertionRewritingHook"
    ]
    assert len(matches) == 1
    return matches[0]


def test_finder_recorder_accepts_real_pytest_frozen_method_owner() -> None:
    """Record pytest's exact borrowed frozen PathFinder method source."""

    record = _finder_record(_pytest_rewriting_hook())
    source = record["source"]
    provider = Path(sys.modules[record["module"]].__file__).resolve()
    assert source["path"] == str(provider)
    assert source["sha256"] == contract.sha256_file(provider)
    owners = source["interpreter_code"]
    assert len(owners) == 1
    assert owners[0]["kind"] == "frozen"
    assert owners[0]["filename"] == "<frozen importlib._bootstrap_external>"
    assert owners[0]["module"] == "_frozen_importlib_external"
    assert owners[0]["qualname"] == "PathFinder.find_spec"
    contract.manifest_stability._validate_finder_record(
        record, contract.path_label, contract.sha256_file
    )


@pytest.mark.parametrize(
    "filename",
    ("<generated finder>", "<frozen importlib._bootstrap_external>"),
)
def test_finder_recorder_rejects_forged_pseudo_filename(
    monkeypatch, filename: str,
) -> None:
    """Reject arbitrary and exact-looking pseudo filenames from file code."""

    namespace: dict[str, object] = {}
    source = "def find_spec(self, fullname, path=None, target=None):\n    return None\n"
    exec(compile(source, filename, "exec"), namespace)
    forged = namespace["find_spec"]
    forged.__module__ = __name__
    forged.__qualname__ = "_pseudo_find_spec"
    monkeypatch.setattr(sys.modules[__name__], "_pseudo_find_spec", forged)
    monkeypatch.setattr(_PseudoFilenameFinder, "find_spec", forged)
    with pytest.raises(ValueError, match="interpreter code"):
        _finder_record(_PseudoFilenameFinder())


def test_finder_recorder_rejects_extra_file_backed_method_owner(
    monkeypatch, tmp_path: Path,
) -> None:
    """Reject a provider method whose code claims a second filesystem owner."""

    forged_owner = tmp_path / "forged_finder.py"
    forged_owner.write_text("# forged code owner\n")
    namespace: dict[str, object] = {}
    source = "def find_spec(self, fullname, path=None, target=None):\n    return None\n"
    exec(compile(source, str(forged_owner), "exec"), namespace)
    forged = namespace["find_spec"]
    forged.__module__ = __name__
    forged.__qualname__ = "_pseudo_find_spec"
    monkeypatch.setattr(sys.modules[__name__], "_pseudo_find_spec", forged)
    monkeypatch.setattr(_PseudoFilenameFinder, "find_spec", forged)
    with pytest.raises(ValueError, match="not owned by provider source"):
        _finder_record(_PseudoFilenameFinder())


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("filename", "<frozen importlib._bootstrap>"),
        ("module", "_frozen_importlib"),
        ("qualname", "PathFinder.missing"),
        ("loader_qualname", "BuiltinImporter"),
    ),
)
def test_controller_rejects_mutated_interpreter_code_source(
    field: str, value: str,
) -> None:
    """Re-resolve every serialized frozen method-owner field exactly."""

    record = _finder_record(_pytest_rewriting_hook())
    mutated = json.loads(json.dumps(record))
    mutated["source"]["interpreter_code"][0][field] = value
    with pytest.raises(ValueError, match="interpreter code"):
        contract.manifest_stability._validate_finder_record(
            mutated, contract.path_label, contract.sha256_file
        )


def test_finder_recorder_rejects_claimed_module_alias() -> None:
    """Require the provider module's exported qualname to be the exact live type."""

    alias = type(
        "_RuntimeFinder",
        (),
        {"__module__": __name__, "find_spec": lambda self, *args: None},
    )()
    with pytest.raises(ValueError, match="exported provider type"):
        _finder_record(alias)


def _unloaded_finder_record(tmp_path: Path) -> tuple[Path, dict, list[str]]:
    """Create one source-grounded record for controller-only resolution."""

    module = "scanner_static_runtime_finder"
    provider = tmp_path / f"{module}.py"
    provider.write_text(
        "class RuntimeFinder:\n    def find_spec(self):\n        return None\n"
    )
    record = {
        "module": module, "qualname": "RuntimeFinder",
        "source": {
            "kind": "file", "path": str(provider.resolve()),
            "label": contract.path_label(provider),
            "sha256": contract.sha256_file(provider),
            "loader_module": "_frozen_importlib_external",
            "loader_qualname": "SourceFileLoader",
            "interpreter_code": [],
        },
    }
    assert module not in sys.modules
    return provider, record, [str(tmp_path.resolve())]


def test_controller_rejects_unbound_frozen_finder_record() -> None:
    """Do not accept name-only frozen additions with no live provider type."""

    record = {
        "module": "_scanner_unloaded_forged_frozen_provider",
        "qualname": "ForgedFinder",
        "source": {
            "kind": "frozen", "path": None, "label": None, "sha256": None,
            "loader_module": "_frozen_importlib",
            "loader_qualname": "FrozenImporter", "interpreter_code": [],
        },
    }
    with pytest.raises(ValueError, match="not file-grounded"):
        contract.manifest_stability._validate_finder_record(
            record, contract.path_label, contract.sha256_file, ["/venv"]
        )


@pytest.mark.parametrize(
    ("target", "value"),
    (
        ("module", "forged_runtime_finder"),
        ("qualname", "MissingFinder"),
        ("loader_qualname", "SourcelessFileLoader"),
    ),
)
def test_controller_rejects_unloaded_finder_identity_mutation(
    tmp_path: Path, target: str, value: str,
) -> None:
    """Bind unloaded finder names and loader to exact importable source."""

    _, record, resolution_path = _unloaded_finder_record(tmp_path)
    contract.manifest_stability._validate_finder_record(
        record, contract.path_label, contract.sha256_file, resolution_path
    )
    mutated = json.loads(json.dumps(record))
    destination = mutated["source"] if target == "loader_qualname" else mutated
    destination[target] = value
    with pytest.raises(ValueError, match="module path|source-defined|source loader"):
        contract.manifest_stability._validate_finder_record(
            mutated, contract.path_label, contract.sha256_file, resolution_path
        )


def test_controller_rehashes_added_finder_provider_bytes(tmp_path: Path) -> None:
    """Reject an observed runtime provider whose source changes before relay."""

    provider, added_record, resolution_path = _unloaded_finder_record(tmp_path)
    baseline_record = _finder_record(_FirstFinder())
    baseline = _manifest(
        [baseline_record], "worker_pre_import", resolution_path
    )
    observed = _manifest(
        [baseline_record, added_record], "worker_post_scan", resolution_path
    )
    post = contract.manifest_stability._normalize_post_manifest(baseline, observed)
    contract.manifest_stability.validate_post_runtime_pair(
        baseline, post, contract.path_label, contract.sha256_file
    )
    provider.write_text("class RuntimeFinder:\n    SOURCE = 'changed'\n")
    with pytest.raises(ValueError, match="provider bytes changed"):
        contract.manifest_stability.validate_post_runtime_pair(
            baseline, post, contract.path_label, contract.sha256_file
        )


@pytest.mark.parametrize(
    "field",
    (
        "sys_path", "site_roots", "site_enable_user_site",
        "python_no_user_site_flag", "customization_modules", "resolution_files",
    ),
)
def test_post_runtime_guard_rejects_every_stable_resolution_mutation(
    monkeypatch, field: str,
) -> None:
    """Fail closed when any non-meta-path resolution input changes."""

    _, finish, _ = _guard_fixture(
        monkeypatch, ["first", "second"], mutated_resolution_field=field
    )
    with pytest.raises(ValueError, match="stable Python-resolution field"):
        finish()


@pytest.mark.parametrize(
    "order",
    (("second",), ("second", "first"), ("second", "first", "second")),
)
def test_post_runtime_guard_rejects_removed_or_reordered_pre_finders(
    monkeypatch, order: tuple[str, ...],
) -> None:
    """Retain every captured finder object in its exact relative order."""

    _, finish, _ = _guard_fixture(monkeypatch, list(order))
    with pytest.raises(ValueError, match="identity count|removed or reordered"):
        finish()


def test_post_runtime_guard_rejects_caller_baseline_substitution(monkeypatch) -> None:
    """Do not let a caller replace the privately sealed pre-import baseline."""

    baseline, finish, _ = _guard_fixture(monkeypatch, ["first", "second"])
    baseline["python_resolution"]["sys_path"] = ["/caller/substitution"]
    with pytest.raises(ValueError, match="modified by caller"):
        finish()

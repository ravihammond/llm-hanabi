"""Pure post-runtime manifest stability and meta-path provenance helpers."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from typing import Callable, Mapping, Sequence


COORDINATE_FIELDS = (
    "executable_files",
    "git",
    "host",
    "jaxmarl",
    "python_resolution",
    "expected_module_owners",
    "corpus_labels",
)
RESOLUTION_FIELDS = (
    "sys_path",
    "meta_path",
    "site_roots",
    "site_enable_user_site",
    "python_no_user_site_flag",
    "customization_modules",
    "resolution_files",
)
POST_RESOLUTION_FIELD = "post_import_resolution_observation"


def _canonical_digest(value: object) -> str:
    """Digest one JSON-native value in the scanner's canonical encoding."""

    rendered = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode()).hexdigest()


def _coordinate(manifest: Mapping) -> dict[str, object]:
    """Return and authenticate one manifest's hashed coordinate."""

    try:
        coordinate = {field: manifest[field] for field in COORDINATE_FIELDS}
    except (KeyError, TypeError) as error:
        raise ValueError("manifest coordinate fields are incomplete") from error
    if manifest.get("coordinate_sha256") != _canonical_digest(coordinate):
        raise ValueError("manifest coordinate digest is inconsistent")
    return coordinate


def _resolve_type(module_name: str, qualname: str) -> type:
    """Resolve one exported type without importing or accepting local aliases."""

    module = sys.modules.get(module_name)
    if module is None or "<locals>" in qualname.split("."):
        raise ValueError(f"meta-path provider type is not import-resolvable: {module_name}")
    value = module
    for component in qualname.split("."):
        value = getattr(value, component, None)
        if value is None:
            raise ValueError(f"meta-path provider type is not exported: {module_name}.{qualname}")
    if not isinstance(value, type):
        raise ValueError(f"meta-path provider export is not a type: {module_name}.{qualname}")
    return value


def _loader_identity(module: object, spec: object) -> tuple[str, str]:
    """Authenticate the module/spec loader object and its exported live type."""

    loader = getattr(spec, "loader", None)
    if loader is None or getattr(module, "__loader__", None) is not loader:
        raise ValueError("meta-path provider module/spec loaders differ")
    loader_type = loader if isinstance(loader, type) else type(loader)
    module_name, qualname = loader_type.__module__, loader_type.__qualname__
    if _resolve_type(module_name, qualname) is not loader_type:
        raise ValueError("meta-path provider loader type is not its exported live type")
    return module_name, qualname


def _callable_code(value: object) -> object | None:
    """Return a descriptor or bound callable's code object when present."""

    if isinstance(value, (classmethod, staticmethod)):
        value = value.__func__
    code = getattr(value, "__code__", None)
    if code is None:
        code = getattr(getattr(value, "__func__", None), "__code__", None)
    return code


def _resolve_callable_code(module_name: str, qualname: str) -> object:
    """Resolve one exact exported callable code object without importing."""

    module = sys.modules.get(module_name)
    if module is None or "<locals>" in qualname.split("."):
        raise ValueError("meta-path finder interpreter code is not import-resolvable")
    value = module
    for component in qualname.split("."):
        value = getattr(value, component, None)
        if value is None:
            raise ValueError("meta-path finder interpreter code is not exported")
    code = _callable_code(value)
    if code is None:
        raise ValueError("meta-path finder interpreter code export has no code object")
    return code


def _interpreter_filename_kind(filename: object) -> str:
    """Recognize only an exact module-shaped interpreter pseudo filename."""

    if not isinstance(filename, str):
        raise ValueError("meta-path finder interpreter code filename is malformed")
    for kind in ("built-in", "frozen"):
        prefix = f"<{kind} "
        if filename.startswith(prefix) and filename.endswith(">"):
            claimed_module = filename[len(prefix):-1]
            if claimed_module and all(
                component.isidentifier() for component in claimed_module.split(".")
            ):
                return kind
    raise ValueError("meta-path finder interpreter code filename is not exact")


def _live_interpreter_code_record(
    module_name: str, qualname: str,
) -> tuple[dict[str, str], object]:
    """Resolve and authenticate one live built-in/frozen callable owner."""

    code = _resolve_callable_code(module_name, qualname)
    filename = getattr(code, "co_filename", None)
    kind = _interpreter_filename_kind(filename)
    module = sys.modules[module_name]
    spec = getattr(module, "__spec__", None)
    if (
        spec is None
        or getattr(spec, "name", None) != module_name
        or getattr(spec, "origin", None) != kind
    ):
        raise ValueError("meta-path finder interpreter code module origin differs")
    loader_module, loader_qualname = _loader_identity(module, spec)
    return {
        "kind": kind, "filename": filename, "module": module_name,
        "qualname": qualname, "loader_module": loader_module,
        "loader_qualname": loader_qualname,
    }, code


def _interpreter_code_record(candidate: object, code: object) -> dict[str, str]:
    """Ground one pseudo-filename method to its exact live interpreter code."""

    module_name = getattr(candidate, "__module__", None)
    qualname = getattr(candidate, "__qualname__", None)
    if not isinstance(module_name, str) or not isinstance(qualname, str):
        raise ValueError("meta-path finder interpreter code identity is malformed")
    record, live_code = _live_interpreter_code_record(module_name, qualname)
    if live_code is not code:
        raise ValueError("meta-path finder interpreter code differs from live export")
    return record


def _code_owners(finder_type: type) -> tuple[set[Path], list[dict[str, str]]]:
    """Return exact file and interpreter owners of code-bearing methods."""

    paths: set[Path] = set()
    interpreter_code: list[dict[str, str]] = []
    for member in finder_type.__dict__.values():
        candidates = (
            (member.fget, member.fset, member.fdel)
            if isinstance(member, property)
            else (member,)
        )
        for candidate in candidates:
            if isinstance(candidate, (classmethod, staticmethod)):
                candidate = candidate.__func__
            code = _callable_code(candidate)
            if code is None:
                continue
            filename = getattr(code, "co_filename", None)
            if not isinstance(filename, str) or not filename:
                raise ValueError("meta-path finder method code filename is malformed")
            if "<" in filename or ">" in filename:
                record = _interpreter_code_record(candidate, code)
                if record not in interpreter_code:
                    interpreter_code.append(record)
            else:
                paths.add(Path(filename).resolve(strict=False))
    interpreter_code.sort(key=_canonical_digest)
    return paths, interpreter_code


def _finder_source(
    module_name: str,
    finder_type: type,
    path_label: Callable,
    sha256_file: Callable,
) -> dict:
    """Ground a finder provider to its exact module/spec/loader and bytes."""

    module = sys.modules[module_name]
    spec = getattr(module, "__spec__", None)
    if spec is None or getattr(spec, "name", None) != module_name:
        raise ValueError("meta-path provider module spec is absent or misnamed")
    loader_module, loader_qualname = _loader_identity(module, spec)
    origin = getattr(spec, "origin", None)
    code_paths, interpreter_code = _code_owners(finder_type)
    common = {
        "loader_module": loader_module,
        "loader_qualname": loader_qualname,
        "interpreter_code": interpreter_code,
    }
    if origin in {"built-in", "frozen"}:
        if code_paths:
            raise ValueError("interpreter meta-path finder has file-backed methods")
        return {
            "kind": origin, "path": None, "label": None, "sha256": None,
            **common,
        }
    owner = getattr(module, "__file__", None)
    if not owner or not origin:
        raise ValueError(f"meta-path finder provider has no file source: {module_name}")
    path = Path(owner).resolve(strict=True)
    origin_path = Path(origin).resolve(strict=True)
    if not path.is_file() or path != origin_path:
        raise ValueError("meta-path provider module file and spec origin differ")
    if code_paths - {path}:
        raise ValueError("meta-path finder methods are not owned by provider source")
    if path.suffix in {".py", ".pyc"} and not code_paths:
        raise ValueError("Python meta-path finder has no provider-owned method code")
    return {
        "kind": "file", "path": str(path), "label": path_label(path),
        "sha256": sha256_file(path), **common,
    }


def finder_coordinate(finder: object, path_label: Callable, sha256_file: Callable) -> dict:
    """Describe one finder type and its exact defining-module provenance."""

    finder_type = finder if isinstance(finder, type) else type(finder)
    module = finder_type.__module__
    qualname = finder_type.__qualname__
    if not isinstance(module, str) or not module:
        raise ValueError("meta-path finder module is malformed")
    if not isinstance(qualname, str) or not qualname:
        raise ValueError("meta-path finder qualname is malformed")
    if _resolve_type(module, qualname) is not finder_type:
        raise ValueError("meta-path finder type differs from its exported provider type")
    return {
        "module": module,
        "qualname": qualname,
        "source": _finder_source(module, finder_type, path_label, sha256_file),
    }


def meta_path_coordinate(path_label: Callable, sha256_file: Callable) -> list[dict]:
    """Record every live meta-path finder with source-grounded ownership."""

    return [finder_coordinate(finder, path_label, sha256_file) for finder in sys.meta_path]


def _require_identity_extension(before: Sequence[object], after: Sequence[object]) -> None:
    """Require every original finder object to survive in its original order."""

    positions = []
    for original in before:
        matches = [index for index, finder in enumerate(after) if finder is original]
        if len(matches) != 1:
            raise ValueError("pre-import meta-path finder identity count changed")
        positions.append(matches[0])
    if positions != sorted(positions) or len(set(positions)) != len(positions):
        raise ValueError("pre-import meta-path finders were removed or reordered")


def _is_ordered_subsequence(before: Sequence[object], after: Sequence[object]) -> bool:
    """Return whether serialized pre-import finders survive in stable order."""

    positions = []
    for original in before:
        matches = [index for index, finder in enumerate(after) if finder == original]
        if len(matches) != 1:
            return False
        positions.append(matches[0])
    return positions == sorted(positions) and len(set(positions)) == len(positions)


def _validate_interpreter_code_record(record: object) -> None:
    """Re-resolve one serialized built-in/frozen callable owner exactly."""

    fields = {
        "kind", "filename", "module", "qualname",
        "loader_module", "loader_qualname",
    }
    if not isinstance(record, dict) or set(record) != fields:
        raise ValueError("meta-path finder interpreter code record is malformed")
    if not all(isinstance(record[field], str) and record[field] for field in fields):
        raise ValueError("meta-path finder interpreter code identity is malformed")
    expected, _ = _live_interpreter_code_record(
        record["module"], record["qualname"]
    )
    if record != expected:
        raise ValueError("meta-path finder interpreter code record differs")


def _module_source_candidates(module_name: str, sys_path: object) -> set[Path]:
    """Resolve the only ordinary source paths one module name may own."""

    components = module_name.split(".")
    if (
        not isinstance(sys_path, list)
        or not components
        or not all(component.isidentifier() for component in components)
    ):
        raise ValueError("unloaded meta-path finder module resolution is malformed")
    candidates = set()
    for entry in sys_path:
        if not isinstance(entry, str):
            raise ValueError("unloaded meta-path finder sys.path is malformed")
        root = Path(entry or ".").resolve(strict=False)
        module_path = root.joinpath(*components)
        candidates.add(module_path.with_suffix(".py").resolve(strict=False))
        candidates.add((module_path / "__init__.py").resolve(strict=False))
    return candidates


def _require_source_class(path: Path, qualname: str) -> None:
    """Require rehashed Python bytes to define the claimed class exactly."""

    components = qualname.split(".")
    if (
        not components
        or "<locals>" in components
        or not all(component.isidentifier() for component in components)
    ):
        raise ValueError("unloaded meta-path finder qualname is malformed")
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except (OSError, SyntaxError, UnicodeError) as error:
        raise ValueError("unloaded meta-path finder source is not parseable") from error
    body = tree.body
    for component in components:
        matches = [
            node for node in body
            if isinstance(node, ast.ClassDef) and node.name == component
        ]
        if len(matches) != 1:
            raise ValueError("unloaded meta-path finder class is not source-defined")
        body = matches[0].body
    methods = {
        node.name for node in body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if not methods.intersection({"find_spec", "find_module"}):
        raise ValueError("unloaded meta-path finder class has no finder method")


def _validate_unloaded_file_finder(
    record: Mapping, source: Mapping, sys_path: object,
) -> None:
    """Bind one unloaded finder identity to rehashed importable source bytes."""

    if source["kind"] != "file":
        raise ValueError("unloaded meta-path finder is not file-grounded")
    if source["interpreter_code"]:
        raise ValueError("unloaded meta-path finder has unbound interpreter code")
    path = Path(source["path"]).resolve(strict=True)
    if path.suffix != ".py":
        raise ValueError("unloaded meta-path finder is not Python source")
    if path not in _module_source_candidates(record["module"], sys_path):
        raise ValueError("unloaded meta-path finder module path differs")
    loader = (source["loader_module"], source["loader_qualname"])
    if loader != ("_frozen_importlib_external", "SourceFileLoader"):
        raise ValueError("unloaded meta-path finder source loader differs")
    _resolve_type(*loader)
    _require_source_class(path, record["qualname"])


def _validate_serialized_finder_owner(
    record: Mapping,
    source: Mapping,
    sys_path: object,
    path_label: Callable,
    sha256_file: Callable,
) -> None:
    """Bind a serialized finder to its live type or exact unloaded source."""

    if sys.modules.get(record["module"]) is None:
        _validate_unloaded_file_finder(record, source, sys_path)
        return
    finder_type = _resolve_type(record["module"], record["qualname"])
    expected = {
        "module": record["module"],
        "qualname": record["qualname"],
        "source": _finder_source(
            record["module"], finder_type, path_label, sha256_file
        ),
    }
    if record != expected:
        raise ValueError("serialized meta-path finder differs from its live owner")


def _validate_finder_record(
    record: object,
    path_label: Callable | None = None,
    sha256_file: Callable | None = None,
    sys_path: object = None,
) -> None:
    """Require one file-grounded or interpreter-grounded finder descriptor."""

    if not isinstance(record, dict) or set(record) != {"module", "qualname", "source"}:
        raise ValueError("meta-path finder record is malformed")
    if not all(isinstance(record[field], str) and record[field] for field in ("module", "qualname")):
        raise ValueError("meta-path finder identity is malformed")
    source = record["source"]
    source_fields = {
        "kind", "path", "label", "sha256", "loader_module", "loader_qualname",
        "interpreter_code",
    }
    if not isinstance(source, dict) or set(source) != source_fields:
        raise ValueError("meta-path finder source is malformed")
    if not all(
        isinstance(source[field], str) and source[field]
        for field in ("loader_module", "loader_qualname")
    ):
        raise ValueError("meta-path finder loader identity is malformed")
    interpreter_code = source["interpreter_code"]
    if not isinstance(interpreter_code, list):
        raise ValueError("meta-path finder interpreter code is not a list")
    for code_record in interpreter_code:
        _validate_interpreter_code_record(code_record)
    digests = [_canonical_digest(code_record) for code_record in interpreter_code]
    if digests != sorted(set(digests)):
        raise ValueError("meta-path finder interpreter code is not canonical")
    kind = source["kind"]
    file_source = (
        kind == "file"
        and isinstance(source["path"], str)
        and bool(source["path"])
        and isinstance(source["label"], str)
        and bool(source["label"])
        and isinstance(source["sha256"], str)
        and len(source["sha256"]) == 64
        and all(character in "0123456789abcdef" for character in source["sha256"])
    )
    interpreter_source = (
        kind in {"built-in", "frozen"}
        and source["path"] is None
        and source["label"] is None
        and source["sha256"] is None
    )
    if not (file_source or interpreter_source):
        raise ValueError("meta-path finder source is not grounded")
    callbacks = (path_label is not None, sha256_file is not None)
    if callbacks[0] != callbacks[1]:
        raise ValueError("meta-path finder source has incomplete callbacks")
    if file_source and all(callbacks):
        path = Path(source["path"]).resolve(strict=True)
        if str(path) != source["path"] or path_label(path) != source["label"]:
            raise ValueError("meta-path finder source path/label differs")
        if sha256_file(path) != source["sha256"]:
            raise ValueError("meta-path finder provider bytes changed")
    if all(callbacks):
        _validate_serialized_finder_owner(
            record, source, sys_path, path_label, sha256_file
        )


def _validate_resolution(
    value: object,
    path_label: Callable | None = None,
    sha256_file: Callable | None = None,
) -> Mapping:
    """Validate the complete Python-resolution coordinate shape."""

    if not isinstance(value, dict) or set(value) != set(RESOLUTION_FIELDS):
        raise ValueError("Python-resolution coordinate fields differ")
    meta_path = value["meta_path"]
    if not isinstance(meta_path, list):
        raise ValueError("meta-path coordinate is not a list")
    for record in meta_path:
        _validate_finder_record(record, path_label, sha256_file, value["sys_path"])
    return value


def _normalize_post_manifest(baseline: Mapping, observed: Mapping) -> dict:
    """Normalize only authenticated runtime meta-path growth."""

    baseline_coordinate = _coordinate(baseline)
    observed_coordinate = _coordinate(observed)
    if baseline.get("role") != "worker_pre_import":
        raise ValueError("post-runtime baseline is not the worker pre-import manifest")
    if observed.get("role") != "worker_post_scan":
        raise ValueError("post-runtime observation has the wrong manifest role")
    if baseline.get("invocation") != observed.get("invocation"):
        raise ValueError("worker invocation changed during runtime")
    for field in COORDINATE_FIELDS:
        if field != "python_resolution" and observed_coordinate[field] != baseline_coordinate[field]:
            raise ValueError(f"stable manifest coordinate changed during runtime: {field}")
    pre_resolution = _validate_resolution(baseline_coordinate["python_resolution"])
    post_resolution = _validate_resolution(observed_coordinate["python_resolution"])
    for field in RESOLUTION_FIELDS:
        if field != "meta_path" and post_resolution[field] != pre_resolution[field]:
            raise ValueError(f"stable Python-resolution field changed during runtime: {field}")
    if not _is_ordered_subsequence(pre_resolution["meta_path"], post_resolution["meta_path"]):
        raise ValueError("pre-import meta-path records were removed or reordered")
    normalized = copy.deepcopy(observed)
    normalized[POST_RESOLUTION_FIELD] = {
        "meta_path": copy.deepcopy(post_resolution["meta_path"]),
        "unnormalized_coordinate_sha256": observed["coordinate_sha256"],
    }
    normalized["python_resolution"]["meta_path"] = copy.deepcopy(pre_resolution["meta_path"])
    normalized["coordinate_sha256"] = _canonical_digest(
        {field: normalized[field] for field in COORDINATE_FIELDS}
    )
    if normalized["coordinate_sha256"] != baseline["coordinate_sha256"]:
        raise ValueError("post-runtime normalized coordinate differs from pre-import")
    return normalized


def prepare_post_runtime_guard(
    build_manifest: Callable,
    corpora: Sequence[Path],
    invocation: Sequence[str],
    expected_coordinate_sha256: str,
) -> tuple[dict, Callable[[], dict]]:
    """Capture an authenticated baseline and return a zero-input revalidator."""

    baseline = build_manifest(corpora, invocation=invocation, role="worker_pre_import")
    _coordinate(baseline)
    if baseline.get("role") != "worker_pre_import":
        raise ValueError("captured manifest is not the worker pre-import baseline")
    if baseline.get("invocation") != list(invocation):
        raise ValueError("captured worker invocation differs from the request")
    if baseline["coordinate_sha256"] != expected_coordinate_sha256:
        raise ValueError("worker pre-import manifest differs from supervisor")
    baseline_finders = tuple(sys.meta_path)
    sealed = copy.deepcopy(baseline)

    def finish() -> dict:
        """Revalidate runtime state without accepting a caller baseline."""

        if baseline != sealed:
            raise ValueError("captured pre-import manifest was modified by caller")
        _require_identity_extension(baseline_finders, tuple(sys.meta_path))
        observed = build_manifest(
            corpora, invocation=invocation, role="worker_post_scan"
        )
        return _normalize_post_manifest(sealed, observed)

    return baseline, finish


def validate_post_runtime_pair(
    pre: Mapping,
    post: Mapping,
    path_label: Callable,
    sha256_file: Callable,
) -> None:
    """Purely validate a serialized normalized post-runtime manifest pair."""

    pre_coordinate = _coordinate(pre)
    post_coordinate = _coordinate(post)
    if pre.get("role") != "worker_pre_import" or post.get("role") != "worker_post_scan":
        raise ValueError("worker manifest roles do not form a runtime pair")
    if pre.get("invocation") != post.get("invocation"):
        raise ValueError("worker manifest invocations differ")
    if pre_coordinate != post_coordinate:
        raise ValueError("normalized post-runtime coordinate differs from pre-import")
    resolution = _validate_resolution(
        pre_coordinate["python_resolution"], path_label, sha256_file
    )
    observation = post.get(POST_RESOLUTION_FIELD)
    if not isinstance(observation, dict) or set(observation) != {
        "meta_path", "unnormalized_coordinate_sha256"
    }:
        raise ValueError("post-import resolution observation is malformed")
    observed_meta_path = observation["meta_path"]
    if not isinstance(observed_meta_path, list):
        raise ValueError("observed post-import meta-path is not a list")
    for record in observed_meta_path:
        _validate_finder_record(
            record, path_label, sha256_file, resolution["sys_path"]
        )
    if not _is_ordered_subsequence(resolution["meta_path"], observed_meta_path):
        raise ValueError("pre-import meta-path records were removed or reordered")
    raw_coordinate = copy.deepcopy(post_coordinate)
    raw_coordinate["python_resolution"]["meta_path"] = observed_meta_path
    if observation["unnormalized_coordinate_sha256"] != _canonical_digest(raw_coordinate):
        raise ValueError("observed post-import resolution digest is inconsistent")

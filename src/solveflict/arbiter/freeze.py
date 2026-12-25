"""Immutable M3 SHA-256 hash-freeze manifest builder and verifier (WP-10).

Schema compatibility note:
``.github/workflows/ci.yml`` (``repo-hygiene`` job) verifies ``configs/freeze_manifest.json``
by reading ``manifest["files"]`` as a flat ``dict[str, str]`` mapping repository-relative POSIX
paths to 64-character lowercase hexadecimal SHA-256 digests. All sibling metadata keys sit at
top level outside ``files``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from solveflict.baselines.clara_dev import VECTOR_MD5
from solveflict.config import load_config
from solveflict.schemas import StrictModel
from solveflict.sim.openvla_policy import OPENVLA_CODE_REPO, OPENVLA_CODE_REVISION

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

DEFAULT_FROZEN_PATHS: tuple[str, ...] = (
    "configs/calibrated_frozen.yaml",
    "configs/default.yaml",
    "configs/prompts/clara_sagc_prompts.yaml",
    "configs/prompts/direct_prompting_v1.txt",
    "configs/prompts/explainer_v1.txt",
    "configs/prompts/parser_v1.txt",
    "data/libero/dev_cal_manifest.json",
    "data/sagc/splits_manifest.json",
    "specs/annotation_rubric.md",
    "specs/task_specification.md",
    "src/solveflict/arbiter/__init__.py",
    "src/solveflict/arbiter/calibration.py",
    "src/solveflict/arbiter/conformal.py",
    "src/solveflict/arbiter/freeze.py",
    "src/solveflict/baselines/__init__.py",
    "src/solveflict/baselines/clara.py",
    "src/solveflict/baselines/direct_prompting.py",
    "src/solveflict/branches/__init__.py",
    "src/solveflict/branches/_common.py",
    "src/solveflict/branches/_spatial.py",
    "src/solveflict/branches/branch_a.py",
    "src/solveflict/branches/branch_b.py",
    "src/solveflict/branches/branch_c.py",
    "src/solveflict/branches/runner.py",
    "src/solveflict/config.py",
    "src/solveflict/explainer/__init__.py",
    "src/solveflict/explainer/witness_explainer.py",
    "src/solveflict/parser/__init__.py",
    "src/solveflict/parser/premise_parser.py",
    "src/solveflict/perception/__init__.py",
    "src/solveflict/perception/scene_graph.py",
    "src/solveflict/perception/text_adapter.py",
    "src/solveflict/schemas.py",
)


class FreezeVerificationError(RuntimeError):
    """Raised when one or more frozen artifacts fail SHA-256 or revision verification."""


class FreezeCheckResult(StrictModel):
    """Structured outcome of verifying ``configs/freeze_manifest.json`` against the workspace."""

    ok: bool
    manifest_path: str
    repo_root: str
    checked_count: int = Field(ge=0)
    missing_files: list[str] = Field(default_factory=list)
    mismatched_files: dict[str, dict[str, str]] = Field(default_factory=dict)
    invalid_entries: list[str] = Field(default_factory=list)
    revision_mismatches: list[str] = Field(default_factory=list)


def compute_file_sha256(path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file's raw bytes."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _is_safe_relative_posix(rel_path: str) -> bool:
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        return False
    parts = Path(rel_path).parts
    return bool(parts) and ".." not in parts and not Path(rel_path).is_absolute()


def _infer_repo_root(manifest_path: Path, repo_root: str | Path | None) -> Path:
    if repo_root is not None:
        return Path(repo_root).resolve()
    resolved = manifest_path.resolve()
    if resolved.parent.name == "configs":
        return resolved.parent.parent
    return resolved.parent


def _extract_pinned_revisions(config_path: Path) -> dict[str, dict[str, str]]:
    cfg = load_config(config_path)
    revisions: dict[str, dict[str, str]] = {}
    for slot_name in ("premise_parser", "explainer", "detector", "nli", "vla_policy"):
        slot = getattr(cfg.models, slot_name)
        if not _COMMIT_SHA_RE.fullmatch(slot.revision):
            raise ValueError(
                f"Model slot {slot_name!r} revision must be a 40-char hex SHA, "
                f"got {slot.revision!r}."
            )
        revisions[slot_name] = {
            "model_id": slot.model_id,
            "revision": slot.revision,
        }
    revisions["vla_policy_code"] = {
        "model_id": OPENVLA_CODE_REPO,
        "revision": OPENVLA_CODE_REVISION,
    }
    revisions["clara_word2vec"] = {
        "artifact": "word2vec-google-news-300.gz",
        "md5": VECTOR_MD5,
    }
    return revisions


def build_freeze_manifest(
    repo_root: str | Path,
    *,
    config_rel_path: str = "configs/calibrated_frozen.yaml",
    frozen_paths: Sequence[str] = DEFAULT_FROZEN_PATHS,
    version: str = "1.0.0",
    description: str = (
        "M3 immutable SHA-256 freeze manifest locking SolveFlict verification rules, "
        "perception, parser, arbiter, explainer, baseline modules, prompt templates, "
        "public task/rubric specs, split manifests, pinned model revisions, and calibrated "
        "thresholds prior to held-out WP-09/WP-13 benchmark access."
    ),
    created_at: str | None = None,
) -> dict[str, Any]:
    """Construct the JSON-serializable M3 hash-freeze manifest payload."""
    root = Path(repo_root).resolve()
    if not _is_safe_relative_posix(config_rel_path):
        raise ValueError(f"Unsafe config_rel_path: {config_rel_path!r}.")
    ordered_paths = sorted(dict.fromkeys([*frozen_paths, config_rel_path]))

    files: dict[str, str] = {}
    file_sizes_bytes: dict[str, int] = {}
    missing: list[str] = []
    for rel in ordered_paths:
        if not _is_safe_relative_posix(rel):
            raise ValueError(f"Unsafe frozen path {rel!r}; expected repo-relative POSIX path.")
        full = (root / rel).resolve()
        try:
            full.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Frozen path {rel!r} resolves outside repository root {root}."
            ) from exc
        if not full.is_file():
            missing.append(rel)
            continue
        files[rel] = compute_file_sha256(full)
        file_sizes_bytes[rel] = full.stat().st_size

    if missing:
        raise FileNotFoundError(f"Cannot build freeze manifest; missing target file(s): {missing}.")

    config_path = (root / config_rel_path).resolve()
    cfg = load_config(config_path)
    pinned_revisions = _extract_pinned_revisions(config_path)

    payload: dict[str, Any] = {
        "version": version,
        "milestone": "M3",
        "created_at": created_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": description,
        "config_path": config_rel_path,
        "config_version": cfg.config_version,
        "pinned_model_revisions": pinned_revisions,
        "file_count": len(files),
        "files": files,
        "file_sizes_bytes": file_sizes_bytes,
    }
    if cfg.clara is not None:
        payload["clara_calibrated_epsilon"] = cfg.clara.model_dump(mode="json")
    return payload


def write_freeze_manifest(
    manifest_path: str | Path = "configs/freeze_manifest.json",
    *,
    repo_root: str | Path | None = None,
    config_rel_path: str = "configs/calibrated_frozen.yaml",
    frozen_paths: Sequence[str] = DEFAULT_FROZEN_PATHS,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Generate and write ``configs/freeze_manifest.json`` atomically with UTF-8 LF newlines."""
    target = Path(manifest_path)
    root = _infer_repo_root(target, repo_root)
    payload = build_freeze_manifest(
        root,
        config_rel_path=config_rel_path,
        frozen_paths=frozen_paths,
        created_at=created_at,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    temp = target.with_name(f"{target.name}.tmp")
    temp.write_text(rendered, encoding="utf-8", newline="\n")
    temp.replace(target)
    return payload


def verify_freeze_manifest(
    manifest_path: str | Path = "configs/freeze_manifest.json",
    *,
    repo_root: str | Path | None = None,
    check_model_revisions: bool = True,
    raise_on_error: bool = False,
) -> FreezeCheckResult:
    """Verify every SHA-256 entry and pinned model revision in ``configs/freeze_manifest.json``."""
    target = Path(manifest_path)
    root = _infer_repo_root(target, repo_root)
    if not target.is_file():
        result = FreezeCheckResult(
            ok=False,
            manifest_path=str(target),
            repo_root=str(root),
            checked_count=0,
            missing_files=[str(target)],
        )
        if raise_on_error:
            raise FreezeVerificationError(f"Freeze manifest not found: {target}")
        return result

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        result = FreezeCheckResult(
            ok=False,
            manifest_path=str(target),
            repo_root=str(root),
            checked_count=0,
            invalid_entries=[f"invalid_json: {exc}"],
        )
        if raise_on_error:
            raise FreezeVerificationError(
                f"Invalid JSON in freeze manifest {target}: {exc}"
            ) from exc
        return result

    if not isinstance(raw, dict):
        result = FreezeCheckResult(
            ok=False,
            manifest_path=str(target),
            repo_root=str(root),
            checked_count=0,
            invalid_entries=["manifest root must be a JSON object"],
        )
        if raise_on_error:
            raise FreezeVerificationError("Freeze manifest root must be a JSON object.")
        return result

    entries = raw.get("files")
    if not isinstance(entries, dict) or not entries:
        result = FreezeCheckResult(
            ok=False,
            manifest_path=str(target),
            repo_root=str(root),
            checked_count=0,
            invalid_entries=["manifest['files'] must be a non-empty mapping of path -> sha256"],
        )
        if raise_on_error:
            raise FreezeVerificationError("Freeze manifest 'files' must be a non-empty mapping.")
        return result

    missing_files: list[str] = []
    mismatched_files: dict[str, dict[str, str]] = {}
    invalid_entries: list[str] = []
    revision_mismatches: list[str] = []
    checked_count = 0

    for rel_path, expected_sha in entries.items():
        if not isinstance(rel_path, str) or not _is_safe_relative_posix(rel_path):
            invalid_entries.append(f"unsafe_path:{rel_path!r}")
            continue
        if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
            invalid_entries.append(f"invalid_sha256:{rel_path}")
            continue
        full_path = (root / rel_path).resolve()
        try:
            full_path.relative_to(root)
        except ValueError:
            invalid_entries.append(f"path_escape:{rel_path}")
            continue
        if not full_path.is_file():
            missing_files.append(rel_path)
            continue
        actual_sha = compute_file_sha256(full_path)
        checked_count += 1
        if actual_sha != expected_sha:
            mismatched_files[rel_path] = {
                "expected": expected_sha,
                "actual": actual_sha,
            }

    if check_model_revisions:
        if "pinned_model_revisions" not in raw:
            revision_mismatches.append("missing required pinned_model_revisions section")
        else:
            pinned = raw.get("pinned_model_revisions")
            config_rel = raw.get("config_path", "configs/calibrated_frozen.yaml")
            if not isinstance(pinned, dict):
                revision_mismatches.append("pinned_model_revisions must be a JSON object")
            elif (
                not isinstance(config_rel, str)
                or not _is_safe_relative_posix(config_rel)
                or config_rel not in entries
            ):
                revision_mismatches.append(f"config_path {config_rel!r} must be present in files")
            else:
                cfg_file = (root / config_rel).resolve()
                try:
                    cfg_file.relative_to(root)
                except ValueError:
                    revision_mismatches.append(f"config_path {config_rel!r} escapes repo root")
                else:
                    if cfg_file.is_file():
                        try:
                            actual_revs = _extract_pinned_revisions(cfg_file)
                        except Exception as exc:
                            revision_mismatches.append(f"config_revision_error: {exc}")
                        else:
                            unexpected = sorted(set(pinned) - set(actual_revs))
                            if unexpected:
                                revision_mismatches.append(
                                    f"unexpected pinned_model_revisions keys: {unexpected}"
                                )
                            for slot_name, actual_info in actual_revs.items():
                                expected_info = pinned.get(slot_name)
                                if expected_info != actual_info:
                                    revision_mismatches.append(
                                        f"{slot_name}: expected {expected_info!r}, "
                                        f"got {actual_info!r}"
                                    )
                        # Verify CLARA prompt hash and calibrated epsilon parity when configured.
                        try:
                            cfg = load_config(cfg_file)
                        except Exception as exc:
                            revision_mismatches.append(f"config_load_error: {exc}")
                        else:
                            if (
                                cfg.clara is not None
                                and cfg.clara.prompt_sha256 is not None
                                and "configs/prompts/clara_sagc_prompts.yaml" in entries
                                and cfg.clara.prompt_sha256
                                != entries["configs/prompts/clara_sagc_prompts.yaml"]
                            ):
                                revision_mismatches.append(
                                    "clara.prompt_sha256 disagrees with frozen "
                                    "configs/prompts/clara_sagc_prompts.yaml digest"
                                )
                            if "clara_calibrated_epsilon" in raw or cfg.clara is not None:
                                expected_clara = raw.get("clara_calibrated_epsilon")
                                actual_clara = (
                                    cfg.clara.model_dump(mode="json")
                                    if cfg.clara is not None
                                    else None
                                )
                                if expected_clara != actual_clara:
                                    revision_mismatches.append(
                                        "clara_calibrated_epsilon disagrees with config clara block"
                                    )

    ok = not (missing_files or mismatched_files or invalid_entries or revision_mismatches)
    result = FreezeCheckResult(
        ok=ok,
        manifest_path=str(target),
        repo_root=str(root),
        checked_count=checked_count,
        missing_files=missing_files,
        mismatched_files=mismatched_files,
        invalid_entries=invalid_entries,
        revision_mismatches=revision_mismatches,
    )
    if raise_on_error and not ok:
        raise FreezeVerificationError(
            f"Freeze verification failed for {target}: "
            f"missing={missing_files}, mismatched={sorted(mismatched_files)}, "
            f"invalid={invalid_entries}, revisions={revision_mismatches}."
        )
    return result


__all__ = [
    "DEFAULT_FROZEN_PATHS",
    "FreezeCheckResult",
    "FreezeVerificationError",
    "build_freeze_manifest",
    "compute_file_sha256",
    "verify_freeze_manifest",
    "write_freeze_manifest",
]

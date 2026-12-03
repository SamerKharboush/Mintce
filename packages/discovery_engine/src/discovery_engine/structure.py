"""Versioned EGFR structure registry and measured local tool readiness (spec §6.2)."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

REPOSITORY_ROOT = Path(
    os.environ.get(
        "AI_DISCOVERY_REPO_ROOT",
        str(Path(__file__).resolve().parents[4]),
    )
)


@dataclass(frozen=True)
class StructureRecord:
    """One explicitly identified structure with optional local, hash-verified assets.

    Missing scientific metadata stays ``None`` until measured from a real structure
    artifact. Paths and digests are registration claims and are verified during probing.
    """

    pdb_id: str = "1M17"
    target_identifier: str = "CHEMBL203"
    target_variant: str = "wild-type"
    structure_version: str = "1M17-v1"
    source_release: str | None = None
    construct: str | None = None
    resolution_angstrom: float | None = None
    structure_path: str | None = None
    structure_sha256: str | None = None
    native_ligand_path: str | None = None
    native_ligand_sha256: str | None = None
    prepared_receptor_path: str | None = None
    prepared_receptor_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.pdb_id.upper() != "1M17":
            raise ValueError("v1 structure registry is restricted to PDB 1M17")
        if self.target_identifier != "CHEMBL203":
            raise ValueError("v1 structure registry is restricted to CHEMBL203")
        if self.target_variant != "wild-type":
            raise ValueError("v1 structure registry is restricted to wild-type EGFR")
        if not self.structure_version.strip():
            raise ValueError("structure_version is required")
        if self.resolution_angstrom is not None and (
            isinstance(self.resolution_angstrom, bool)
            or not math.isfinite(self.resolution_angstrom)
            or self.resolution_angstrom <= 0
        ):
            raise ValueError("resolution_angstrom must be finite and positive when recorded")
        for field_name in (
            "structure_sha256",
            "native_ligand_sha256",
            "prepared_receptor_sha256",
        ):
            digest = getattr(self, field_name)
            if digest is not None and (
                len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")


@dataclass(frozen=True)
class AssetStatus:
    asset: str
    path: str | None
    available: bool
    measured_sha256: str | None
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "asset": self.asset,
            "path": self.path,
            "available": self.available,
            "measured_sha256": self.measured_sha256,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ToolStatus:
    tool: str
    available: bool
    executable: str | None
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "tool": self.tool,
            "available": self.available,
            "executable": self.executable,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class StructureReadiness:
    pdb_id: str
    target_identifier: str
    target_variant: str
    structure_version: str
    source_release: str | None
    construct: str | None
    resolution_angstrom: float | None
    assets: tuple[AssetStatus, ...]
    tools: tuple[ToolStatus, ...]
    redocking_available: bool
    redocking_reason: str
    redocking_rmsd: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pdb_id": self.pdb_id,
            "target_identifier": self.target_identifier,
            "target_variant": self.target_variant,
            "structure_version": self.structure_version,
            "source_release": self.source_release,
            "construct": self.construct,
            "resolution_angstrom": self.resolution_angstrom,
            "assets": [asset.to_dict() for asset in self.assets],
            "tools": [tool.to_dict() for tool in self.tools],
            "redocking_available": self.redocking_available,
            "redocking_rmsd": self.redocking_rmsd,
            "redocking_reason": self.redocking_reason,
            "docking_score_semantics": "docking_score; not measured binding affinity",
        }


def _asset_status(
    asset: str,
    relative_path: str | None,
    recorded_sha256: str | None,
    repository_root: Path,
) -> AssetStatus:
    if relative_path is None:
        return AssetStatus(
            asset, None, False, None, f"{asset} path is not registered; no asset is assumed"
        )
    path = (repository_root / relative_path).resolve()
    try:
        path.relative_to(repository_root.resolve())
    except ValueError as exc:
        raise ValueError(f"{asset} path must remain inside the repository") from exc
    if not path.is_file():
        return AssetStatus(
            asset, relative_path, False, None, f"registered {asset} file is absent: {relative_path}"
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if recorded_sha256 is None:
        return AssetStatus(
            asset,
            relative_path,
            False,
            digest,
            f"{asset} exists but has no registered SHA-256 provenance",
        )
    if digest != recorded_sha256:
        return AssetStatus(
            asset,
            relative_path,
            False,
            digest,
            f"{asset} SHA-256 mismatch: measured content does not match registry",
        )
    return AssetStatus(asset, relative_path, True, digest, "asset hash verified")


def _tool_status(tool: str, *, module: str | None = None) -> ToolStatus:
    executable = shutil.which(tool)
    if executable is not None:
        return ToolStatus(tool, True, executable, "executable found on PATH")
    if module and importlib.util.find_spec(module) is not None:
        return ToolStatus(tool, True, module, f"Python module {module} is importable")
    requirement = f" or Python module {module}" if module else ""
    return ToolStatus(
        tool,
        False,
        None,
        f"no {tool} executable{requirement} found in the local environment",
    )


def probe_structure_readiness(
    record: StructureRecord,
    *,
    repository_root: Path = REPOSITORY_ROOT,
) -> StructureReadiness:
    """Measure registered structure assets and local tools; never downloads or scores."""
    assets = (
        _asset_status(
            "structure",
            record.structure_path,
            record.structure_sha256,
            repository_root,
        ),
        _asset_status(
            "native_ligand",
            record.native_ligand_path,
            record.native_ligand_sha256,
            repository_root,
        ),
        _asset_status(
            "prepared_receptor",
            record.prepared_receptor_path,
            record.prepared_receptor_sha256,
            repository_root,
        ),
    )
    tools = (
        _tool_status("vina"),
        _tool_status("gnina"),
        _tool_status("posebusters", module="posebusters"),
    )
    redocking_requirements = {
        "structure": next(asset for asset in assets if asset.asset == "structure"),
        "native_ligand": next(asset for asset in assets if asset.asset == "native_ligand"),
        "prepared_receptor": next(asset for asset in assets if asset.asset == "prepared_receptor"),
    }
    vina = next(tool for tool in tools if tool.tool == "vina")
    missing = [item.reason for item in redocking_requirements.values() if not item.available]
    if not vina.available:
        missing.append(vina.reason)
    return StructureReadiness(
        pdb_id=record.pdb_id,
        target_identifier=record.target_identifier,
        target_variant=record.target_variant,
        structure_version=record.structure_version,
        source_release=record.source_release,
        construct=record.construct,
        resolution_angstrom=record.resolution_angstrom,
        assets=assets,
        tools=tools,
        redocking_available=not missing,
        redocking_reason=(
            "all registered redocking inputs and Vina are available"
            if not missing
            else "redocking unavailable: " + "; ".join(missing)
        ),
    )

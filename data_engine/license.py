"""License gate.

Creative Commons identifiers are accepted into storage. MIT and Apache-2.0
are accepted only for software and its documentation when the operator
attests that the work is actually distributed under that license. The
internal Project Studio Design license has its own conditions.

Passing this gate is not permission to train. CC-BY and CC-BY-SA still need
an author, a license URL, the attribution text, and a source reference.
`data_engine.provenance.training_eligible` is that second check.
"""

from __future__ import annotations

from data_engine.config import EngineConfig
from data_engine.errors import EngineError

SOFTWARE_KINDS = ("software", "software_documentation")

INTERNAL_CONDITIONS = (
    "The rights holder is Project Studio Design.",
    "The text was created by Project Studio Design for Teny and is an original project work.",
    "Permitted use is local data preparation, training, and evaluation of Teny inside Project Studio Design.",
    "This identifier does not allow redistribution of the text outside the project.",
    "This identifier is not an open license and does not cover third-party material.",
)


def check_license(license_block: dict, config: EngineConfig) -> None:
    """Raise EngineError when the license block cannot enter the corpus."""
    spdx = license_block.get("spdx")
    if not isinstance(spdx, str) or not spdx.strip():
        raise EngineError("license_missing")
    if spdx in config.creative_commons:
        return
    if spdx in config.software_licenses:
        _check_software_license(license_block, config)
        return
    if spdx == config.internal_license:
        _check_internal_license(license_block, config)
        return
    raise EngineError("license_not_allowed", spdx)


def _check_software_license(license_block: dict, config: EngineConfig) -> None:
    kind = license_block.get("material_kind")
    if kind not in config.software_material_kinds:
        raise EngineError("license_purpose", str(kind or ""))
    if license_block.get("distribution_attested") is not True:
        raise EngineError(
            "license_attestation",
            "distribution_attested must be true for MIT and Apache-2.0",
        )


def _check_internal_license(license_block: dict, config: EngineConfig) -> None:
    holder = license_block.get("holder")
    if holder != config.internal_holder:
        raise EngineError("license_conditions", "holder")
    if license_block.get("original_work") is not True:
        raise EngineError("license_conditions", "original_work")
    if license_block.get("conditions_accepted") is not True:
        raise EngineError("license_conditions", "conditions_accepted")

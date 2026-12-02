"""Training permission is separate from the ingest license gate.

`origin: manual` only means a person submitted a local file. It does not say
whether the text is an original Project Studio Design work, an external work
the operator obtained by hand, or an unknown source. SPDX alone is not that
statement either.
"""

from __future__ import annotations

from data_engine.schema import PROVENANCE

INTERNAL_HOLDER = "Project Studio Design"
INTERNAL_LICENSE = "project-studio-design-internal"
SHARE_ALIKE = frozenset({"CC-BY-4.0", "CC-BY-SA-4.0"})
SOFTWARE = frozenset({"MIT", "Apache-2.0"})
SOFTWARE_KINDS = frozenset({"software", "software_documentation"})


def eligibility_gaps(document: dict) -> list[str]:
    """Reasons a stored document must not enter BPE or pretraining."""
    license_block = document.get("license") if isinstance(document.get("license"), dict) else {}
    source = document.get("source") if isinstance(document.get("source"), dict) else {}
    gaps: list[str] = []
    spdx = license_block.get("spdx")
    if not isinstance(spdx, str) or not spdx.strip():
        return ["spdx"]
    provenance = source.get("provenance")
    if provenance not in PROVENANCE:
        gaps.append("provenance")
    if not _text(source.get("title")):
        gaps.append("title")
    if not _text(source.get("collected_at")):
        gaps.append("collected_at")
    author = source.get("author") if _text(source.get("author")) else license_block.get("holder")
    if spdx in SHARE_ALIKE:
        if not _text(author):
            gaps.append("author")
        if not _text(license_block.get("license_url")):
            gaps.append("license_url")
        if not _text(license_block.get("attribution")):
            gaps.append("attribution")
        if not _text(source.get("reference")):
            gaps.append("reference")
    elif spdx == "CC0-1.0":
        if provenance == "project_original" and author != INTERNAL_HOLDER:
            gaps.append("holder")
        if provenance == "external_manual" and not _text(source.get("reference")):
            gaps.append("reference")
    elif spdx in SOFTWARE:
        if license_block.get("distribution_attested") is not True:
            gaps.append("distribution_attested")
        if license_block.get("material_kind") not in SOFTWARE_KINDS:
            gaps.append("material_kind")
        if not _text(author):
            gaps.append("author")
        if not _text(source.get("reference")):
            gaps.append("reference")
    elif spdx == INTERNAL_LICENSE:
        if author != INTERNAL_HOLDER or license_block.get("holder") != INTERNAL_HOLDER:
            gaps.append("holder")
        if license_block.get("original_work") is not True:
            gaps.append("original_work")
        if license_block.get("conditions_accepted") is not True:
            gaps.append("conditions_accepted")
        if provenance != "project_original":
            gaps.append("provenance")
    else:
        gaps.append("license_not_allowed")
    if provenance == "project_original" and spdx != INTERNAL_LICENSE and author != INTERNAL_HOLDER:
        gaps.append("holder")
    if provenance == "external_manual" and spdx == INTERNAL_LICENSE:
        gaps.append("provenance")
    return list(dict.fromkeys(gaps))


def training_eligible(document: dict) -> bool:
    """True only when license conditions and provenance are both recorded."""
    return not eligibility_gaps(document)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())

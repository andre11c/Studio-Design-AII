"""Run the reference checks and report every miss.

A failure here means the arithmetic changed. It is not a model score.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from evaluation.reference import (
    CONTRAST_PAIRS,
    INVALID_COLOR,
    INVALID_CONTRAST,
    PRIMARY_HSL,
    RED_HARMONIES,
    TEXT_SIZE_BOUNDARIES,
)
from tools.color import (
    TONE_LIGHTNESS,
    ColorError,
    color_from_hsl,
    color_from_rgb,
    harmony,
    palette,
    parse_hex,
)
from tools.contrast import ContrastError, check_contrast, check_pairs, resolve_text_size
from tools.contrast.store import CheckStoreError, content_sha256, load_contrast, save_contrast


@dataclass(frozen=True)
class EvaluationCase:
    """One named comparison."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class EvaluationReport:
    """The cases for one group."""

    name: str
    cases: tuple[EvaluationCase, ...]

    @property
    def passed(self) -> int:
        return sum(1 for case in self.cases if case.passed)

    @property
    def failed(self) -> int:
        return sum(1 for case in self.cases if not case.passed)

    @property
    def ok(self) -> bool:
        return self.failed == 0


def evaluate_contrast() -> EvaluationReport:
    """Reference pairs, threshold edges, and refused inputs."""
    cases: list[EvaluationCase] = []
    reports = []
    for pair in CONTRAST_PAIRS:
        report = check_contrast(pair.foreground, pair.background)
        reports.append((pair.foreground, pair.background))
        shown = f"{report.ratio:.2f}"
        flags = (
            report.passes_aa_normal,
            report.passes_aaa_normal,
            report.passes_aa_large,
            report.passes_aaa_large,
        )
        expected_flags = (pair.aa_normal, pair.aaa_normal, pair.aa_large, pair.aaa_large)
        ok = shown == pair.ratio and flags == expected_flags
        cases.append(EvaluationCase(pair.name, ok, f"ratio={shown} flags={flags}"))
    batch = check_pairs(reports)
    cases.append(
        EvaluationCase(
            "batch-matches-single",
            [f"{item.ratio:.2f}" for item in batch]
            == [pair.ratio for pair in CONTRAST_PAIRS],
            "batch order",
        )
    )
    cases.append(_gray_thresholds())
    for point_size, bold, expected in TEXT_SIZE_BOUNDARIES:
        found = resolve_text_size(point_size=point_size, bold=bold)
        cases.append(
            EvaluationCase(
                f"text-{point_size}-bold-{bold}",
                found == expected,
                found,
            )
        )
    for foreground, background, reason in INVALID_CONTRAST:
        cases.append(_refused_contrast(foreground, background, reason))
    return EvaluationReport("contrast", tuple(cases))


def evaluate_color() -> EvaluationReport:
    """Primary colors, frozen harmonies, round-trip, and refused inputs."""
    cases: list[EvaluationCase] = []
    for hex_color, expected in PRIMARY_HSL:
        found = parse_hex(hex_color).hsl()
        cases.append(EvaluationCase(f"hsl-{hex_color}", found == expected, str(found)))
    red = parse_hex("#FF0000")
    for name, expected in RED_HARMONIES.items():
        found = tuple(item.hex for item in harmony(red, name))
        cases.append(EvaluationCase(f"harmony-{name}", found == expected, str(found)))
    tones = palette(red)["tones"]
    expected_tones = tuple(color_from_hsl(0, 100, step).hex for step in TONE_LIGHTNESS)
    cases.append(
        EvaluationCase(
            "red-tones",
            tuple(item.hex for item in tones) == expected_tones,
            str(tuple(item.hex for item in tones)),
        )
    )
    repeated = palette(parse_hex("#336699"))
    cases.append(EvaluationCase("palette-repeat", repeated == palette(parse_hex("#336699")), "same input"))
    cases.append(_roundtrip_grid())
    for kind, value, reason in INVALID_COLOR:
        cases.append(_refused_color(kind, value, reason))
    return EvaluationReport("color", tuple(cases))


def evaluate_storage() -> EvaluationReport:
    """Save a known pair and refuse a changed ratio."""
    cases: list[EvaluationCase] = []
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        report = check_contrast("#000000", "#FFFFFF")
        saved = save_contrast(root, report)
        loaded = load_contrast(root, saved.check_id)
        cases.append(
            EvaluationCase(
                "read-back",
                loaded.report == report and loaded.check_id == saved.check_id,
                loaded.report.foreground + " " + f"{loaded.report.ratio:.2f}",
            )
        )
        path = root / "storage" / "checks" / "records" / f"{saved.check_id}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["ratio"] = "1.0000000000"
        fields = {key: value for key, value in payload.items() if key != "sha256"}
        payload["sha256"] = content_sha256(fields)
        path.write_text(json.dumps(payload), encoding="utf-8")
        try:
            load_contrast(root, saved.check_id)
        except CheckStoreError as exc:
            refused = exc.reason == "record_mismatch"
            detail = exc.reason
        else:
            refused = False
            detail = "loaded"
        cases.append(EvaluationCase("forged-ratio-refused", refused, detail))
        cases.append(EvaluationCase("corpus-untouched", not (root / "datasets").exists(), "datasets"))
    return EvaluationReport("storage", tuple(cases))


def evaluate_all() -> tuple[EvaluationReport, ...]:
    """Run contrast, color, and storage checks."""
    return (evaluate_contrast(), evaluate_color(), evaluate_storage())


def _gray_thresholds() -> EvaluationCase:
    for channel in range(256):
        color = f"#{channel:02X}{channel:02X}{channel:02X}"
        report = check_contrast(color, "#FFFFFF")
        flags = {
            "aa_normal": report.ratio >= 4.5,
            "aaa_normal": report.ratio >= 7.0,
            "aa_large": report.ratio >= 3.0,
            "aaa_large": report.ratio >= 4.5,
        }
        actual = {
            "aa_normal": report.passes_aa_normal,
            "aaa_normal": report.passes_aaa_normal,
            "aa_large": report.passes_aa_large,
            "aaa_large": report.passes_aaa_large,
        }
        if actual != flags or not 1 <= report.ratio <= 21:
            return EvaluationCase("gray-thresholds", False, color)
    return EvaluationCase("gray-thresholds", True, "256 grays")


def _roundtrip_grid() -> EvaluationCase:
    worst = 0
    worst_color = "#000000"
    for red in range(0, 256, 15):
        for green in range(0, 256, 15):
            for blue in range(0, 256, 15):
                original = color_from_rgb(red, green, blue)
                hue, saturation, lightness = original.hsl()
                back = color_from_hsl(hue, saturation, lightness)
                error = max(abs(back.red - red), abs(back.green - green), abs(back.blue - blue))
                if error > worst:
                    worst = error
                    worst_color = original.hex
    return EvaluationCase("rgb-hsl-grid", worst <= 1, f"{worst_color} off by {worst}")


def _refused_contrast(foreground: str, background: str, reason: str) -> EvaluationCase:
    try:
        check_contrast(foreground, background)
    except ContrastError as exc:
        return EvaluationCase(f"reject-{foreground or 'empty'}", exc.reason == reason, exc.reason)
    return EvaluationCase(f"reject-{foreground or 'empty'}", False, "accepted")


def _refused_color(kind: str, value: object, reason: str) -> EvaluationCase:
    name = f"reject-{kind}-{reason}"
    try:
        if kind == "hex":
            parse_hex(value)  # type: ignore[arg-type]
        elif kind == "rgb":
            color_from_rgb(*value)  # type: ignore[misc]
        else:
            color_from_hsl(*value)  # type: ignore[misc]
    except ColorError as exc:
        return EvaluationCase(name, exc.reason == reason, exc.reason)
    return EvaluationCase(name, False, "accepted")

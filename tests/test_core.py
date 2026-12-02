"""Orchestration, module status, and isolation from vision mathematics."""

import logging
import tempfile
import unittest
from pathlib import Path

from core.errors import CoreError
from core.orchestrator import analyze_image, build_registry, module_report
from core.pipeline import Step, execute
from core.registry import ModuleSpec, Registry
from tests.test_vision import _png


class RegistryTests(unittest.TestCase):
    def test_a_failed_probe_is_not_available_and_a_switch_disables_a_working_module(self) -> None:
        registry = Registry()

        def broken():
            raise ImportError("missing")

        registry.register(ModuleSpec("vision", "vision", broken))
        self.assertEqual(registry.status("vision")["state"], "unavailable")
        self.assertNotEqual(registry.status("vision")["state"], "available")

        live = build_registry()
        self.assertEqual(live.status("vision")["state"], "available")
        self.assertEqual(live.status("design")["state"], "available")
        self.assertEqual(live.status("language")["state"], "unavailable")
        live.set_enabled("vision", False)
        self.assertEqual(live.status("vision")["state"], "disabled")
        with self.assertRaises(CoreError):
            live.set_enabled("missing", False)

    def test_an_experimental_module_is_not_labeled_available(self) -> None:
        registry = Registry()
        registry.register(ModuleSpec("language", "language", lambda: None, experimental=True))
        self.assertEqual(registry.status("language")["state"], "experimental")


class PipelineTests(unittest.TestCase):
    def test_one_component_failure_keeps_the_finished_result_and_hides_the_exception(self) -> None:
        logging.getLogger("teny.core").setLevel(logging.CRITICAL)

        def good(context):
            return {"value": 1}

        def bad(context):
            raise RuntimeError("C:\\secret\\traceback")

        results = execute(
            [
                Step("vision", True, (), good),
                Step("design", True, ("vision",), bad),
                Step("later", False, ("design",), good),
            ],
            {},
        )
        self.assertEqual(results[0]["status"], "ok")
        self.assertEqual(results[1], {"name": "design", "status": "error", "reason": "component_failed"})
        self.assertEqual(results[2]["reason"], "dependency_unavailable")
        self.assertNotIn("secret", str(results))


class AnalyzeTests(unittest.TestCase):
    def test_image_analysis_uses_vision_and_keeps_working_without_a_language_model(self) -> None:
        data = _png((255, 0, 0))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = analyze_image(data, filename="red.png", root=root)
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["result"]["vision"]["dominant_colors"][0]["hex"], "#FF0000")
            names = [item["name"] for item in report["result"]["design"]["metrics"]]
            self.assertIn("strongest_palette_contrast", names)
            self.assertNotIn("score", names)
            self.assertEqual(report["result"]["language"]["state"], "not_trained")
            self.assertEqual(report["result"]["language"]["reason"], "weights_missing")
            self.assertNotEqual(report["result"]["language"]["state"], "available")
            language = next(step for step in report["steps"] if step["name"] == "language")
            self.assertEqual(language["status"], "skipped")
            self.assertTrue((root / "storage" / "images" / "originals").is_dir())
            self.assertFalse((root / "datasets").exists())
            self.assertNotIn("Traceback", str(report))

    def test_disabling_vision_leaves_the_color_tools_unrelated_and_returns_no_invented_numbers(self) -> None:
        registry = build_registry()
        registry.set_enabled("vision", False)
        report = analyze_image(_png((0, 0, 0)), registry=registry)
        self.assertEqual(report["status"], "error")
        self.assertNotIn("vision", report["result"])
        self.assertNotIn("design", report["result"])
        self.assertEqual(report["steps"][0]["reason"], "module_disabled")
        self.assertEqual(report["steps"][1]["reason"], "dependency_unavailable")

    def test_the_web_entrypoint_does_not_import_the_new_modules(self) -> None:
        source = Path("api/main.py").read_text(encoding="utf-8")
        self.assertNotIn("torch", source)
        self.assertNotIn("vision", source)
        self.assertNotIn("core.orchestrator", source)


if __name__ == "__main__":
    unittest.main()

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from testcase_generator.config import TARGET_TESTCASES
from testcase_generator.dataset.description_parser import parse_description
from testcase_generator.dataset.reference_loader import accepted_references
from testcase_generator.execution.reference_runner import (
    ReferenceRunError,
    compile_reference,
    run_compiled_reference,
)
from testcase_generator.generators.testcase_generator import DeterministicTestcaseGenerator
from testcase_generator.main import apply_quality_gate, process_problem
from testcase_generator.reports.report_generator import update_failed_problems
from testcase_generator.storage.manifest_manager import base_manifest
from testcase_generator.storage.testcase_writer import write_problem_files


class TestcaseGeneratorTests(unittest.TestCase):
    def test_sample_timeout_marks_problem_invalid_instead_of_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "testcase_generator.main.parse_description",
                return_value={"sample_testcases": [{"stdin": "input"}]},
            ), patch(
                "testcase_generator.main.accepted_references",
                return_value=[{"submission_id": "s123", "code": "int main() {}"}],
            ), patch(
                "testcase_generator.main.compile_reference",
                return_value=(True, temp_dir, ""),
            ), patch(
                "testcase_generator.main.DeterministicTestcaseGenerator"
            ) as generator, patch(
                "testcase_generator.main.run_reference_with_retry",
                side_effect=ReferenceRunError("run timeout"),
            ):
                generator.return_value.generate.return_value = [{"stdin": "input", "type": "normal"}]
                manifest = process_problem("p123", 42, False)

        self.assertEqual(manifest["status"], "NO_VALID_REFERENCE")
        self.assertIn("run timeout", manifest["reason"])

    def test_compile_timeout_force_removes_docker_container(self) -> None:
        with patch(
            "testcase_generator.execution.reference_runner.docker_available",
            return_value=(True, "docker"),
        ), patch(
            "testcase_generator.execution.reference_runner.subprocess.run",
            side_effect=[
                subprocess.TimeoutExpired(cmd=["docker", "run"], timeout=15),
                subprocess.CompletedProcess(args=["docker", "rm"], returncode=0, stdout=b"", stderr=b""),
            ],
        ) as docker_run:
            success, _, diagnostic = compile_reference("int main() {}", "s123")

        self.assertFalse(success)
        self.assertEqual(diagnostic, "compile timeout")
        run_command = docker_run.call_args_list[0].args[0]
        container_name = run_command[run_command.index("--name") + 1]
        self.assertEqual(docker_run.call_args_list[1].args[0], ["docker", "rm", "-f", container_name])

    def test_run_timeout_force_removes_docker_container(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            (Path(temp_dir) / "reference").write_bytes(b"binary")
            with patch(
                "testcase_generator.execution.reference_runner.docker_available",
                return_value=(True, "docker"),
            ), patch(
                "testcase_generator.execution.reference_runner.subprocess.run",
                side_effect=[
                    subprocess.TimeoutExpired(cmd=["docker", "run"], timeout=15),
                    subprocess.CompletedProcess(args=["docker", "rm"], returncode=0, stdout=b"", stderr=b""),
                ],
            ) as docker_run:
                with self.assertRaisesRegex(ReferenceRunError, "run timeout"):
                    run_compiled_reference(temp_dir, "input")

        run_command = docker_run.call_args_list[0].args[0]
        container_name = run_command[run_command.index("--name") + 1]
        self.assertEqual(docker_run.call_args_list[1].args[0], ["docker", "rm", "-f", container_name])

    def test_parse_real_top_three_description(self) -> None:
        root = Path(__file__).resolve().parents[2]
        description = parse_description(
            root / "Dataset" / "Project_CodeNet" / "problem_descriptions" / "p00001.html"
        )
        self.assertTrue(description["has_specification"])
        self.assertEqual(len(description["sample_testcases"]), 2)
        self.assertIn("height", description["text"].lower())

    def test_real_accepted_reference_join(self) -> None:
        root = Path(__file__).resolve().parents[2]
        refs = accepted_references(
            "p00001",
            metadata_dir=root / "Dataset" / "Project_CodeNet" / "metadata",
            source_dir=root / "Dataset" / "Project_CodeNet" / "data",
        )
        self.assertGreater(len(refs), 0)
        self.assertEqual(refs[0]["submission_id"][:1], "s")

    def test_generator_is_seedable_and_produces_ten_shapes(self) -> None:
        description = {
            "constraints": "0 <= height <= 10000",
            "sample_testcases": [
                {"stdin": "\n".join(["1819", "2003", "876", "2840", "1723", "1673", "3776", "2848", "1592", "922"]), "stdout": "3776\n2848\n2840"},
            ],
        }
        first = DeterministicTestcaseGenerator(42).generate(description)
        second = DeterministicTestcaseGenerator(42).generate(description)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)
        self.assertEqual(
            [case["type"] for case in first],
            ["normal", "normal", "boundary", "boundary", "edge", "edge", "random", "random", "random", "stress"],
        )

    def test_generator_keeps_ten_cases_when_inputs_repeat(self) -> None:
        description = {
            "constraints": "0 <= value <= 0",
            "sample_testcases": [{"stdin": "0", "stdout": "0"}],
        }
        cases = DeterministicTestcaseGenerator(42).generate(description)
        self.assertEqual(len(cases), TARGET_TESTCASES)

    def test_quality_gate_accepts_six_but_rejects_five_verified_cases(self) -> None:
        manifest = base_manifest("p99999", status="COMPLETED", random_seed=42)
        apply_quality_gate(manifest, 4)
        self.assertEqual(manifest["status"], "PARTIAL")

        apply_quality_gate(manifest, 5)
        self.assertEqual(manifest["status"], "COMPLETED")
        self.assertNotIn("reason", manifest)

    def test_failed_problems_file_tracks_failure_and_removes_passed_problem(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "failed_problems.json"
            manifest = base_manifest("p99999", status="PARTIAL", random_seed=42, reason="Only 5 passed")
            update_failed_problems(path, manifest)
            self.assertIn("p99999", path.read_text(encoding="utf-8"))

            manifest["status"] = "COMPLETED"
            update_failed_problems(path, manifest)
            self.assertNotIn("p99999", path.read_text(encoding="utf-8"))

    def test_manifest_and_atomic_problem_storage(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            testcase_dir = Path(temp_dir)
            manifest = base_manifest(
                "p99999",
                status="COMPLETED",
                random_seed=42,
                reference_submission="s000000001",
            )
            manifest["total_testcases"] = 1
            manifest["verified_testcases"] = 1
            manifest["failed_testcases"] = 0
            manifest["testcases"] = [{"id": "test_001", "type": "normal", "verified": True, "source": "generated"}]
            problem_dir = write_problem_files(
                "p99999",
                manifest,
                [{"stdin": "1\n", "stdout": "1\n"}],
                testcase_dir=testcase_dir,
            )
            self.assertTrue((problem_dir / "manifest.json").is_file())
            self.assertTrue((problem_dir / "test_001.in").is_file())
            self.assertTrue((problem_dir / "test_001.out").is_file())

            (problem_dir / "test_002.in").write_text("bad\n", encoding="utf-8")
            (problem_dir / "test_002.out").write_text("bad\n", encoding="utf-8")
            write_problem_files(
                "p99999",
                manifest,
                [{"id": "test_001", "stdin": "1\n", "stdout": "1\n"}],
                testcase_dir=testcase_dir,
            )
            self.assertFalse((problem_dir / "test_002.in").exists())
            self.assertFalse((problem_dir / "test_002.out").exists())

    def test_use_ai_passes_constraints_and_edge_cases_into_generator(self) -> None:
        description = {
            "constraints": "",
            "sample_testcases": [{"stdin": "10 20 30", "stdout": "60"}],
        }
        ai_analysis = {
            "problem_type": "array_sum",
            "constraints": ["-50 <= x <= 50"],
            "edge_cases": ["all equal to 7", "all zeros"],
            "insufficient_specification": False,
        }
        cases = DeterministicTestcaseGenerator(42).generate(description, ai_analysis=ai_analysis)
        stdins = [c["stdin"] for c in cases]
        self.assertEqual(len(cases), 10)
        self.assertIn("7 7 7", stdins)
        self.assertIn("0 0 0", stdins)
        self.assertIn("-50 -50 -50", stdins)
        self.assertIn("50 50 50", stdins)

    def test_process_problem_use_ai_forwards_analysis_and_records_metadata(self) -> None:
        description = {
            "text": "Sum three integers",
            "constraints": "",
            "sample_testcases": [{"stdin": "10 20 30", "stdout": "60"}],
        }
        ai_result = {
            "constraints": ["0 <= x <= 20"],
            "edge_cases": ["all equal to 9"],
            "insufficient_specification": False,
        }
        captured_ai: list[dict | None] = []
        orig_gen = DeterministicTestcaseGenerator.generate

        def spy_generate(self_gen, desc, ai_analysis=None):
            captured_ai.append(ai_analysis)
            return orig_gen(self_gen, desc, ai_analysis=ai_analysis)

        with (
            patch("testcase_generator.main.parse_description", return_value=description),
            patch("testcase_generator.main.accepted_references", return_value=[{"submission_id": "s1", "code": "int main(){}"}]),
            patch("testcase_generator.main.analyze_specification", return_value=ai_result),
            patch("testcase_generator.main.compile_reference", return_value=(True, "tmp", "")),
            patch("testcase_generator.main.run_compiled_reference", return_value={"return_code": 0, "stdout": "60", "stderr": "", "duration_ms": 1}),
            patch.object(DeterministicTestcaseGenerator, "generate", spy_generate),
            patch("testcase_generator.main.write_problem_files"),
            patch("testcase_generator.main.shutil.rmtree"),
        ):
            manifest = process_problem("p99999", seed=42, use_ai=True)

        self.assertEqual(captured_ai, [ai_result])
        self.assertTrue(manifest["ai_used"])
        self.assertEqual(manifest["ai_constraints_count"], 1)
        self.assertEqual(manifest["ai_edge_cases_count"], 1)

    def test_process_problem_use_ai_handles_insufficient_and_ollama_error(self) -> None:
        description = {
            "text": "Ambiguous problem",
            "constraints": "0 <= x <= 10",
            "sample_testcases": [{"stdin": "1", "stdout": "1"}],
        }
        with (
            patch("testcase_generator.main.parse_description", return_value=description),
            patch("testcase_generator.main.accepted_references", return_value=[{"submission_id": "s1", "code": "int main(){}"}]),
            patch("testcase_generator.main.analyze_specification", return_value={"insufficient_specification": True, "reason": "Missing bounds"}),
        ):
            insufficient = process_problem("p99999", seed=42, use_ai=True)
        self.assertEqual(insufficient["status"], "INSUFFICIENT_SPECIFICATION")
        self.assertIn("Missing bounds", insufficient["reason"])

        with (
            patch("testcase_generator.main.parse_description", return_value=description),
            patch("testcase_generator.main.accepted_references", return_value=[{"submission_id": "s1", "code": "int main(){}"}]),
            patch("testcase_generator.main.analyze_specification", side_effect=RuntimeError("Ollama down")),
            patch("testcase_generator.main.compile_reference", return_value=(True, "tmp", "")),
            patch("testcase_generator.main.run_compiled_reference", return_value={"return_code": 0, "stdout": "1", "stderr": "", "duration_ms": 1}),
            patch("testcase_generator.main.write_problem_files"),
            patch("testcase_generator.main.shutil.rmtree"),
        ):
            fallback = process_problem("p99999", seed=42, use_ai=True)
        self.assertFalse(fallback["ai_used"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import argparse
import shutil
import json
import sys
import csv
from pathlib import Path

from testcase_generator.ai.ollama_client import analyze_specification
from testcase_generator.config import MIN_VERIFIED_TESTCASES, TARGET_TESTCASES, TESTCASE_DIR
from testcase_generator.dataset.description_parser import parse_description
from testcase_generator.dataset.problem_loader import iter_problem_ids
from testcase_generator.dataset.reference_loader import accepted_references
from testcase_generator.execution.reference_runner import (
    ReferenceRunError,
    compile_reference,
    docker_available,
    run_compiled_reference,
)
from testcase_generator.generators.testcase_generator import DeterministicTestcaseGenerator
from testcase_generator.reports.report_generator import (
    apply_manifest,
    empty_report,
    update_failed_problems,
    write_report,
)
from testcase_generator.storage.manifest_manager import base_manifest, load_manifest
from testcase_generator.storage.testcase_writer import write_problem_files


def normalized_output(value: str) -> list[str]:
    return value.split()


def run_reference_with_retry(temp_dir_name: str, stdin: str) -> dict:
    try:
        return run_compiled_reference(temp_dir_name, stdin)
    except ReferenceRunError as exc:
        if "timeout" not in str(exc).lower():
            raise
        return run_compiled_reference(temp_dir_name, stdin)


def fail_manifest(problem_id: str, seed: int, status: str, reason: str) -> dict:
    return base_manifest(problem_id, status=status, random_seed=seed, reason=reason)


def apply_quality_gate(manifest: dict, verified_count: int) -> None:
    if verified_count < MIN_VERIFIED_TESTCASES:
        manifest["status"] = "PARTIAL"
        if verified_count == 0:
            manifest["reason"] = "No generated testcase passed verification"
        else:
            manifest["reason"] = (
                f"Only {verified_count} of {TARGET_TESTCASES} generated testcases passed; "
                f"at least {MIN_VERIFIED_TESTCASES} are required"
            )
    else:
        manifest["status"] = "COMPLETED"
        manifest.pop("reason", None)


def evaluate_wrong_submission(
    problem_id: str,
    reference_submission: str,
) -> tuple[int, int, int, int]:
    metadata_path = TESTCASE_DIR.parent / "Project_CodeNet" / "metadata" / f"{problem_id}.csv"
    source_dir = TESTCASE_DIR.parent / "Project_CodeNet" / "data" / problem_id / "C++"
    problem_dir = TESTCASE_DIR / problem_id
    manifest = load_manifest(problem_id)
    if not manifest or not manifest.get("testcases"):
        return 0, 0, 0, 0
    if not metadata_path.is_file():
        return 0, 0, 0, 0

    wrong: list[tuple[str, str]] = []
    with metadata_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            submission_id = (row.get("submission_id") or "").strip()
            status = (row.get("status") or "").strip().lower()
            source = source_dir / f"{submission_id}.cpp"
            if (
                submission_id
                and submission_id != reference_submission
                and status not in {"accepted", "compile error"}
                and source.is_file()
            ):
                wrong.append((submission_id, source.read_text(encoding="utf-8", errors="replace")))
            if len(wrong) >= 1:
                break
    if not wrong:
        return 0, 0, 0, 0

    invalid = 0
    detected = 0
    not_detected = 0
    for submission_id, code in wrong:
        compiled, temp_dir_name, _ = compile_reference(code, submission_id)
        if not compiled:
            continue
        try:
            passed_all = True
            for entry in manifest["testcases"]:
                if not entry.get("verified"):
                    continue
                case_id = entry["id"]
                input_path = problem_dir / f"{case_id}.in"
                output_path = problem_dir / f"{case_id}.out"
                if not input_path.is_file() or not output_path.is_file():
                    invalid += 1
                    continue
                try:
                    result = run_reference_with_retry(
                        temp_dir_name,
                        input_path.read_text(encoding="utf-8"),
                    )
                except ReferenceRunError:
                    invalid += 1
                    continue
                expected = output_path.read_text(encoding="utf-8")
                if (
                    result["return_code"] != 0
                    or normalized_output(result["stdout"]) != normalized_output(expected)
                ):
                    passed_all = False
            if passed_all:
                not_detected += 1
            else:
                detected += 1
        finally:
            shutil.rmtree(temp_dir_name, ignore_errors=True)
    return detected + not_detected, detected, not_detected, invalid


def process_problem(problem_id: str, seed: int, use_ai: bool) -> dict:
    description_path = TESTCASE_DIR.parent / "Project_CodeNet" / "problem_descriptions" / f"{problem_id}.html"
    description = parse_description(description_path)

    references = accepted_references(problem_id)
    if not references:
        return fail_manifest(problem_id, seed, "NO_VALID_REFERENCE", "No Accepted C++ submission with a source file")

    ai_analysis = None
    if use_ai:
        try:
            ai_analysis = analyze_specification(description["text"])
        except Exception:
            ai_analysis = None
    if ai_analysis and ai_analysis.get("insufficient_specification"):
        return fail_manifest(
            problem_id,
            seed,
            "INSUFFICIENT_SPECIFICATION",
            str(ai_analysis.get("reason") or "AI analysis marked the specification insufficient"),
        )

    if not description["sample_testcases"]:
        return fail_manifest(
            problem_id,
            seed,
            "INSUFFICIENT_SPECIFICATION",
            "No sample input/output pair is available and no safe deterministic format was inferred",
        )

    chosen = None
    temp_dir_name = ""
    compile_errors: list[str] = []
    for candidate in references[:8]:
        compiled, candidate_dir, error = compile_reference(candidate["code"], candidate["submission_id"])
        if compiled:
            chosen = candidate
            temp_dir_name = candidate_dir
            break
        compile_errors.append(f"{candidate['submission_id']}: {error[:300]}")
    if chosen is None:
        return fail_manifest(
            problem_id,
            seed,
            "NO_VALID_REFERENCE",
            "Accepted submissions failed to compile: " + " | ".join(compile_errors[:5]),
        )

    try:
        generated = DeterministicTestcaseGenerator(seed).generate(description, ai_analysis=ai_analysis)
        if not generated:
            return fail_manifest(
                problem_id,
                seed,
                "INSUFFICIENT_SPECIFICATION",
                "No valid integer input format could be inferred from the statement",
            )

        sample = description["sample_testcases"][0]
        try:
            sample_run = run_reference_with_retry(temp_dir_name, sample["stdin"])
        except ReferenceRunError as exc:
            return fail_manifest(
                problem_id,
                seed,
                "NO_VALID_REFERENCE",
                f"Reference {chosen['submission_id']} failed on sample input: {exc}",
            )
        if sample_run["return_code"] != 0:
            return fail_manifest(
                problem_id,
                seed,
                "NO_VALID_REFERENCE",
                f"Reference {chosen['submission_id']} failed on sample input",
            )
        if normalized_output(sample_run["stdout"]) != normalized_output(sample["stdout"]):
            return fail_manifest(
                problem_id,
                seed,
                "NO_VALID_REFERENCE",
                f"Reference {chosen['submission_id']} did not match the extracted sample output",
            )

        differential_candidates = []
        differential_temp_dirs = []
        for candidate in references:
            if candidate["submission_id"] == chosen["submission_id"]:
                continue
            compiled, candidate_dir, _ = compile_reference(candidate["code"], candidate["submission_id"])
            if compiled:
                differential_candidates.append((candidate, candidate_dir))
                differential_temp_dirs.append(candidate_dir)
            if len(differential_candidates) >= 2:
                break

        manifest = base_manifest(
            problem_id,
            status="COMPLETED",
            random_seed=seed,
            reference_submission=chosen["submission_id"],
        )
        if isinstance(ai_analysis, dict):
            manifest["ai_used"] = True
            manifest["ai_constraints_count"] = len(ai_analysis.get("constraints") or [])
            manifest["ai_edge_cases_count"] = len(ai_analysis.get("edge_cases") or [])
        else:
            manifest["ai_used"] = False
        entries = []
        verified = []
        rejected = 0
        for index, testcase in enumerate(generated, start=1):
            try:
                primary = run_reference_with_retry(temp_dir_name, testcase["stdin"])
            except ReferenceRunError as exc:
                entries.append(
                    {
                        "id": f"test_{index:03d}",
                        "type": testcase["type"],
                        "verified": False,
                        "source": "generated",
                        "reason": str(exc),
                    }
                )
                rejected += 1
                continue
            if primary["return_code"] != 0:
                entries.append(
                    {
                        "id": f"test_{index:03d}",
                        "type": testcase["type"],
                        "verified": False,
                        "source": "generated",
                        "reason": f"Reference exited with status {primary['return_code']}",
                    }
                )
                rejected += 1
                continue

            disagreement = False
            disagreement_detail = ""
            for other_candidate, other_dir in differential_candidates:
                try:
                    other = run_reference_with_retry(other_dir, testcase["stdin"])
                except ReferenceRunError as exc:
                    disagreement_detail = f"secondary reference {other_candidate['submission_id']}: {exc}"
                    disagreement = True
                    break
                if other["return_code"] != 0 or normalized_output(other["stdout"]) != normalized_output(primary["stdout"]):
                    disagreement_detail = f"secondary reference disagrees: {other_candidate['submission_id']}"
                    disagreement = True
                    break
            if disagreement:
                entries.append(
                    {
                        "id": f"test_{index:03d}",
                        "type": testcase["type"],
                        "verified": False,
                        "source": "generated",
                        "needs_review": True,
                        "reason": disagreement_detail,
                    }
                )
                rejected += 1
                continue

            entries.append(
                {
                    "id": f"test_{index:03d}",
                    "type": testcase["type"],
                    "verified": True,
                    "source": "generated",
                }
            )
            verified.append(
                {
                    "id": f"test_{index:03d}",
                    "type": testcase["type"],
                    "stdin": testcase["stdin"],
                    "stdout": primary["stdout"],
                }
            )

        manifest["testcases"] = entries
        manifest["total_testcases"] = len(generated)
        manifest["verified_testcases"] = len(verified)
        manifest["failed_testcases"] = rejected
        apply_quality_gate(manifest, len(verified))
        write_problem_files(problem_id, manifest, verified)
        return manifest
    finally:
        shutil.rmtree(temp_dir_name, ignore_errors=True)
        for differential_dir in locals().get("differential_temp_dirs", []):
            shutil.rmtree(differential_dir, ignore_errors=True)


def load_report(path: Path) -> dict:
    if path.is_file():
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                value.setdefault("problems", {})
                return value
        except (json.JSONDecodeError, OSError):
            pass
    return empty_report()


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate verified test cases for Project CodeNet C++ problems")
    parser.add_argument("--mode", choices=("all", "resume", "single", "retry-failed", "evaluate-pilot"), default="resume")
    parser.add_argument("--problem-id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of problems to process in this run")
    parser.add_argument("--pilot", action="store_true", help="Run a safe pilot limited to 50 problems")
    parser.add_argument("--use-ai", action="store_true", help="Use local Ollama for optional specification analysis")
    args = parser.parse_args()

    available, docker_detail = docker_available()
    if not available:
        print(f"ERROR: {docker_detail}", file=sys.stderr)
        return 2

    TESTCASE_DIR.mkdir(parents=True, exist_ok=True)
    report_path = TESTCASE_DIR / "generation_report.json"
    failed_problems_path = TESTCASE_DIR / "failed_problems.json"
    report = load_report(report_path)
    report.setdefault(
        "pilot_evaluation",
        {
            "wrong_submissions_tested": 0,
            "wrong_submissions_detected": 0,
            "wrong_submissions_not_detected": 0,
            "invalid_testcases": 0,
        },
    )
    if args.mode == "evaluate-pilot":
        report["pilot_evaluation"] = {
            "wrong_submissions_tested": 0,
            "wrong_submissions_detected": 0,
            "wrong_submissions_not_detected": 0,
            "invalid_testcases": 0,
        }

    if args.mode == "single":
        if not args.problem_id:
            print("ERROR: --problem-id is required in single mode", file=sys.stderr)
            return 2
        problem_ids = [args.problem_id]
    elif args.mode == "evaluate-pilot":
        problem_ids = [
            problem_dir.name
            for problem_dir in sorted(TESTCASE_DIR.iterdir())
            if problem_dir.is_dir()
            and (problem_dir / "manifest.json").is_file()
        ]
    elif args.mode == "retry-failed":
        problem_ids = []
        for problem_dir in sorted(TESTCASE_DIR.iterdir()):
            if not problem_dir.is_dir():
                continue
            manifest = load_manifest(problem_dir.name)
            if manifest and manifest.get("status") != "COMPLETED":
                problem_ids.append(problem_dir.name)
    else:
        problem_ids = list(iter_problem_ids())

    limit = 50 if args.pilot else args.limit
    if limit > 0:
        problem_ids = problem_ids[:limit]

    processed = 0
    for problem_id in problem_ids:
        if args.mode == "evaluate-pilot":
            manifest = load_manifest(problem_id)
            if not manifest:
                continue
            evaluated, detected, not_detected, invalid = evaluate_wrong_submission(
                problem_id,
                manifest.get("reference_submission", ""),
            )
            pilot = report["pilot_evaluation"]
            pilot["wrong_submissions_tested"] += evaluated
            pilot["wrong_submissions_detected"] += detected
            pilot["wrong_submissions_not_detected"] += not_detected
            pilot["invalid_testcases"] += invalid
            write_report(report, report_path)
            processed += 1
            print(
                f"{problem_id}: wrong_tested={evaluated} "
                f"detected={detected} not_detected={not_detected}"
            )
            continue
        if args.mode == "resume":
            manifest = load_manifest(problem_id)
            if manifest and manifest.get("status") == "COMPLETED":
                continue
        manifest = process_problem(problem_id, args.seed + processed, args.use_ai)
        if not any(case.get("verified") for case in manifest.get("testcases", [])):
            write_problem_files(problem_id, manifest, [])
        update_failed_problems(failed_problems_path, manifest)
        apply_manifest(report, manifest)
        if args.pilot or args.limit > 0:
            evaluated, detected, not_detected, invalid = evaluate_wrong_submission(
                problem_id,
                manifest.get("reference_submission", ""),
            )
            pilot = report["pilot_evaluation"]
            pilot["wrong_submissions_tested"] += evaluated
            pilot["wrong_submissions_detected"] += detected
            pilot["wrong_submissions_not_detected"] += not_detected
            pilot["invalid_testcases"] += invalid
        report["total_problems"] = len(report["problems"])
        write_report(report, report_path)
        processed += 1
        print(
            f"{problem_id}: {manifest['status']} "
            f"verified={manifest['verified_testcases']} "
            f"failed={manifest['failed_testcases']}"
        )

    write_report(report, report_path)
    print(
        f"Processed={processed} completed={report['completed_problems']} "
        f"partial={report['partial_problems']} failed={report['failed_problems']} "
        f"verified={report['total_testcases_verified']} report={report_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

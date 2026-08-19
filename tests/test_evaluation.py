from __future__ import annotations

import re
import tempfile
import unittest

from graphcontext import (
    BenchmarkPolicy,
    BenchmarkRunConfig,
    BenchmarkRunner,
    EngineResult,
    GraphWorkingSetPolicy,
    MockEngine,
    RetrievalOnlyPolicy,
    RulerStringMatchScorer,
    generate_ruler_variable_tracking,
)


class VariableLookupEngine(MockEngine):
    model_id = "graphcontext/variable-lookup-test"

    def __init__(self) -> None:
        self.reset_count = 0

    def reset_prompt_cache(self) -> None:
        self.reset_count += 1

    def generate(self, messages, *, max_tokens):
        del max_tokens
        question = next(message.content for message in reversed(messages) if message.role == "user")
        target = re.search(r"value (\d+)", question)
        known: set[str] = set()
        assignments: list[tuple[str, str]] = []
        for message in messages:
            matches = re.findall(
                r"VAR ([A-Z]{5}) = (?:VAR )?([A-Z]{5}|\d+)",
                message.content,
            )
            for left, right in matches:
                assignments.append((left, right))
        if target:
            known.update(left for left, right in assignments if right == target.group(1))
        changed = True
        while changed:
            before = len(known)
            known.update(left for left, right in assignments if right in known)
            changed = len(known) != before
        text = " ".join(sorted(known))
        input_tokens = self.count_prompt_tokens(messages)
        return EngineResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=self.count_tokens(text),
            prefill_tokens=input_tokens,
            cache_hit_tokens=0,
            latency_seconds=0.001,
            time_to_first_token_seconds=0.001,
        )


class EvaluationTests(unittest.TestCase):
    def test_generator_is_deterministic_and_tracks_evidence(self) -> None:
        first = generate_ruler_variable_tracking(
            num_samples=2,
            history_records=24,
            num_hops=3,
            seed=7,
        )
        second = generate_ruler_variable_tracking(
            num_samples=2,
            history_records=24,
            num_hops=3,
            seed=7,
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first[0].references), 4)
        self.assertEqual(len(first[0].evidence_session_ids), 4)

    def test_scorer_reports_reference_recall(self) -> None:
        scorer = RulerStringMatchScorer()
        self.assertEqual(scorer.score("alpha", ("alpha", "beta")), 0.5)
        self.assertEqual(scorer.score("beta alpha", ("alpha", "beta")), 1.0)

    def test_runner_isolates_policies_and_reports_tradeoff(self) -> None:
        engine = VariableLookupEngine()
        examples = generate_ruler_variable_tracking(
            num_samples=2,
            history_records=24,
            num_hops=3,
            seed=11,
        )
        policies = (
            BenchmarkPolicy("retrieval", RetrievalOnlyPolicy()),
            BenchmarkPolicy("graph", GraphWorkingSetPolicy(max_hops=3)),
        )
        with tempfile.TemporaryDirectory() as directory:
            result = BenchmarkRunner(
                engine=engine,
                policies=policies,
                config=BenchmarkRunConfig(
                    working_set_tokens=256,
                    page_tokens=64,
                    max_output_tokens=16,
                    warmup_engine=False,
                ),
            ).run(examples, storage_path=directory)
        self.assertEqual(engine.reset_count, len(examples) * len(policies))
        self.assertEqual(result["example_count"], 2)
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(result["policies"]["graph"]["evidence_recall_all"], 1.0)
        self.assertLess(
            result["policies"]["graph"]["mean_active_prompt_tokens"],
            result["policies"]["retrieval"]["mean_active_prompt_tokens"],
        )

    def test_invalid_generator_dimensions_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_ruler_variable_tracking(history_records=3, num_hops=4)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import tempfile
import unittest

from graphcontext import ContextPage, GraphContext, GraphWorkingSetPolicy, MockEngine, PageKind
from graphcontext.page import SourceSpan
from graphcontext.store import ContextStore


class FramedMockEngine(MockEngine):
    def count_prompt_tokens(self, messages):
        return super().count_prompt_tokens(messages) + 8


class RuntimeTests(unittest.TestCase):
    def test_page_identity_is_stable_and_dependencies_are_deduplicated(self) -> None:
        kwargs = {
            "stream_id": "stream",
            "ordinal": 0,
            "kind": PageKind.DOCUMENT,
            "text": "alpha beta",
            "token_count": 2,
            "source_span": SourceSpan(0, 10),
            "dependencies": ("parent", "parent"),
        }
        first = ContextPage.create(**kwargs)
        second = ContextPage.create(**kwargs)
        self.assertEqual(first.id, second.id)
        self.assertEqual(first.dependencies, ("parent",))

    def test_store_verifies_content_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = ContextStore(directory)
            branch = store.create_branch()
            page = ContextPage.create(
                stream_id="stream",
                ordinal=0,
                kind=PageKind.DOCUMENT,
                text="original",
                token_count=1,
                source_span=SourceSpan(0, 8),
            )
            store.append_pages(branch, ((page, "original"),))
            blob = store.blob_root / page.content_hash[:2] / f"{page.content_hash}.blob"
            blob.write_text("corrupt", encoding="utf-8")
            with self.assertRaises(OSError):
                store.read_text(page)
            store.close()

    def test_snapshot_forks_share_prefix_and_isolate_appends(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            vm = GraphContext(engine=MockEngine(), storage_path=directory, working_set_tokens=64)
            prefix = vm.append("shared prefix")
            snapshot = vm.snapshot()
            left = snapshot.fork()
            right = snapshot.fork()
            left.append("left only")
            right.append("right only")
            self.assertEqual(vm.store.branch_pages(left.branch_id)[0].id, prefix[0])
            self.assertNotEqual(
                vm.store.branch_pages(left.branch_id)[-1].id,
                vm.store.branch_pages(right.branch_id)[-1].id,
            )
            vm.close()

    def test_closing_child_does_not_close_shared_store(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            vm = GraphContext(engine=MockEngine(), storage_path=directory)
            child = vm.snapshot().fork()
            child.close()
            vm.append("parent remains usable")
            self.assertEqual(len(vm.search("parent remains usable")), 1)
            vm.close()

    def test_generation_enforces_formatted_prompt_budget_and_records_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            vm = GraphContext(
                engine=FramedMockEngine(),
                storage_path=directory,
                working_set_tokens=32,
                page_tokens=8,
                policy=GraphWorkingSetPolicy(max_hops=2),
            )
            vm.append({"role": "system", "content": "Use memory."})
            vm.append("anchor bridge")
            vm.append("bridge answer")
            vm.generate("anchor", max_tokens=4)
            self.assertIsNotNone(vm.last_generation)
            assert vm.last_generation is not None
            self.assertLessEqual(vm.last_generation.formatted_prompt_tokens, 32)
            self.assertEqual(vm.inspect().event_counts["generation_completed"], 1)
            vm.close()

    def test_unknown_dependency_and_pin_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            vm = GraphContext(engine=MockEngine(), storage_path=directory)
            with self.assertRaises(KeyError):
                vm.append("bad", dependencies=("missing",))
            with self.assertRaises(KeyError):
                vm.generate("question", pinned_page_ids=("missing",))
            vm.close()

    def test_search_is_branch_scoped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            vm = GraphContext(engine=MockEngine(), storage_path=directory)
            snapshot = vm.snapshot()
            left = snapshot.fork()
            right = snapshot.fork()
            left.append("private_left_token")
            right.append("private_right_token")
            self.assertEqual(len(left.search("private_left_token")), 1)
            self.assertEqual(right.search("private_left_token"), ())
            vm.close()


if __name__ == "__main__":
    unittest.main()

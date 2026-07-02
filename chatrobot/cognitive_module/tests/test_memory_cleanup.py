import unittest
import time

import cognitive_module.main as main
import cognitive_module.orchestration.chat_graph as chat_graph_module


class FakeMemoryService:
    def __init__(self):
        self.records = [
            {"id": "low-1", "content": "好的", "memory_type": "other", "metadata": {}},
            {"id": "dup-1", "content": "用户喜欢听川剧", "memory_type": "preference", "metadata": {}},
            {"id": "dup-2", "content": "用户喜欢听川剧", "memory_type": "preference", "metadata": {}},
            {"id": "like-apple", "content": "用户喜欢苹果", "memory_type": "preference", "metadata": {}},
            {"id": "dislike-apple", "content": "用户不喜欢苹果", "memory_type": "preference", "metadata": {}},
        ]

    def list_memories(self, user_id, limit=50):
        return list(self.records[:limit])

    def delete_memory(self, user_id, memory_id):
        before = len(self.records)
        self.records = [item for item in self.records if item["id"] != memory_id]
        return {"ok": len(self.records) < before, "memory_id": memory_id}

    def health_check(self):
        return {"ok": True, "mode": "fake", "degraded": False}


class MemoryCleanupTest(unittest.TestCase):
    def setUp(self):
        self.old_mem0 = main.chat_graph._mem0
        self.old_enabled = main.MEMORY_CLEANUP_ENABLED
        self.old_enabled_module = chat_graph_module.MEMORY_CLEANUP_ENABLED
        self.old_delete_conflicts = main.MEMORY_CLEANUP_DELETE_CONFLICTS
        self.old_delete_conflicts_module = chat_graph_module.MEMORY_CLEANUP_DELETE_CONFLICTS
        self.old_max_delete = main.MEMORY_CLEANUP_MAX_DELETE
        self.old_max_delete_module = chat_graph_module.MEMORY_CLEANUP_MAX_DELETE
        main.chat_graph._mem0 = FakeMemoryService()
        main.chat_graph._memory_cleanup_running.clear()
        main.MEMORY_CLEANUP_ENABLED = True
        chat_graph_module.MEMORY_CLEANUP_ENABLED = True
        main.MEMORY_CLEANUP_DELETE_CONFLICTS = False
        chat_graph_module.MEMORY_CLEANUP_DELETE_CONFLICTS = False
        main.MEMORY_CLEANUP_MAX_DELETE = 20
        chat_graph_module.MEMORY_CLEANUP_MAX_DELETE = 20

    def tearDown(self):
        main.chat_graph._mem0 = self.old_mem0
        main.chat_graph._memory_cleanup_running.clear()
        main.MEMORY_CLEANUP_ENABLED = self.old_enabled
        chat_graph_module.MEMORY_CLEANUP_ENABLED = self.old_enabled_module
        main.MEMORY_CLEANUP_DELETE_CONFLICTS = self.old_delete_conflicts
        chat_graph_module.MEMORY_CLEANUP_DELETE_CONFLICTS = self.old_delete_conflicts_module
        main.MEMORY_CLEANUP_MAX_DELETE = self.old_max_delete
        chat_graph_module.MEMORY_CLEANUP_MAX_DELETE = self.old_max_delete_module

    def test_cleanup_dry_run_does_not_delete(self):
        out = main.chat_graph.cleanup_long_term_memories("wangca", dry_run=True)
        self.assertTrue(out["ok"])
        self.assertEqual(out["mode"], "dry_run")
        self.assertEqual(out["deleted"], 0)
        self.assertEqual(out["candidate_count"], 2)
        self.assertEqual(len(main.chat_graph._mem0.records), 5)
        self.assertEqual(out["conflict_count"], 1)

    def test_cleanup_deletes_low_value_and_duplicate_only(self):
        out = main.chat_graph.cleanup_long_term_memories("wangca", dry_run=False)
        self.assertTrue(out["ok"])
        self.assertEqual(out["mode"], "auto_delete")
        self.assertEqual(out["deleted"], 2)
        remaining_ids = {item["id"] for item in main.chat_graph._mem0.records}
        self.assertNotIn("low-1", remaining_ids)
        self.assertNotIn("dup-2", remaining_ids)
        self.assertIn("like-apple", remaining_ids)
        self.assertIn("dislike-apple", remaining_ids)

    def test_memory_cleanup_node_adds_state_result(self):
        state = main.chat_graph._init_run_state("wangca", "你好", None)
        out = main.chat_graph._memory_cleanup_node(state)
        self.assertIn("memory_cleanup", out)
        self.assertEqual(out["memory_cleanup"]["mode"], "auto_delete_async")
        self.assertIn(out["memory_cleanup"]["status"], {"queued", "already_running"})
        for _ in range(50):
            remaining_ids = {item["id"] for item in main.chat_graph._mem0.records}
            if "low-1" not in remaining_ids and "dup-2" not in remaining_ids:
                break
            time.sleep(0.02)
        self.assertNotIn("low-1", remaining_ids)
        self.assertNotIn("dup-2", remaining_ids)
        self.assertIn("memory_cleanup", out["route"])


if __name__ == "__main__":
    unittest.main()

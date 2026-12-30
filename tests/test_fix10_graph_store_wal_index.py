"""
Non-mocked milestone tests for Fix #10:
  - ArisGraphStore enables SQLite WAL mode, synchronous=NORMAL, busy_timeout=5000, foreign_keys=ON
  - session() batches nested writes into a single commit on outermost exit and rolls back on error
  - find_entity_by_name uses expression index idx_ent_name_lower (no full table scan)
"""

import pytest

from aris.memory.graph_store import ArisGraphStore, EntityNode


def test_graph_store_wal_and_expression_index(tmp_path):
    db_path = tmp_path / "wal_idx.sqlite3"
    gs = ArisGraphStore(db_path)

    with gs._get_connection() as conn:
        jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
        sync = conn.execute("PRAGMA synchronous").fetchone()[0]
        bt = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        plan = conn.execute(
            "EXPLAIN QUERY PLAN SELECT * FROM entities WHERE LOWER(name) = LOWER(?) LIMIT 1",
            ("Alan Turing",),
        ).fetchall()

    assert str(jm).lower() == "wal"
    assert int(sync) == 1
    assert int(bt) == 5000
    assert int(fk) == 1
    plan_text = " ".join(str(r[-1]) for r in plan)
    assert "idx_ent_name_lower" in plan_text

    gs.add_entity(EntityNode(id="turing", name="Alan Turing", entity_type="verified"))
    found = gs.find_entity_by_name("  alan turing ")
    assert found is not None and found.id == "turing"


def test_graph_store_session_batches_and_rolls_back(tmp_path):
    db_path = tmp_path / "session_tx.sqlite3"
    gs = ArisGraphStore(db_path)
    reader = ArisGraphStore(db_path)

    # Batched nested session: uncommitted until outermost exit, then committed atomically
    with gs.session():
        gs.add_entity(EntityNode(id="e1", name="Entity One"))
        with gs.session():
            gs.add_entity(EntityNode(id="e2", name="Entity Two"))
        # While still inside outer session, external reader must not see uncommitted rows
        assert reader.get_entity("e1") is None
        assert reader.get_entity("e2") is None

    assert reader.get_entity("e1") is not None
    assert reader.get_entity("e2") is not None

    # Exception inside session rolls back all writes in that session
    with pytest.raises(RuntimeError, match="abort"):
        with gs.session():
            gs.add_entity(EntityNode(id="e3", name="Entity Three"))
            raise RuntimeError("abort")

    assert reader.get_entity("e3") is None
    assert gs._session_depth == 0

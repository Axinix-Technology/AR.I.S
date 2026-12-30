"""
AR.I.S — Persistent Neuro-Symbolic Graph Store (2026 Production Grade)
Handles indexed SQLite persistence and sub-millisecond multi-hop graph path exploration.
"""

from __future__ import annotations
import sqlite3
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional, Dict, Set, Tuple
from collections import deque

from ..config import MODELS_DIR
from .schema import EntityNode, RelationEdge, GraphPath


class ArisGraphStore:
    """
    High-performance Knowledge Graph store combining relational storage
    with fast multi-hop path traversal and re-entrant connection pooling.
    """

    def __init__(self, db_path: Optional[Path] = None, persistent_connection: bool = False):
        if db_path is None:
            db_dir = MODELS_DIR / "memory"
            db_dir.mkdir(parents=True, exist_ok=True)
            db_path = db_dir / "knowledge_graph.sqlite3"

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._persistent = persistent_connection
        self._session_depth = 0
        if self._persistent:
            self._conn = self._open_raw_connection()
        self._init_db()

    def _open_raw_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def close(self) -> None:
        """Closes any persistent SQLite connection cleanly."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None
            self._persistent = False

    def __enter__(self) -> ArisGraphStore:
        with self._lock:
            if self._conn is None:
                self._conn = self._open_raw_connection()
            self._persistent = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @contextmanager
    def session(self):
        """
        Reuses a single SQLite connection across a multi-query unit of work (zero per-call
        open/close churn and batched transaction commit on outermost exit), while still
        releasing the Windows file lock on exit when not opened in persistent mode.
        """
        with self._lock:
            created_here = self._conn is None
            if created_here:
                self._conn = self._open_raw_connection()
            self._session_depth += 1
            try:
                yield self._conn
            except BaseException:
                if self._session_depth == 1 and self._conn is not None:
                    try:
                        self._conn.rollback()
                    except sqlite3.Error:
                        pass
                raise
            else:
                if self._session_depth == 1 and self._conn is not None:
                    self._conn.commit()
            finally:
                self._session_depth -= 1
                if created_here and not self._persistent and self._session_depth == 0 and self._conn is not None:
                    try:
                        self._conn.close()
                    finally:
                        self._conn = None

    @contextmanager
    def _get_connection(self):
        with self._lock:
            if self._conn is not None:
                yield self._conn
            else:
                conn = self._open_raw_connection()
                try:
                    yield conn
                finally:
                    conn.close()

    def _init_db(self):
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS entities (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    entity_type TEXT DEFAULT 'concept',
                    description TEXT DEFAULT '',
                    embedding TEXT DEFAULT NULL,
                    access_count INTEGER DEFAULT 0,
                    created_at REAL NOT NULL
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS relations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    weight REAL DEFAULT 1.0,
                    snippet TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    FOREIGN KEY(source_id) REFERENCES entities(id),
                    FOREIGN KEY(target_id) REFERENCES entities(id)
                )
            """)
            cur.execute("CREATE INDEX IF NOT EXISTS idx_ent_name ON entities(name)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_ent_name_lower ON entities(LOWER(name))")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_rel_src ON relations(source_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_rel_tgt ON relations(target_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_rel_pred ON relations(predicate)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_rel_pair ON relations(source_id, target_id)")
            conn.commit()

    def add_entity(self, entity: EntityNode):
        """Inserts or updates an entity node in the graph."""
        emb_json = json.dumps(entity.embedding) if entity.embedding is not None else None
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO entities (id, name, entity_type, description, embedding, access_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    entity_type=excluded.entity_type,
                    description=excluded.description,
                    embedding=COALESCE(excluded.embedding, entities.embedding),
                    access_count=entities.access_count + 1
            """, (entity.id, entity.name, entity.entity_type, entity.description, emb_json, entity.access_count, entity.created_at))
            if self._session_depth == 0:
                conn.commit()

    def add_relation(self, relation: RelationEdge):
        """Inserts or updates a directed relation edge (deduplicates exact source/predicate/target)."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT id, weight FROM relations WHERE source_id = ? AND predicate = ? AND target_id = ? LIMIT 1",
                (relation.source_id, relation.predicate, relation.target_id),
            )
            existing = cur.fetchone()
            if existing is not None:
                cur.execute(
                    "UPDATE relations SET weight = ?, snippet = ?, created_at = ? WHERE id = ?",
                    (max(float(existing["weight"]), float(relation.weight)), relation.snippet, relation.created_at, existing["id"]),
                )
            else:
                cur.execute("""
                    INSERT INTO relations (source_id, predicate, target_id, weight, snippet, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (relation.source_id, relation.predicate, relation.target_id, relation.weight, relation.snippet, relation.created_at))
            if self._session_depth == 0:
                conn.commit()

    @staticmethod
    def _row_to_entity(row: sqlite3.Row) -> EntityNode:
        emb = None
        if row["embedding"]:
            try:
                emb = json.loads(row["embedding"])
            except (json.JSONDecodeError, TypeError):
                emb = None
        return EntityNode(
            id=row["id"],
            name=row["name"],
            entity_type=row["entity_type"],
            description=row["description"],
            embedding=emb,
            access_count=row["access_count"],
            created_at=row["created_at"],
        )

    def get_entity(self, entity_id: str) -> Optional[EntityNode]:
        """Retrieves an entity node by its unique identifier."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM entities WHERE id = ?", (entity_id,))
            row = cur.fetchone()
            return self._row_to_entity(row) if row else None

    def find_entity_by_name(self, name: str) -> Optional[EntityNode]:
        """Looks up an entity by name (case-insensitive exact match)."""
        if not isinstance(name, str) or not name.strip():
            return None
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM entities WHERE LOWER(name) = LOWER(?) LIMIT 1", (name.strip(),))
            row = cur.fetchone()
            return self._row_to_entity(row) if row else None

    def get_out_edges(self, source_id: str) -> List[RelationEdge]:
        """Returns all outgoing relations from a given entity."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM relations WHERE source_id = ?", (source_id,))
            edges = []
            for r in cur.fetchall():
                edges.append(RelationEdge(
                    source_id=r["source_id"],
                    predicate=r["predicate"],
                    target_id=r["target_id"],
                    weight=r["weight"],
                    snippet=r["snippet"],
                    created_at=r["created_at"],
                ))
            return edges

    def get_in_edges(self, target_id: str) -> List[RelationEdge]:
        """Returns all incoming relations into a given entity."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM relations WHERE target_id = ?", (target_id,))
            edges = []
            for r in cur.fetchall():
                edges.append(RelationEdge(
                    source_id=r["source_id"],
                    predicate=r["predicate"],
                    target_id=r["target_id"],
                    weight=r["weight"],
                    snippet=r["snippet"],
                    created_at=r["created_at"],
                ))
            return edges

    def get_degree_maps(self) -> Tuple[Dict[str, int], Dict[str, int]]:
        """
        Computes out-degree and in-degree counts for all entities in two indexed SQL GROUP BY
        queries inside a single connection (eliminating O(N) N+1 edge queries during retrieval
        and knowledge-gap analysis).
        """
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT source_id, COUNT(*) AS cnt FROM relations GROUP BY source_id")
            out_deg = {r["source_id"]: int(r["cnt"]) for r in cur.fetchall()}
            cur.execute("SELECT target_id, COUNT(*) AS cnt FROM relations GROUP BY target_id")
            in_deg = {r["target_id"]: int(r["cnt"]) for r in cur.fetchall()}
        return out_deg, in_deg

    def find_paths(self, source_id: str, target_id: str, max_depth: int = 3, max_paths: int = 50) -> List[GraphPath]:
        """
        Executes cycle-safe BFS to discover multi-hop reasoning paths connecting source_id
        to target_id within max_depth hops using a single SQLite session and bounded `max_paths`.
        """
        if max_paths <= 0 or max_depth < 0:
            return []
        with self.session():
            if source_id == target_id:
                src_node = self.get_entity(source_id)
                if src_node is None:
                    return []
                return [GraphPath(nodes=[src_node], edges=[], score=1.0)]

            results: List[GraphPath] = []
            src_node = self.get_entity(source_id)
            if not src_node:
                return results

            node_cache: Dict[str, Optional[EntityNode]] = {source_id: src_node}
            edge_cache: Dict[str, List[RelationEdge]] = {}
            queue = deque([(source_id, [src_node], [], 0)])

            while queue and len(results) < max_paths:
                curr_id, curr_nodes, curr_edges, depth = queue.popleft()
                if depth >= max_depth:
                    continue

                if curr_id not in edge_cache:
                    edge_cache[curr_id] = self.get_out_edges(curr_id)
                for edge in edge_cache[curr_id]:
                    if len(results) >= max_paths:
                        break
                    nxt_id = edge.target_id
                    if any(n.id == nxt_id for n in curr_nodes):
                        continue

                    if nxt_id not in node_cache:
                        node_cache[nxt_id] = self.get_entity(nxt_id)
                    nxt_node = node_cache[nxt_id]
                    if not nxt_node:
                        continue

                    new_nodes = curr_nodes + [nxt_node]
                    new_edges = curr_edges + [edge]

                    if nxt_id == target_id:
                        score = 1.0 / (len(new_edges) + 0.1)
                        results.append(GraphPath(nodes=new_nodes, edges=new_edges, score=score))
                    else:
                        queue.append((nxt_id, new_nodes, new_edges, depth + 1))

            results.sort(key=lambda p: p.score, reverse=True)
            return results

    def explore_subgraph(
        self,
        seed_ids: List[str],
        max_hops: int = 2,
        max_paths: int = 10,
    ) -> List[GraphPath]:
        """
        Expands around a set of seed entities using fair round-robin per-seed BFS inside a
        single reused SQLite session so `seed_ids[0]` can never starve subsequent seeds.
        """
        if not seed_ids or max_paths <= 0 or max_hops <= 0:
            return []
        paths: List[GraphPath] = []
        with self.session():
            node_cache: Dict[str, Optional[EntityNode]] = {}
            edge_cache: Dict[str, List[RelationEdge]] = {}
            seed_queues: List[deque] = []

            for s_id in seed_ids:
                if s_id not in node_cache:
                    node_cache[s_id] = self.get_entity(s_id)
                s_node = node_cache[s_id]
                if s_node:
                    seed_queues.append(deque([(s_id, [s_node], [], 0)]))

            # Round-robin expansion across seeds so every seed contributes paths fairly
            active = True
            while active and len(paths) < max_paths:
                active = False
                for q in seed_queues:
                    if len(paths) >= max_paths:
                        break
                    if not q:
                        continue
                    active = True
                    curr_id, curr_nodes, curr_edges, depth = q.popleft()
                    if curr_edges:
                        paths.append(GraphPath(nodes=curr_nodes, edges=curr_edges, score=1.0 / (depth + 0.5)))
                        if len(paths) >= max_paths:
                            break
                    if depth >= max_hops:
                        continue
                    if curr_id not in edge_cache:
                        edge_cache[curr_id] = self.get_out_edges(curr_id)
                    for edge in edge_cache[curr_id]:
                        nxt_id = edge.target_id
                        if any(n.id == nxt_id for n in curr_nodes):
                            continue
                        if nxt_id not in node_cache:
                            node_cache[nxt_id] = self.get_entity(nxt_id)
                        nxt_node = node_cache[nxt_id]
                        if not nxt_node:
                            continue
                        q.append((nxt_id, curr_nodes + [nxt_node], curr_edges + [edge], depth + 1))

        paths.sort(key=lambda p: p.score, reverse=True)
        return paths[:max_paths]

    def get_all_entities(self) -> List[EntityNode]:
        """Returns all entities currently stored in the knowledge graph."""
        with self._get_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM entities")
            return [self._row_to_entity(r) for r in cur.fetchall()]

    def merge_from(self, other_db_path: Path) -> int:
        """
        Merges entities and relations from another team member's SQLite knowledge graph
        into this store without primary key collisions.
        """
        other_path = Path(other_db_path)
        if not other_path.exists():
            print(f"Warning: Source graph {other_path} not found.")
            return 0

        other_store = ArisGraphStore(db_path=other_path)
        other_entities = other_store.get_all_entities()
        with self.session():
            known_ids = {e.id for e in self.get_all_entities()}
            for ent in other_entities:
                self.add_entity(ent)
                known_ids.add(ent.id)

            rel_count = 0
            skipped_dangling = 0
            with other_store._get_connection() as conn_src:
                cur_src = conn_src.cursor()
                cur_src.execute("SELECT * FROM relations")
                for r in cur_src.fetchall():
                    if r["source_id"] not in known_ids or r["target_id"] not in known_ids:
                        skipped_dangling += 1
                        continue
                    rel = RelationEdge(
                        source_id=r["source_id"],
                        predicate=r["predicate"],
                        target_id=r["target_id"],
                        weight=r["weight"],
                        snippet=r["snippet"],
                        created_at=r["created_at"],
                    )
                    self.add_relation(rel)
                    rel_count += 1

        if skipped_dangling:
            print(f"  [Memory Merge Warning] Skipped {skipped_dangling} dangling relation(s) with missing entities.")
        print(f"[Memory Merged] Successfully integrated {len(other_entities)} entities and {rel_count} relations from {other_path.name}")
        return len(other_entities)
"""
AR.I.S — Hybrid Neuro-Symbolic Graph Retriever (2026 Production Grade)
Pairs dense vector similarity with indexed multi-hop graph path exploration
using Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations
import math
from typing import List, Dict, Any, Optional, Tuple
import torch
import torch.nn.functional as F

from .schema import EntityNode, RelationEdge, GraphPath
from .graph_store import ArisGraphStore
from ..tokenizer.bpe_tokenizer import ArisTokenizer
from ..models.aris_lm import ArisLM


class HybridGraphRetriever:
    """
    Hybrid Retriever integrating:
      1. Dense neural embeddings from ArisLM representations.
      2. Symbolic knowledge graph path exploration.
      3. Reciprocal Rank Fusion (RRF) for robust, un-hallucinated ranking.
    """

    def __init__(
        self,
        graph_store: ArisGraphStore,
        tokenizer: Optional[ArisTokenizer] = None,
        model: Optional[ArisLM] = None,
        device: Optional[torch.device] = None,
        rrf_k: int = 60,
    ):
        self.graph_store = graph_store
        self.tokenizer = tokenizer
        self.model = model
        self.device = device or torch.device("cpu")
        self.rrf_k = rrf_k

    def encode_text(self, text: str) -> Optional[List[float]]:
        """
        Derives contextual dense embedding representation from ArisLM's final transformer
        hidden states (falling back to tok_emb only if the model lacks encode_hidden).
        """
        if not self.tokenizer or not self.model or not isinstance(text, str) or not text.strip():
            return None

        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if not tokens:
            return None

        max_len = getattr(getattr(self.model, "config", None), "max_seq_len", 384)
        tokens = tokens[:max_len]

        was_training = getattr(self.model, "training", False)
        if hasattr(self.model, "eval"):
            self.model.eval()
        try:
            with torch.no_grad():
                token_tensor = torch.tensor([tokens], dtype=torch.long, device=self.device)
                if hasattr(self.model, "encode_hidden"):
                    embeds = self.model.encode_hidden(token_tensor)
                else:
                    embeds = self.model.tok_emb(token_tensor)
                pooled = embeds.mean(dim=1).squeeze(0)
                norm = torch.norm(pooled, p=2)
                if norm > 0:
                    pooled = pooled / norm
                return pooled.cpu().tolist()
        finally:
            if was_training and hasattr(self.model, "train"):
                self.model.train()

    @staticmethod
    def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        if len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        dense_weight: float = 1.0,
        symbolic_weight: float = 1.0,
    ) -> List[Tuple[EntityNode, List[GraphPath], float]]:
        """
        Executes hybrid retrieval:
          1. Computes dense similarity ranking.
          2. Computes symbolic matching and centrality ranking.
          3. Fuses ranks via Reciprocal Rank Fusion (RRF).
          4. Returns top entities alongside their active multi-hop reasoning paths.
        """
        if top_k <= 0 or not isinstance(query, str) or not query.strip():
            return []

        with self.graph_store.session():
            all_entities = self.graph_store.get_all_entities()
            if not all_entities:
                return []
            out_deg_map, _ = self.graph_store.get_degree_maps()

            query_emb = self.encode_text(query)
            # Prefix with a space and lowercase for symbolic BPE overlap so ByteLevel(add_prefix_space=False)
            # assigns identical subword IDs whether a concept appears at index 0 ("Turing") or mid-phrase ("Alan Turing").
            q_tokens = (
                set(self.tokenizer.encode(" " + query.strip().lower(), add_special_tokens=False))
                if self.tokenizer
                else set()
            )

            # 1. Vectorized Dense Scoring in PyTorch (single matrix-vector multiply instead of O(N) Python loops)
            dense_scores: List[Tuple[str, float]] = []
            dense_sim_map: Dict[str, float] = {}
            if query_emb:
                q_dim = len(query_emb)
                q_tensor = torch.tensor(query_emb, dtype=torch.float32)
                q_norm = float(torch.norm(q_tensor, p=2).item())
                valid_ids: List[str] = []
                valid_vecs: List[List[float]] = []
                for ent in all_entities:
                    if (
                        isinstance(ent.embedding, list)
                        and len(ent.embedding) == q_dim
                        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ent.embedding)
                    ):
                        valid_ids.append(ent.id)
                        valid_vecs.append(ent.embedding)
                    else:
                        dense_sim_map[ent.id] = 0.0

                if valid_vecs and q_norm > 0.0 and math.isfinite(q_norm):
                    q_unit = q_tensor / q_norm
                    mat = torch.tensor(valid_vecs, dtype=torch.float32)
                    finite_rows = torch.isfinite(mat).all(dim=1, keepdim=True)
                    safe_raw = torch.where(finite_rows, mat, torch.zeros_like(mat))
                    norms = torch.norm(safe_raw, p=2, dim=1, keepdim=True)
                    safe_mat = torch.where(
                        finite_rows & (norms > 0.0) & torch.isfinite(norms),
                        safe_raw / norms.clamp(min=1e-12),
                        torch.zeros_like(safe_raw),
                    )
                    sims = (safe_mat @ q_unit).tolist()
                    for e_id, sim in zip(valid_ids, sims):
                        dense_sim_map[e_id] = float(sim) if math.isfinite(sim) else 0.0
                else:
                    for e_id in valid_ids:
                        dense_sim_map[e_id] = 0.0

                dense_scores = [(ent.id, dense_sim_map.get(ent.id, 0.0)) for ent in all_entities]
                dense_scores.sort(key=lambda x: x[1], reverse=True)

            dense_rank: Dict[str, int] = {e_id: r for r, (e_id, _) in enumerate(dense_scores)}

            # 2. Symbolic Scoring (Query-to-entity-name & description overlap + precomputed degree centrality)
            # Measure overlap against BOTH entity name (so exact 1-word queries like "Turing" match
            # regardless of 80-char descriptions) AND full name+description surface.
            symbolic_scores: List[Tuple[str, float]] = []
            overlap_map: Dict[str, float] = {}
            for ent in all_entities:
                if self.tokenizer:
                    name_tokens = set(self.tokenizer.encode(f" {ent.name.strip().lower()}", add_special_tokens=False))
                    desc_tokens = set(self.tokenizer.encode(f" {(ent.name + ' ' + ent.description).strip().lower()}", add_special_tokens=False))
                    name_cov = len(q_tokens & name_tokens) / max(1, len(name_tokens)) if name_tokens else 0.0
                    q_cov = len(q_tokens & desc_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
                    desc_cov = len(q_tokens & desc_tokens) / max(1, len(desc_tokens)) if desc_tokens else 0.0
                    # High exact-name match OR balanced query+description coverage
                    overlap = max(name_cov * 0.9 if name_cov >= 0.5 else 0.0, desc_cov, q_cov * 0.5)
                else:
                    overlap = 0.0
                overlap_map[ent.id] = overlap
                centrality = math.log1p(ent.access_count + out_deg_map.get(ent.id, 0))
                sym_score = overlap * 2.0 + centrality * 0.1
                symbolic_scores.append((ent.id, sym_score))
            symbolic_scores.sort(key=lambda x: x[1], reverse=True)

            symbolic_rank: Dict[str, int] = {e_id: r for r, (e_id, _) in enumerate(symbolic_scores)}

            # 3. Reciprocal Rank Fusion (RRF) with minimum relevance gate
            rrf_scores: Dict[str, float] = {}
            entity_map = {e.id: e for e in all_entities}

            for ent_id in entity_map:
                if dense_sim_map.get(ent_id, 0.0) < 0.25 and overlap_map.get(ent_id, 0.0) < 0.15:
                    continue
                score = 0.0
                if ent_id in dense_rank:
                    score += dense_weight * (1.0 / (self.rrf_k + dense_rank[ent_id]))
                if ent_id in symbolic_rank:
                    score += symbolic_weight * (1.0 / (self.rrf_k + symbolic_rank[ent_id]))
                rrf_scores[ent_id] = score

            # Top-K Entities
            sorted_ids = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:top_k]

            results = []
            for ent_id in sorted_ids:
                ent = entity_map[ent_id]
                paths = self.graph_store.explore_subgraph([ent_id], max_hops=2, max_paths=3)
                results.append((ent, paths, rrf_scores[ent_id]))

        return results

    def build_context_narrative(self, query: str, top_k: int = 3) -> str:
        """
        Builds a structured factual context narrative from hybrid retrieval
        suitable for feeding directly into ArisLM's prompt context.
        """
        results = self.retrieve(query, top_k=top_k)
        if not results:
            return ""

        context_lines: List[str] = []
        for ent, paths, _ in results:
            ent_summary = f"- [{ent.name}]: {ent.description}".strip() if ent.description else f"- [{ent.name}]"
            context_lines.append(ent_summary)
            for path in paths:
                p_text = path.format_factual_narrative()
                if p_text:
                    context_lines.append(f"  * Relational path: {p_text}")

        return "\n".join(context_lines)


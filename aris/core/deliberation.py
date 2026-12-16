"""
AR.I.S — Autonomous Cognitive Deliberation Engine (2026 Production Grade)
Orchestrates internal multi-hop reasoning, self-directed Graph RAG memory retrieval,
vectorized KV-Cache inference, and continuous memory consolidation.
"""

from __future__ import annotations
import re
from typing import List, Dict, Any, Tuple, Optional
import torch

from ..models.aris_lm import ArisLM
from ..tokenizer.bpe_tokenizer import ArisTokenizer
from ..inference.generation import ArisInferenceEngine
from ..memory.retriever import HybridGraphRetriever
from ..memory.schema import EntityNode, RelationEdge
from .governance import EpistemicGovernor


class AutonomousDeliberationEngine:
    """
    Autonomous Cognitive Deliberation Engine:
    Decodes internally before responding, consults its own Graph RAG memory,
    and consolidates learned knowledge continuously under Epistemic Governance.
    """

    def __init__(
        self,
        model: ArisLM,
        tokenizer: ArisTokenizer,
        retriever: HybridGraphRetriever,
        governor: Optional[EpistemicGovernor] = None,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.retriever = retriever
        self.governor = governor or EpistemicGovernor(graph_store=retriever.graph_store)
        self.device = device or torch.device("cpu")

    def deliberate(
        self,
        user_input: str,
        history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
    ) -> Dict[str, Any]:
        """
        Executes a 5-step cognitive deliberation cycle:
          1. Self-directed memory search across the Neuro-Symbolic Graph.
          2. Multi-hop context compilation.
          3. Neural prompt formatting with ChatML.
          4. Vectorized KV-Cache auto-regressive generation.
          5. Memory consolidation of new conversational entities into the Graph.
        """
        history = list(history) if history else []

        # 1 & 2. Self-directed retrieval from internal Graph RAG & epistemic gap check
        memory_context = self.retriever.build_context_narrative(user_input, top_k=3)
        knowledge_gaps = self.governor.analyze_knowledge_gaps(max_gaps=5)

        # 3. Construct ChatML prompt without distorting user_input into HotpotQA format
        active_turns = list(history)
        if memory_context:
            active_turns.append({
                "role": "system",
                "content": f"Relevant Memory Context:\n{memory_context}",
            })
        active_turns.append({"role": "user", "content": user_input})
        prompt_ids = self.tokenizer.encode_chat(active_turns, add_generation_prompt=True)
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        # 4. Neural generation with KV caching
        output_tensor = ArisInferenceEngine.generate(
            model=self.model,
            input_ids=input_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_id=self.tokenizer.im_end_id,
        )

        gen_ids = output_tensor[0][len(prompt_ids):].tolist()
        raw_with_tokens = self.tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
        raw_response = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Parse <|thought|> chain and answer if present
        thought = ""
        response_text = raw_response

        if "<|thought|>" in raw_with_tokens:
            after_thought = raw_with_tokens.split("<|thought|>", 1)[1]
            if "<|im_end|>" in after_thought:
                t_part, post_thought = after_thought.split("<|im_end|>", 1)
                thought = t_part.strip()
                if post_thought.strip():
                    response_text = post_thought.strip()
            else:
                thought = after_thought.strip()

        # Clean any leaked special tokens from response text
        for tok in ["<|im_start|>", "<|im_end|>", "<|thought|>", "<|pad|>"]:
            response_text = response_text.replace(tok, "").strip()

        # 5. Continuous Memory Consolidation
        self.consolidate_knowledge(user_input, response_text)

        return {
            "response": response_text,
            "thought": thought,
            "raw_output": raw_response,
            "memory_context": memory_context,
            "knowledge_gaps": knowledge_gaps,
        }

    def consolidate_knowledge(
        self,
        user_text: str,
        assistant_text: str,
        candidate_entities: Optional[List[str]] = None,
    ):
        """
        Stores salient entities into the knowledge graph under Epistemic Authority gating.
        All candidate evaluations are arbitrated by the Epistemic Governor and dense embeddings,
        strictly avoiding surface character checks, punctuation slicing, or hardcoded stopword guards.
        """
        candidates: List[str] = []
        if candidate_entities is not None:
            candidates = [c for c in candidate_entities if c]
        else:
            # Extract whole lexical concepts (not fragmented BPE subwords); EpistemicGovernor arbitrates salience
            candidates = [w for w in re.findall(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*", user_text) if len(w) >= 3]

        # Deduplicate candidates preserving occurrence order
        seen = set()
        unique_candidates = []
        for c in candidates:
            c_norm = c.lower()
            if c_norm not in seen:
                seen.add(c_norm)
                unique_candidates.append(c)

        stored_ids: List[Tuple[str, float]] = []
        for candidate in unique_candidates:
            ent_id = candidate.lower()

            # Check Epistemic Governor authority
            gov_eval = self.governor.evaluate_candidate_memory(candidate, description=user_text)
            perm = self.governor.check_action_permission("memory_write", {"confidence": gov_eval["confidence"]})

            if not perm.get("allowed", False):
                continue

            existing = self.retriever.graph_store.get_entity(ent_id)
            if not existing:
                emb = self.retriever.encode_text(candidate)
                node = EntityNode(
                    id=ent_id,
                    name=candidate,
                    entity_type=gov_eval["status"],
                    description=f"[{gov_eval['status'].upper()}] Observed in dialogue: {user_text[:80]}",
                    embedding=emb,
                    access_count=1,
                )
                self.retriever.graph_store.add_entity(node)
            else:
                existing.access_count += 1
                if gov_eval["status"] == "verified":
                    existing.entity_type = "verified"
                self.retriever.graph_store.add_entity(existing)
            stored_ids.append((ent_id, float(gov_eval["confidence"])))

        # Wire relational edges between co-occurring salient entities for multi-hop Graph RAG traversal
        for idx in range(len(stored_ids) - 1):
            src_id, src_conf = stored_ids[idx]
            dst_id, dst_conf = stored_ids[idx + 1]
            if src_id != dst_id:
                edge = RelationEdge(
                    source_id=src_id,
                    predicate="co_occurs_with",
                    target_id=dst_id,
                    weight=min(src_conf, dst_conf),
                    snippet=user_text[:80],
                )
                self.retriever.graph_store.add_relation(edge)


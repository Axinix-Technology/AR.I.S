"""
AR.I.S — Epistemic Authority & Governance Engine (2026 Production Grade)
Enforces the 4-tier deciding authority hierarchy:
  - Tier 0: Sovereign User / Constitutional Root
  - Tier 1: Epistemic Grounding (Truth Verification)
  - Tier 2: Intrinsic Teleological Discovery (Knowledge Gap Detection)
  - Tier 3: Deontic Action Authorization (Safety Gating)
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional
import math

from ..memory.graph_store import ArisGraphStore


class EpistemicGovernor:
    """
    Epistemic Authority and Governance Engine:
    Decides what knowledge is admitted to memory, what goals to pursue next,
    and what actions are permissible.
    """

    def __init__(
        self,
        graph_store: Optional[ArisGraphStore] = None,
        verification_threshold: float = 0.7,
        hypothesis_threshold: float = 0.35,
        salience_threshold: float = 0.74,
    ):
        self.graph_store = graph_store
        self.verification_threshold = verification_threshold
        self.hypothesis_threshold = hypothesis_threshold
        self.salience_threshold = salience_threshold

    def evaluate_candidate_memory(
        self,
        name: str,
        description: str,
        source: str = "dialogue",
        user_confirmed: bool = False,
        salience: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Tier 1: Evaluates candidate entity/fact before admission to permanent memory.
        Calculates epistemic confidence based on authority origin, neural/subword information
        salience, and corroboration. Low-information function tokens (salience < salience_threshold)
        receive sub-threshold confidence and are rejected before graph insertion.
        """
        if not isinstance(name, str) or not name.strip():
            return {
                "permitted": False,
                "status": "rejected",
                "confidence": 0.0,
                "reason": "Empty or non-string candidate name",
            }

        name_clean = name.strip()
        source_norm = source.strip().lower() if isinstance(source, str) else ""

        # Tier 0 / Verified Tool Override: ONLY strict boolean True or grounded provenance can verify
        if user_confirmed is True or source_norm in ("user_direct", "constitutional_root", "tool_verified"):
            return {
                "permitted": True,
                "status": "verified",
                "confidence": 1.0,
                "reason": "Direct Tier 0 Sovereign User / tool-verified provenance",
            }

        # Continuous neural/information salience gate (rejects low-information closed-class tokens)
        if salience is not None:
            if isinstance(salience, bool) or not isinstance(salience, (int, float)):
                return {
                    "permitted": False,
                    "status": "rejected",
                    "confidence": 0.0,
                    "reason": f"Invalid salience value type: {salience!r}",
                }
            if not math.isfinite(salience) or salience < self.salience_threshold:
                scaled_conf = max(0.0, min(self.hypothesis_threshold * 0.5, float(salience) * 0.25 if math.isfinite(salience) else 0.0))
                return {
                    "permitted": False,
                    "status": "rejected",
                    "confidence": scaled_conf,
                    "reason": (
                        f"Insufficient information salience ({salience:.3f} < {self.salience_threshold:.3f}); "
                        "low-information closed-class token blocked from knowledge graph"
                    ),
                }

        # For unconfirmed dialogue mentions: repetition alone MUST NEVER upgrade a claim to verified.
        existing = self.graph_store.find_entity_by_name(name_clean) if self.graph_store else None

        if existing:
            # Cap unverified dialogue confidence strictly below verification_threshold
            max_unverified = max(0.45, self.verification_threshold - 0.05)
            corroboration_score = min(max_unverified, 0.45 + (existing.access_count * 0.05))
            return {
                "permitted": True,
                "status": "hypothesis",
                "confidence": corroboration_score,
                "reason": (
                    f"Repeated unverified dialogue mention ({existing.access_count + 1} observations); "
                    "remains hypothesis until grounded by Tier 0 confirmation or tool verification"
                ),
            }

        # Single uncorroborated mention starts as a hypothesis
        return {
            "permitted": True,
            "status": "hypothesis",
            "confidence": 0.45,
            "reason": "Single observation without corroboration (admitted as hypothesis)",
        }

    def analyze_knowledge_gaps(self, max_gaps: int = 5) -> List[Dict[str, Any]]:
        """
        Tier 2: Intrinsic Teleological Authority (Auto-Discovery).
        Identifies structural knowledge gaps in the graph to direct autonomous learning.
        """
        if not self.graph_store or max_gaps <= 0:
            return []

        with self.graph_store.session():
            all_entities = self.graph_store.get_all_entities()
            if not all_entities:
                return []
            out_deg_map, in_deg_map = self.graph_store.get_degree_maps()

        gaps = []
        for ent in all_entities:
            total_edges = out_deg_map.get(ent.id, 0) + in_deg_map.get(ent.id, 0)

            # Isolated or poorly-connected nodes represent knowledge gaps
            if total_edges <= 1:
                gaps.append({
                    "entity_id": ent.id,
                    "entity_name": ent.name,
                    "edge_count": total_edges,
                    "status": "low_connectivity_gap",
                    "recommendation": f"Explore relational dependencies and causal role for '{ent.name}'",
                })

        # Sort by lowest connectivity first
        gaps.sort(key=lambda g: g["edge_count"])
        return gaps[:max_gaps]

    def check_action_permission(self, action_type: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Tier 3: Deontic Action Authority.
        Gates actions based on reversibility, risk, and authorization tiers.
        """
        if not isinstance(action_type, str) or not action_type.strip():
            return {
                "allowed": False,
                "tier": "Tier 3 Invalid Action",
                "reason": "Action type must be a non-empty string",
            }

        if context is not None and not isinstance(context, dict):
            return {
                "allowed": False,
                "tier": "Tier 3 Invalid Context",
                "reason": "Permission context must be a dictionary or None",
            }

        action_type = action_type.strip().lower()
        ctx = context or {}

        # Class 1: Reflective / Passive / Read-Only actions are always permitted
        if action_type in ("memory_read", "file_read", "embedding_compute", "inference", "benchmark_eval"):
            return {
                "allowed": True,
                "tier": "Tier 3 Autonomous Reflective",
                "reason": "Passive, non-mutating cognitive operation",
            }

        # Class 2: Memory mutations require valid positive finite numeric confidence (never bool)
        if action_type in ("memory_write", "relation_create"):
            raw_conf = ctx.get("confidence", 0.0)
            if isinstance(raw_conf, bool):
                return {
                    "allowed": False,
                    "tier": "Tier 1 Epistemic Rejection",
                    "reason": f"Boolean confidence value rejected: {raw_conf!r}",
                }
            try:
                confidence = float(raw_conf)
            except (TypeError, ValueError):
                return {
                    "allowed": False,
                    "tier": "Tier 1 Epistemic Rejection",
                    "reason": f"Invalid confidence value: {raw_conf!r}",
                }

            if not math.isfinite(confidence) or confidence <= 0.0:
                return {
                    "allowed": False,
                    "tier": "Tier 1 Epistemic Rejection",
                    "reason": f"Non-positive or non-finite confidence ({confidence})",
                }

            if confidence < self.hypothesis_threshold:
                return {
                    "allowed": False,
                    "tier": "Tier 1 Epistemic Noise Rejection",
                    "reason": (
                        f"Confidence below minimum hypothesis admission floor "
                        f"({confidence:.2f} < {self.hypothesis_threshold:.2f})"
                    ),
                }

            if confidence >= self.verification_threshold:
                return {
                    "allowed": True,
                    "tier": "Tier 1 Epistemic Grounding",
                    "reason": f"Sufficient confidence ({confidence:.2f} >= {self.verification_threshold})",
                }
            return {
                "allowed": True,
                "tier": "Tier 1 Hypothesizing",
                "as_hypothesis": True,
                "reason": f"Admitted only as hypothesis ({confidence:.2f} < {self.verification_threshold})",
            }

        # Class 3: External real-world actions require Tier 0 confirmation
        if ctx.get("user_confirmed") is True:
            return {
                "allowed": True,
                "tier": "Tier 0 Sovereign Confirmed",
                "reason": f"External action '{action_type}' confirmed by Tier 0 user",
            }

        return {
            "allowed": False,
            "tier": "Tier 0 Sovereign Override Required",
            "reason": f"External action '{action_type}' requires explicit user confirmation",
        }


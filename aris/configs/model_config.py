"""
AR.I.S — Modern LLM Configuration (2026 Architecture)
Purpose:
  Configurable hyperparameters for RoPE, GQA, SwiGLU, RMSNorm, and KV Caching.
  Optimized for CPU efficiency and scalable foundation pre-training.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field, fields, is_dataclass, asdict
from pathlib import Path
from typing import Optional, Dict, Any, Mapping, Tuple


@dataclass
class ArisConfig:
    # Vocabulary & Sequence
    vocab_size: int = 4096
    max_seq_len: int = 384
    
    # Model Dimensions (Gen 2 Cloud Architecture: ~24.6M parameters, 2x Doubling)
    embed_dim: int = 512
    num_layers: int = 8
    num_query_heads: int = 8
    num_kv_heads: int = 2          # GQA (4 query heads per KV head)
    ff_dim: Optional[int] = None   # SwiGLU intermediate dimension (default: 8/3 * embed_dim)
    tie_word_embeddings: bool = True  # Weight tying between tok_emb and lm_head
    
    # RoPE (Rotary Position Embeddings)
    rope_theta: float = 10000.0
    
    # Normalization & Regularization
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0           # Modern LLMs use 0.0 dropout during pretraining
    
    # Special Token IDs
    pad_token_id: int = 0
    unk_token_id: int = 1
    bos_token_id: int = 2
    eos_token_id: int = 3
    
    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {self.embed_dim}")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.num_query_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError(
                f"Head counts must be positive, got num_query_heads={self.num_query_heads}, num_kv_heads={self.num_kv_heads}"
            )
        if self.embed_dim % self.num_query_heads != 0:
            raise ValueError("embed_dim must be divisible by num_query_heads")
        if self.num_query_heads % self.num_kv_heads != 0:
            raise ValueError("num_query_heads must be divisible by num_kv_heads")
        if (self.embed_dim // self.num_query_heads) % 2 != 0:
            raise ValueError(
                f"head_dim ({self.embed_dim // self.num_query_heads}) must be even for RoPE"
            )
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be positive and finite, got {self.rope_theta}")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive and finite, got {self.rms_norm_eps}")
        if not math.isfinite(self.dropout) or not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")

        # SwiGLU standard dimension scaling: ~2/3 of 4x embed_dim rounded to multiple of 64
        if self.ff_dim is None:
            hidden = int(2 * (4 * self.embed_dim) / 3)
            self.ff_dim = ((hidden + 63) // 64) * 64
        if self.ff_dim <= 0:
            raise ValueError(f"ff_dim must be positive, got {self.ff_dim}")

    SUPPORTED_RUNGS: Tuple[str, ...] = ("small", "medium", "gen3", "large", "gen4", "pico")

    @classmethod
    def from_rung(cls, rung: str, vocab_size: Optional[int] = None, max_seq_len: Optional[int] = None) -> ArisConfig:
        """
        Standardized Model Rungs:
          - 'pico':           5.05M params   (d=256, L=4,  n_q=4,  n_kv=2, ff=704,  seq=384,   vocab=8,192)
          - 'small':          26.75M params  (d=512, L=8,  n_q=8,  n_kv=2, ff=1408, seq=384,   vocab=8,192)
          - 'medium'/'gen3':  63.59M params  (d=640, L=12, n_q=10, n_kv=2, ff=1792, seq=1,024, vocab=16,384)
          - 'large'/'gen4':   148.67M params (d=896, L=16, n_q=14, n_kv=2, ff=2432, seq=2,048, vocab=16,384)
        """
        rung_lower = rung.lower()
        if rung_lower in ("large", "gen4"):
            v_size = vocab_size if vocab_size is not None else 16384
            s_len = max_seq_len if max_seq_len is not None else 2048
            return cls(
                vocab_size=v_size,
                max_seq_len=s_len,
                embed_dim=896,
                num_layers=16,
                num_query_heads=14,
                num_kv_heads=2,
                ff_dim=2432,
                rope_theta=50000.0,
                tie_word_embeddings=True,
            )
        elif rung_lower in ("medium", "gen3"):
            v_size = vocab_size if vocab_size is not None else 16384
            s_len = max_seq_len if max_seq_len is not None else 1024
            return cls(
                vocab_size=v_size,
                max_seq_len=s_len,
                embed_dim=640,
                num_layers=12,
                num_query_heads=10,
                num_kv_heads=2,
                ff_dim=1792,
                rope_theta=25000.0,
                tie_word_embeddings=True,
            )
        elif rung_lower == "small":
            v_size = vocab_size if vocab_size is not None else 8192
            s_len = max_seq_len if max_seq_len is not None else 384
            return cls(
                vocab_size=v_size,
                max_seq_len=s_len,
                embed_dim=512,
                num_layers=8,
                num_query_heads=8,
                num_kv_heads=2,
                ff_dim=1408,
                rope_theta=10000.0,
                tie_word_embeddings=True,
            )
        elif rung_lower == "pico":
            v_size = vocab_size if vocab_size is not None else 8192
            s_len = max_seq_len if max_seq_len is not None else 384
            return cls(
                vocab_size=v_size,
                max_seq_len=s_len,
                embed_dim=256,
                num_layers=4,
                num_query_heads=4,
                num_kv_heads=2,
                ff_dim=704,
                rope_theta=10000.0,
                tie_word_embeddings=True,
            )
        else:
            raise ValueError(f"Unknown rung '{rung}'. Supported: {', '.join(cls.SUPPORTED_RUNGS)}.")

    @classmethod
    def from_dict(cls, cfg_dict: Mapping[str, Any]) -> ArisConfig:
        """
        Rebuilds a config from a serialized dict, keeping EVERY known architecture field
        (including rope_theta, rms_norm_eps, special token ids). Unknown keys are ignored so
        older/newer checkpoints stay loadable. Rebuilding with only a hand-picked subset of
        fields silently reverts e.g. gen3's rope_theta=25000 back to the 10000 default.
        """
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(cfg_dict).items() if k in known})

    @staticmethod
    def _coerce_cfg_dict(raw: Any) -> Dict[str, Any]:
        if is_dataclass(raw) and not isinstance(raw, type):
            return asdict(raw)
        if isinstance(raw, Mapping):
            return dict(raw)
        raise TypeError(f"Unsupported checkpoint config object type: {type(raw).__name__}")

    @classmethod
    def checkpoint_config_dict(cls, checkpoint: Mapping[str, Any]) -> Dict[str, Any]:
        """
        Returns the architecture dict stored in a checkpoint. Trainer checkpoints write both
        'config' and 'model_config'; older merged checkpoints wrote only 'model_config'.
        Raises KeyError if neither exists, or ValueError if both exist and disagree.
        """
        raw_cfg = checkpoint.get("config")
        raw_mcfg = checkpoint.get("model_config")
        if raw_cfg is None and raw_mcfg is None:
            raise KeyError("Checkpoint has neither 'config' nor 'model_config'; cannot rebuild ArisConfig.")
        if raw_cfg is not None and raw_mcfg is not None:
            d1 = cls._coerce_cfg_dict(raw_cfg)
            d2 = cls._coerce_cfg_dict(raw_mcfg)
            known = {f.name for f in fields(cls)}
            diffs = {
                k: (d1.get(k), d2.get(k))
                for k in (set(d1) | set(d2)) & known
                if d1.get(k) != d2.get(k)
            }
            if diffs:
                raise ValueError(f"Checkpoint 'config' and 'model_config' disagree on fields: {diffs}")
            return d1
        return cls._coerce_cfg_dict(raw_cfg if raw_cfg is not None else raw_mcfg)

    @classmethod
    def from_checkpoint(cls, checkpoint: Mapping[str, Any]) -> ArisConfig:
        """Rebuilds the exact architecture config stored in a loaded checkpoint dict."""
        return cls.from_dict(cls.checkpoint_config_dict(checkpoint))

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_query_heads

    def expected_param_count(self, tied_embeddings: Optional[bool] = None) -> int:
        """
        Derives exact parameter count mathematically from config architecture.
        Accounts for tied embeddings (tok_emb tied to lm_head).
        """
        if tied_embeddings is None:
            tied_embeddings = self.tie_word_embeddings
        head_dim = self.head_dim
        tok_emb_params = self.vocab_size * self.embed_dim
        lm_head_params = 0 if tied_embeddings else (self.vocab_size * self.embed_dim)
        norm_f_params = self.embed_dim

        # Per-block parameter calculation:
        # 1. attn_norm: embed_dim
        # 2. q_proj: embed_dim * (num_query_heads * head_dim)
        # 3. k_proj: embed_dim * (num_kv_heads * head_dim)
        # 4. v_proj: embed_dim * (num_kv_heads * head_dim)
        # 5. out_proj: (num_query_heads * head_dim) * embed_dim
        # 6. mlp_norm: embed_dim
        # 7. w_gate: embed_dim * ff_dim
        # 8. w_up: embed_dim * ff_dim
        # 9. w_down: ff_dim * embed_dim
        block_params = (
            self.embed_dim  # attn_norm
            + self.embed_dim * (self.num_query_heads * head_dim)  # q_proj
            + self.embed_dim * (self.num_kv_heads * head_dim)     # k_proj
            + self.embed_dim * (self.num_kv_heads * head_dim)     # v_proj
            + (self.num_query_heads * head_dim) * self.embed_dim  # out_proj
            + self.embed_dim  # mlp_norm
            + self.embed_dim * self.ff_dim  # w_gate
            + self.embed_dim * self.ff_dim  # w_up
            + self.ff_dim * self.embed_dim  # w_down
        )

        return tok_emb_params + lm_head_params + norm_f_params + (self.num_layers * block_params)

    def expected_state_dict_count(self) -> int:
        """
        Derives total serialized tensor element count in state_dict.
        When weights are tied, PyTorch stores both tok_emb.weight and lm_head.weight.
        """
        return self.expected_param_count(tied_embeddings=False)


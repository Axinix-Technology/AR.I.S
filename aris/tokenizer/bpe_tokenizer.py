"""
AR.I.S — Byte-Level BPE Neural Tokenizer (Production Grade)
Fixes Applied from Senior Audit:
  1. No fallback on 0: explicit None check with KeyError / ValueError.
  2. Exact round-trip fidelity: removed .strip() from decode().
  3. Batch decoding support: handles int, 1D List[int], and 2D List[List[int]].
  4. Structured ChatML Protocol (<|im_start|>, <|im_end|>).
"""

from __future__ import annotations
import re
from pathlib import Path
from typing import List, Optional, Union, Iterator, Dict, Any, Tuple, Set
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel, Digits, Sequence as PreTokenizerSequence
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


class ArisTokenizer:
    """
    Byte-Level BPE Tokenizer for AR.I.S with ChatML format and exact whitespace fidelity.
    """

    # AR.I.S Native Chat, Reasoning & Tool Tokens (synced with Tokenizer V3 IDs 0..16)
    SPECIAL_TOKENS = [
        "<|pad|>",
        "<|unk|>",
        "<|bos|>",
        "<|eos|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|thought|>",
        "<|thought_end|>",
        "<|tool_call|>",
        "<|tool_response|>",
        "<|tool_result|>",
        "<|tool_def|>",
        "<|plan|>",
        "<|endoftext|>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
    ]

    def __init__(self, tokenizer: Optional[Tokenizer] = None):
        if tokenizer is not None:
            self._tokenizer = tokenizer
        else:
            self._tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
            # Pre-tokenization contract (matches Tokenizer V3 and BACKLOG item 2):
            #  1. Digits(individual_digits=True): every digit becomes its own pre-token, so BPE
            #     can never merge multi-digit numbers into opaque chunks (keeps place-value
            #     arithmetic learnable for GSM8K / synthetic math).
            #  2. ByteLevel(add_prefix_space=False): byte-level coverage without injecting an
            #     artificial leading space before the first word of every text.
            self._tokenizer.pre_tokenizer = PreTokenizerSequence([
                Digits(individual_digits=True),
                ByteLevel(add_prefix_space=False),
            ])
            self._tokenizer.decoder = ByteLevelDecoder()
        self._special_cache_key: Optional[Tuple[Tuple[int, str], ...]] = None
        self._special_tokens_list: List[str] = []
        self._special_tokens_set: Set[str] = set()
        self._special_pattern: Optional[re.Pattern[str]] = None

    def get_token_id(self, token: str) -> int:
        """
        Safely retrieves token ID.
        Fixes Critical Bug 1: 0 is NOT treated as False. Explicitly checks for None.
        """
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise KeyError(f"Special token '{token}' is missing from the trained vocabulary.")
        return token_id

    @property
    def pad_id(self) -> int:
        return self.get_token_id("<|pad|>")

    @property
    def unk_id(self) -> int:
        return self.get_token_id("<|unk|>")

    @property
    def bos_id(self) -> int:
        return self.get_token_id("<|bos|>")

    @property
    def eos_id(self) -> int:
        return self.get_token_id("<|eos|>")

    @property
    def im_start_id(self) -> int:
        return self.get_token_id("<|im_start|>")

    @property
    def im_end_id(self) -> int:
        return self.get_token_id("<|im_end|>")

    def get_optional_token_id(self, token: str) -> Optional[int]:
        """Returns token ID if registered in the loaded tokenizer vocabulary, else None."""
        tid = self._tokenizer.token_to_id(token)
        return tid if tid is not None else None

    @property
    def thought_id(self) -> Optional[int]:
        return self.get_optional_token_id("<|thought|>")

    @property
    def thought_end_id(self) -> Optional[int]:
        return self.get_optional_token_id("<|thought_end|>")

    @property
    def tool_call_id(self) -> Optional[int]:
        return self.get_optional_token_id("<|tool_call|>")

    @property
    def tool_response_id(self) -> Optional[int]:
        return self.get_optional_token_id("<|tool_response|>")

    @property
    def tool_result_id(self) -> Optional[int]:
        return self.get_optional_token_id("<|tool_result|>")

    @property
    def tool_def_id(self) -> Optional[int]:
        return self.get_optional_token_id("<|tool_def|>")

    @property
    def plan_id(self) -> Optional[int]:
        return self.get_optional_token_id("<|plan|>")

    def _refresh_special_cache(self) -> None:
        decoder = self._tokenizer.get_added_tokens_decoder()
        key = tuple(sorted((tid, tok.content) for tid, tok in decoder.items() if getattr(tok, "special", False)))
        if key == self._special_cache_key:
            return
        tokens = [content for _, content in key if content]
        tokens_sorted = sorted(set(tokens), key=len, reverse=True)
        self._special_cache_key = key
        self._special_tokens_list = tokens_sorted
        self._special_tokens_set = set(tokens_sorted)
        if tokens_sorted:
            self._special_pattern = re.compile("(" + "|".join(re.escape(t) for t in tokens_sorted) + ")")
        else:
            self._special_pattern = None

    @property
    def registered_special_tokens(self) -> List[str]:
        """Returns all special token strings actually registered inside the loaded tokenizer."""
        self._refresh_special_cache()
        return list(self._special_tokens_list)

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def _encode_plain_segment(self, text: str, base_offset: int = 0) -> Tuple[List[int], List[Tuple[int, int]]]:
        """
        Encodes `text` as plain bytes/subwords WITHOUT emitting any registered special token ID
        and WITHOUT mutating text (no zero-width separator injection; 100% lossless round-trip).
        Splits any literal match of a registered special token into non-special sub-pieces.
        """
        self._refresh_special_cache()
        pattern = self._special_pattern
        if pattern is None or not text:
            if not text:
                return [], []
            enc = self._tokenizer.encode(text, add_special_tokens=False)
            return list(enc.ids), [(s + base_offset, e + base_offset) for s, e in enc.offsets]

        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        special_set = self._special_tokens_set
        cursor = base_offset
        for part in pattern.split(text):
            if not part:
                continue
            if part in special_set:
                if len(part) == 1:
                    # Single-char special token cannot be split further; map to unk_id safely.
                    ids.append(self.unk_id)
                    offsets.append((cursor, cursor + 1))
                else:
                    # Guard head char in case it is itself registered as a 1-char special token.
                    if part[0] in special_set:
                        ids.append(self.unk_id)
                        offsets.append((cursor, cursor + 1))
                    else:
                        head_enc = self._tokenizer.encode(part[0], add_special_tokens=False)
                        ids.extend(head_enc.ids)
                        offsets.extend((s + cursor, e + cursor) for s, e in head_enc.offsets)
                    tail_ids, tail_offs = self._encode_plain_segment(part[1:], base_offset=cursor + 1)
                    ids.extend(tail_ids)
                    offsets.extend(tail_offs)
            else:
                enc = self._tokenizer.encode(part, add_special_tokens=False)
                ids.extend(enc.ids)
                offsets.extend((s + cursor, e + cursor) for s, e in enc.offsets)
            cursor += len(part)
        return ids, offsets

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        allow_special: bool = False,
    ) -> List[int]:
        """
        Encodes string to token IDs preserving exact whitespace.
        By default (`allow_special=False`), literal special token strings inside `text`
        (e.g. `<|im_end|>`, `<|tool_call|>`, `<|endoftext|>`) are encoded as plain text
        so untrusted web/user/tool content can NEVER forge live control token IDs.
        Pass `allow_special=True` ONLY when intentionally encoding trusted protocol wrappers.
        """
        if not text:
            return []
        if allow_special:
            ids = list(self._tokenizer.encode(text, add_special_tokens=False).ids)
        else:
            ids, _ = self._encode_plain_segment(text, base_offset=0)
        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def encode_with_offsets(
        self,
        text: str,
        allow_special: bool = False,
    ) -> Tuple[List[int], List[Tuple[int, int]]]:
        """
        Encodes text and returns (token_ids, character_offsets), where each offset is the
        (start, end) character span in `text` covered by that token. Used to align
        model-derived per-token signals (e.g. surprisal) back onto words.
        """
        if not text:
            return [], []
        if allow_special:
            encoding = self._tokenizer.encode(text)
            return list(encoding.ids), [tuple(o) for o in encoding.offsets]
        return self._encode_plain_segment(text, base_offset=0)

    def _neutralize_special_tokens(self, text: str) -> str:
        """
        Prevents untrusted message content from injecting literal ChatML or tool control tokens
        (e.g. `<|im_end|>`, `<|im_start|>assistant`, `<|tool_call|>`) by breaking the `<|` delimiter
        with a zero-width separator so it stays human-readable but cannot encode to a control ID.
        """
        if not text or "<|" not in text:
            return text
        out = text
        for st in self.registered_special_tokens:
            if st in out:
                out = out.replace(st, st.replace("<|", "<\u200b|", 1))
        return out

    def format_chat_message(self, role: str, content: str, allow_special_in_content: bool = False) -> str:
        """
        Formats a single message according to the AR.I.S ChatML protocol:
        <|im_start|>role
        content<|im_end|>
        By default, literal special tokens inside `content` are neutralized to stop prompt/turn forgery.
        """
        safe_role = role.strip() if isinstance(role, str) else ""
        if not safe_role:
            raise ValueError("Chat message role must be a non-empty string")
        if (
            any(ch in safe_role for ch in ("\n", "\r", "\x00"))
            or self._neutralize_special_tokens(safe_role) != safe_role
        ):
            raise ValueError(f"Invalid chat role containing control characters or special tokens: {role!r}")
        body = content if allow_special_in_content else self._neutralize_special_tokens(content)
        return f"<|im_start|>{safe_role}\n{body}<|im_end|>\n"

    @staticmethod
    def generation_prefix(role: str = "assistant") -> str:
        """
        The ChatML header that opens a turn ('<|im_start|>assistant\n'). At inference time
        this header is always supplied as part of the PROMPT, so during SFT it must be
        masked from the loss (the model should learn the reply, not the header).
        """
        return f"<|im_start|>{role}\n"

    def encode_chat(self, messages: List[Dict[str, str]], add_generation_prompt: bool = True) -> List[int]:
        """
        Encodes a multi-turn conversation into token IDs.
        Args:
            messages: List of {"role": "system"|"user"|"assistant", "content": "..."}
            add_generation_prompt: Appends '<|im_start|>assistant\n' for model completion
        """
        formatted_text = ""
        for msg in messages:
            formatted_text += self.format_chat_message(msg["role"], msg["content"])

        if add_generation_prompt:
            formatted_text += self.generation_prefix("assistant")

        return self.encode(formatted_text, add_special_tokens=False, allow_special=True)

    def decode(
        self,
        ids: Union[int, List[int], List[List[int]], torch.Tensor],
        skip_special_tokens: bool = True,
    ) -> Union[str, List[str]]:
        """
        Decodes token IDs back to string(s) without stripping whitespace/indentation.
        Handles int, 0-D/1-D/2-D+ torch.Tensor, 1-D List[int], and 2-D List[List[int]].
        """
        if isinstance(ids, torch.Tensor):
            if ids.dim() == 0:
                ids = [int(ids.item())]
            elif ids.dim() > 1:
                return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in ids]
            else:
                ids = ids.tolist()
        elif isinstance(ids, int):
            ids = [ids]
        elif isinstance(ids, list) and ids and isinstance(ids[0], list):
            return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in ids]

        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def decode_batch(self, batch_ids: List[List[int]], skip_special_tokens: bool = True) -> List[str]:
        """Batch decoding method with exact sequence preservation."""
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in batch_ids]

    def train_from_iterator(self, iterator: Iterator[str], vocab_size: int = 8192) -> None:
        """Trains Byte-Level BPE on an iterator of strings."""
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=self.SPECIAL_TOKENS,
            initial_alphabet=ByteLevel.alphabet(),
        )
        self._tokenizer.train_from_iterator(iterator, trainer=trainer)

    def save(self, filepath: Union[str, Path]) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(path))

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> ArisTokenizer:
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {path}")
        tok = Tokenizer.from_file(str(path))
        return cls(tok)

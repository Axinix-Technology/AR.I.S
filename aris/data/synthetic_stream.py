"""
AR.I.S Synthetic Cognitive In-Context Stream Generator V2
---------------------------------------------------------
Features:
1. Open-Ended Targets: >= 55% of targets are random strings (3-8 chars),
   digit strings (3-8 digits), or syllable-built pseudo-names.
2. Expanded Disjoint Real-Word Pools: Training keys and values are strictly disjoint sets.
3. Disjoint Held-Out Entities: Held-out templates utilize names, keys, values,
   and relation domains completely disjoint from training sets.
4. In-Context Distractors: Every held-out template shows 2-4 candidate values
   in the prompt, and all returned distractors appear verbatim in the prompt.
5. Packed Sequence Formatting: Packs multiple Q&A examples per 1024-token sequence
   with ChatML turns and leading spaces for mid-text tokenization.
"""

import string
import random
from typing import Tuple, Dict, Any, List, Optional, Set

# ---------------------------------------------------------------------------
# Syllables for Pseudo-Name Generation
# ---------------------------------------------------------------------------
SYLLABLE_PREFIXES = [
    "gor", "zin", "kel", "mor", "fen", "vok", "lun", "dar", "vek", "ral",
    "ton", "nex", "bel", "kav", "drom", "jox", "quil", "thok", "vurn", "zarp",
    "brax", "cyl", "drak", "glyn", "karn", "mox", "pryn", "skel", "tarn", "vrel"
]

SYLLABLE_SUFFIXES = [
    "plax", "tor", "dan", "bix", "zar", "lun", "mar", "vix", "dor", "kon",
    "rax", "tin", "bel", "vor", "lan", "gath", "rek", "zod", "vax", "ryn",
    "morn", "syl", "dron", "kest", "vond", "phos", "tark", "nix", "zen", "lark"
]

# ---------------------------------------------------------------------------
# Training Entity Pools (Strictly Disjoint from Held-Out Sets)
# ---------------------------------------------------------------------------

TRAIN_NAMES = [
    "Alice", "Bob", "Charlie", "David", "Emma", "Fiona", "George", "Hannah",
    "Ian", "Julia", "Kevin", "Laura", "Michael", "Nina", "Oliver", "Paula",
    "Quinn", "Rachel", "Sam", "Tina", "Uma", "Victor", "Wendy", "Xavier",
    "Yasmine", "Zach", "Aaron", "Bella", "Connor", "Diana", "Ethan", "Grace",
    "Henry", "Ivy", "Jack", "Kendra", "Liam", "Maya", "Noah", "Olivia",
    "Peter", "Ruby", "Sean", "Tara", "Vince", "Willow", "Zane", "Chloe",
    "Caleb", "Zoe", "Mason", "Sophie", "Logan", "Clara", "Lucas", "Ella"
]

# Training Keys: strictly nouns/items
TRAIN_KEYS = [
    "apple", "banana", "cherry", "grape", "lemon", "peach", "berry",
    "river", "ocean", "mountain", "forest", "island", "planet", "cloud",
    "rain", "storm", "wind", "fire", "water", "stone", "rock", "sand",
    "iron", "steel", "wood", "glass", "paper", "book", "table", "chair",
    "house", "room", "door", "window", "wall", "bridge", "road", "path",
    "garden", "tree", "flower", "plant", "bird", "fish", "lion", "bear",
    "wolf", "snake", "clock", "engine", "bottle", "plate", "shield", "sword"
]

# Training Values: strictly attributes/properties (STRICTLY DISJOINT from TRAIN_KEYS)
TRAIN_VALUES = [
    "blue", "green", "red", "yellow", "white", "black", "gray", "brown",
    "pink", "purple", "orange", "dark", "light", "bright", "clear", "clean",
    "warm", "cold", "fresh", "swift", "calm", "bold", "safe", "sharp",
    "sweet", "deep", "high", "rich", "strong", "wild", "free", "pure",
    "solid", "rapid", "stable", "silent", "gentle", "fierce", "simple", "subtle",
    "heavy", "smooth", "rough", "bitter", "brave", "clever", "liquid", "frozen"
]

# Assert disjointness between training keys and training values
assert set(TRAIN_KEYS).isdisjoint(set(TRAIN_VALUES)), "TRAIN_KEYS and TRAIN_VALUES must be strictly disjoint!"

TRAIN_CITIES = [
    "Paris", "London", "Tokyo", "Berlin", "Rome", "Madrid", "Cairo", "Sydney",
    "Toronto", "Austin", "Boston", "Denver", "Seattle", "Dublin", "Seoul", "Vienna",
    "Prague", "Warsaw", "Athens", "Lisbon", "Oslo", "Stockholm", "Helsinki", "Miami"
]

TRAIN_JOBS = [
    "doctor", "engineer", "artist", "teacher", "pilot", "baker", "chef", "writer",
    "farmer", "driver", "scientist", "carpenter", "mechanic", "musician", "nurse",
    "architect", "photographer", "librarian", "tailor", "gardener", "plumber"
]

TRAIN_PETS = ["dog", "cat", "rabbit", "parrot", "hamster", "turtle", "lizard", "canary"]
TRAIN_VEHICLES = ["car", "truck", "bicycle", "motorcycle", "scooter", "van", "boat"]

TRAIN_DELIMITERS = [", ", " | ", " ; ", " -- ", " / "]

# ---------------------------------------------------------------------------
# Training Templates (18 Templates across 3 Categories)
# ---------------------------------------------------------------------------

TRAIN_EXACT_COPY_TEMPLATES = [
    ("Word: {x} -> Output:", "{x}"),
    ("Input text: '{x}' | Repeat exactly:", "{x}"),
    ("Echo token: {x} => Result:", "{x}"),
    ("Item: {x} ; Target:", "{x}"),
    ("Text to duplicate: {x} -> Output:", "{x}"),
]

TRAIN_KV_TEMPLATES = [
    ("Pairs: [{pairs}]. What is the value of {kq}?", "{vq}"),
    ("Key-Value map: {pairs}. Lookup for {kq}:", "{vq}"),
    ("Dictionary: {pairs}. Get({kq}) ->", "{vq}"),
    ("Entries: {pairs}. What corresponds to {kq}?", "{vq}"),
    ("Registry: [{pairs}]. Value for {kq} is", "{vq}"),
    ("Table: {pairs}. The value matching {kq} is", "{vq}"),
]

TRAIN_ENTITY_ATTRIBUTE_TEMPLATES = [
    ("{name} lives in {city}. Where does {name} live?", "{city}"),
    ("{name} resides in {city}. Question: In which city does {name} reside?", "{city}"),
    ("{name} works as a {job}. What is {name}'s profession?", "{job}"),
    ("{name} is employed as a {job}. Question: What does {name} work as?", "{job}"),
    ("{name}'s favorite attribute is {val}. What attribute does {name} like best?", "{val}"),
    ("{name} drives a {vehicle}. What vehicle does {name} drive?", "{vehicle}"),
    ("{name} has a pet {pet}. What pet does {name} own?", "{pet}"),
]

TRAIN_ARITHMETIC_TEMPLATES = [
    ("What is {a} + {b}?", "{ans}"),
    ("Calculate the sum: {a} + {b} =", "{ans}"),
    ("Compute: {a} + {b} ->", "{ans}"),
    ("What is {a} - {b}?", "{ans}"),
    ("Calculate the difference: {a} - {b} =", "{ans}"),
    ("Compute: {a} - {b} ->", "{ans}"),
    ("Equation: {a} + {b} = ->", "{ans}"),
    ("Equation: {a} - {b} = ->", "{ans}"),
]

# ---------------------------------------------------------------------------
# HELD-OUT Entity Pools (100% Disjoint from All Training Pools)
# ---------------------------------------------------------------------------

HELD_OUT_NAMES = [
    "Alistair", "Beatrix", "Caspian", "Dorothea", "Evander", "Freya", "Gideon", "Helena",
    "Ignatius", "Jemima", "Lysander", "Magnus", "Nerissa", "Octavius", "Priscilla",
    "Roderick", "Seraphina", "Theodora", "Valentine", "Wilhelmina"
]

HELD_OUT_KEYS = [
    "beacon", "chariot", "monolith", "obelisk", "pyramid", "sphinx", "tapestry", "urn",
    "vessel", "artifact", "scroll", "tablet", "chalice", "amulet", "scepter", "relic",
    "quiver", "gauntlet", "pendulum", "compass"
]

HELD_OUT_VALUES = [
    "azure", "crimson", "indigo", "magenta", "ochre", "teal", "vermilion", "bronze",
    "copper", "platinum", "obsidian", "granite", "marble", "quartz", "topaz", "sapphire",
    "emerald", "amethyst", "garnet", "peridot"
]

HELD_OUT_PLANETS = [
    "Aldebaran", "Betelgeuse", "Centauri", "Deneb", "Eridani", "Formalhaut", "Gliese", "Hyperion"
]

HELD_OUT_SECTORS = [
    "Sector-7G", "Sector-9X", "Sector-4A", "Sector-2B", "Sector-8K", "Sector-3M", "Sector-1Z", "Sector-6F"
]

# Assert all held-out sets are strictly disjoint from all training sets
assert set(TRAIN_NAMES).isdisjoint(set(HELD_OUT_NAMES)), "TRAIN_NAMES and HELD_OUT_NAMES must be disjoint!"
assert set(TRAIN_KEYS).isdisjoint(set(HELD_OUT_KEYS)), "TRAIN_KEYS and HELD_OUT_KEYS must be disjoint!"
assert set(TRAIN_VALUES).isdisjoint(set(HELD_OUT_VALUES)), "TRAIN_VALUES and HELD_OUT_VALUES must be disjoint!"
assert set(TRAIN_KEYS).isdisjoint(set(HELD_OUT_VALUES)), "TRAIN_KEYS and HELD_OUT_VALUES must be disjoint!"
assert set(TRAIN_VALUES).isdisjoint(set(HELD_OUT_KEYS)), "TRAIN_VALUES and HELD_OUT_KEYS must be disjoint!"

# Held-Out Templates: Every prompt shows 2-4 candidates and distractors appear verbatim in the prompt
HELD_OUT_TEMPLATES = [
    # H1: Held-Out Relation 1 ("originates from", 3 entities in prompt)
    ("{n1} originates from {p1}, {n2} originates from {p2}, and {n3} originates from {p3}. Which planet does {target_n} originate from?", "{target_p}"),
    # H2: Held-Out Relation 1 variant (Candidate pool listed in prompt)
    ("Candidate planets: [{p1}, {p2}, {p3}]. Record confirms {target_n} is native to {target_p}. To which planet is {target_n} native?", "{target_p}"),
    # H3: Held-Out Relation 2 ("assigned to sector", 3 entities in prompt)
    ("{n1} is assigned to {s1}, {n2} is assigned to {s2}, and {n3} is assigned to {s3}. What sector is {target_n} assigned to?", "{target_s}"),
    # H4: Held-Out Key-Value Association archive (3 pairs in prompt)
    ("Association archive: ({k1} -> {v1} ; {k2} -> {v2} ; {k3} -> {v3}). Retrieve entry mapped to {target_k}:", "{target_v}"),
]

HELD_OUT_RELATION_TYPES = ["originates_from_planet", "assigned_to_sector"]


class SyntheticStreamGenerator:
    """Generates varied training and held-out evaluation examples for in-context copying and binding."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def _sample_open_ended_string(self) -> str:
        """
        Samples an open-ended non-dictionary target:
        - 1/3: random lowercase string (3-8 chars)
        - 1/3: digit string (3-8 digits)
        - 1/3: syllable-built pseudo-name (e.g. gorplax, zintor)
        """
        r = self.rng.random()
        if r < 0.34:
            length = self.rng.randint(3, 8)
            return "".join(self.rng.choices(string.ascii_lowercase, k=length))
        elif r < 0.67:
            length = self.rng.randint(3, 8)
            return "".join(self.rng.choices(string.digits, k=length))
        else:
            return self.rng.choice(SYLLABLE_PREFIXES) + self.rng.choice(SYLLABLE_SUFFIXES)

    def _sample_target_value(self, allow_open_ended: bool = True) -> Tuple[str, bool]:
        """
        Returns (target_str, is_open_ended).
        Enforces >= 55% open-ended non-dictionary targets.
        """
        if allow_open_ended and self.rng.random() < 0.60:
            return self._sample_open_ended_string(), True
        else:
            return self.rng.choice(TRAIN_VALUES), False

    def _sample_attribute_target(self, real_pool: List[str]) -> Tuple[str, bool]:
        """
        Samples an attribute answer:
        - >= 60% open-ended non-dictionary target (random string, digit string, or syllable pseudo-name)
        - < 40% real dictionary item from real_pool
        """
        if self.rng.random() < 0.60:
            return self._sample_open_ended_string(), True
        else:
            return self.rng.choice(real_pool), False

    def generate_training_sample(self) -> Tuple[str, str, bool]:
        """
        Samples uniformly across the 4 training categories (copy, kv, entity_attr, arithmetic).
        Returns: (user_prompt, assistant_response, is_open_ended)
        """
        cat = self.rng.choice(["copy", "kv", "entity_attr", "arithmetic"])

        if cat == "copy":
            tpl_prompt, tpl_resp = self.rng.choice(TRAIN_EXACT_COPY_TEMPLATES)
            target, is_open = self._sample_target_value()
            prompt = tpl_prompt.format(x=target)
            resp = tpl_resp.format(x=target)
            return prompt, resp, is_open

        elif cat == "arithmetic":
            tpl_prompt, tpl_resp = self.rng.choice(TRAIN_ARITHMETIC_TEMPLATES)
            is_add = self.rng.random() < 0.5
            if is_add:
                a = self.rng.randint(10, 999)
                b = self.rng.randint(10, 999)
                ans = str(a + b)
            else:
                a = self.rng.randint(20, 999)
                b = self.rng.randint(10, a - 1)
                ans = str(a - b)
            prompt = tpl_prompt.format(a=a, b=b)
            resp = tpl_resp.format(ans=ans)
            return prompt, resp, True

        elif cat == "kv":
            num_pairs = self.rng.randint(2, 6)
            keys = self.rng.sample(TRAIN_KEYS, num_pairs)
            vals = []
            val_open_flags = []
            for _ in range(num_pairs):
                v, is_op = self._sample_target_value()
                vals.append(v)
                val_open_flags.append(is_op)

            delim = self.rng.choice(TRAIN_DELIMITERS)
            pairs_str = delim.join(f"{k}: {v}" for k, v in zip(keys, vals))

            q_idx = self.rng.randint(0, num_pairs - 1)
            kq = keys[q_idx]
            vq = vals[q_idx]
            is_target_open = val_open_flags[q_idx]

            tpl_prompt, tpl_resp = self.rng.choice(TRAIN_KV_TEMPLATES)
            prompt = tpl_prompt.format(pairs=pairs_str, kq=kq)
            resp = tpl_resp.format(vq=vq)
            return prompt, resp, is_target_open

        else:
            tpl_prompt, tpl_resp = self.rng.choice(TRAIN_ENTITY_ATTRIBUTE_TEMPLATES)
            name = self.rng.choice(TRAIN_NAMES)

            # Ensure queried target is >= 60% open-ended pseudo/random/digit string
            if "{city}" in tpl_resp:
                city, is_target_open = self._sample_attribute_target(TRAIN_CITIES)
            else:
                city = self.rng.choice(TRAIN_CITIES)

            if "{job}" in tpl_resp:
                job, is_target_open = self._sample_attribute_target(TRAIN_JOBS)
            else:
                job = self.rng.choice(TRAIN_JOBS)

            if "{pet}" in tpl_resp:
                pet, is_target_open = self._sample_attribute_target(TRAIN_PETS)
            else:
                pet = self.rng.choice(TRAIN_PETS)

            if "{vehicle}" in tpl_resp:
                vehicle, is_target_open = self._sample_attribute_target(TRAIN_VEHICLES)
            else:
                vehicle = self.rng.choice(TRAIN_VEHICLES)

            if "{val}" in tpl_resp:
                val, is_target_open = self._sample_target_value()
            else:
                val, _ = self._sample_target_value()

            prompt = tpl_prompt.format(
                name=name, city=city, job=job, pet=pet, vehicle=vehicle, val=val
            )
            resp = tpl_resp.format(
                city=city, job=job, pet=pet, vehicle=vehicle, val=val
            )
            return prompt, resp, is_target_open

    def generate_held_out_sample(self, template_idx: int) -> Tuple[str, str, List[str]]:
        """
        Generates a held-out sample using strictly held-out templates and disjoint entities.
        Every prompt shows 2-4 candidate values in the prompt, and returned distractors
        appear verbatim in the prompt.
        Returns: (user_prompt, target_value, in_context_distractors)
        """
        if isinstance(template_idx, bool) or not isinstance(template_idx, int):
            raise ValueError(f"Invalid held-out template_idx={template_idx!r}; expected int 0, 1, 2, or 3.")
        if template_idx == 0:
            # H1: 3 entities with planets in context
            n1, n2, n3 = self.rng.sample(HELD_OUT_NAMES, 3)
            p1, p2, p3 = self.rng.sample(HELD_OUT_PLANETS, 3)
            # Pick which is target
            target_idx = self.rng.randint(0, 2)
            names = [n1, n2, n3]
            planets = [p1, p2, p3]
            target_n = names[target_idx]
            target_p = planets[target_idx]
            distractors = [p for i, p in enumerate(planets) if i != target_idx]

            tpl_prompt, tpl_resp = HELD_OUT_TEMPLATES[0]
            prompt = tpl_prompt.format(n1=n1, p1=p1, n2=n2, p2=p2, n3=n3, p3=p3, target_n=target_n)
            resp = tpl_resp.format(target_p=target_p)
            return prompt, resp, distractors

        elif template_idx == 1:
            # H2: Candidate planets pool in prompt
            p1, p2, p3 = self.rng.sample(HELD_OUT_PLANETS, 3)
            planets = [p1, p2, p3]
            target_idx = self.rng.randint(0, 2)
            target_p = planets[target_idx]
            distractors = [p for i, p in enumerate(planets) if i != target_idx]
            target_n = self.rng.choice(HELD_OUT_NAMES)

            tpl_prompt, tpl_resp = HELD_OUT_TEMPLATES[1]
            prompt = tpl_prompt.format(p1=p1, p2=p2, p3=p3, target_n=target_n, target_p=target_p)
            resp = tpl_resp.format(target_p=target_p)
            return prompt, resp, distractors

        elif template_idx == 2:
            # H3: 3 entities with sectors in context
            n1, n2, n3 = self.rng.sample(HELD_OUT_NAMES, 3)
            s1, s2, s3 = self.rng.sample(HELD_OUT_SECTORS, 3)
            target_idx = self.rng.randint(0, 2)
            names = [n1, n2, n3]
            sectors = [s1, s2, s3]
            target_n = names[target_idx]
            target_s = sectors[target_idx]
            distractors = [s for i, s in enumerate(sectors) if i != target_idx]

            tpl_prompt, tpl_resp = HELD_OUT_TEMPLATES[2]
            prompt = tpl_prompt.format(n1=n1, s1=s1, n2=n2, s2=s2, n3=n3, s3=s3, target_n=target_n)
            resp = tpl_resp.format(target_s=target_s)
            return prompt, resp, distractors

        elif template_idx == 3:
            # H4: Held-out KV Association archive (3 pairs in prompt)
            k1, k2, k3 = self.rng.sample(HELD_OUT_KEYS, 3)
            v1, v2, v3 = self.rng.sample(HELD_OUT_VALUES, 3)
            keys = [k1, k2, k3]
            vals = [v1, v2, v3]
            q_idx = self.rng.randint(0, 2)
            target_k = keys[q_idx]
            target_v = vals[q_idx]
            distractors = [v for i, v in enumerate(vals) if i != q_idx]

            tpl_prompt, tpl_resp = HELD_OUT_TEMPLATES[3]
            prompt = tpl_prompt.format(k1=k1, v1=v1, k2=k2, v2=v2, k3=k3, v3=v3, target_k=target_k)
            resp = tpl_resp.format(target_v=target_v)
            return prompt, resp, distractors
        else:
            raise ValueError(f"Invalid held-out template_idx={template_idx!r}; expected 0, 1, 2, or 3.")

    def pack_synthetic_with_doc_ids(
        self,
        tokenizer: Any,
        max_seq_len: int = 1024,
        pretrain_mode: bool = False,
    ) -> Tuple[List[int], List[int], List[int]]:
        """
        Packs several synthetic Q&A examples into a single sequence up to `max_seq_len` along with
        per-example `doc_ids` so ArisLM enforces exact block-diagonal attention isolation and
        reset RoPE positions across unrelated synthetic examples.
        - Never blind left-truncates an overlong prompt (drops and resamples instead).
        - In SFT mode (`pretrain_mode=False`), user tokens and `<|im_start|>assistant\n` headers are `-100`.
        - In pretrain mode (`pretrain_mode=True`), every packed 2nd+ example masks its first token (`tgt[0] = -100`)
          so the end of example `i` is never trained to predict the start of unrelated example `i+1`.
        """
        all_input_ids: List[int] = []
        all_target_ids: List[int] = []
        all_doc_ids: List[int] = []
        next_doc_id = 0

        asst_header_text = (
            tokenizer.generation_prefix("assistant")
            if hasattr(tokenizer, "generation_prefix")
            else "<|im_start|>assistant\n"
        )
        asst_header_toks = tokenizer.encode(asst_header_text, add_special_tokens=False, allow_special=True)

        attempts = 0
        max_attempts = max(32, max_seq_len)
        while len(all_input_ids) < max_seq_len and attempts < max_attempts:
            attempts += 1
            prompt, answer, _ = self.generate_training_sample()
            user_text = (
                tokenizer.format_chat_message("user", prompt)
                if hasattr(tokenizer, "format_chat_message")
                else f"<|im_start|>user\n{prompt}<|im_end|>\n"
            )
            asst_body_toks = tokenizer.encode(f"{answer}<|im_end|>\n", add_special_tokens=False, allow_special=True)
            user_toks = tokenizer.encode(user_text, add_special_tokens=False, allow_special=True)
            asst_toks = asst_header_toks + asst_body_toks

            pair_len = len(user_toks) + len(asst_toks)
            if pair_len > max_seq_len:
                continue
            if len(all_input_ids) + pair_len > max_seq_len:
                if len(all_input_ids) == 0:
                    continue
                break

            is_subsequent_pair = len(all_input_ids) > 0
            all_input_ids.extend(user_toks + asst_toks)
            all_doc_ids.extend([next_doc_id] * pair_len)
            next_doc_id += 1
            if pretrain_mode:
                pair_tgts = list(user_toks + asst_toks)
                if is_subsequent_pair and pair_tgts:
                    pair_tgts[0] = -100
                all_target_ids.extend(pair_tgts)
            else:
                all_target_ids.extend([-100] * (len(user_toks) + len(asst_header_toks)) + list(asst_body_toks))

            if max_seq_len - len(all_input_ids) < 20:
                break

        return all_input_ids, all_target_ids, all_doc_ids

    def pack_synthetic_sequence(
        self,
        tokenizer: Any,
        max_seq_len: int = 1024,
        pretrain_mode: bool = False,
    ) -> Tuple[List[int], List[int]]:
        """Backward-compatible wrapper returning (input_ids, target_ids)."""
        inps, tgts, _ = self.pack_synthetic_with_doc_ids(
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            pretrain_mode=pretrain_mode,
        )
        return inps, tgts

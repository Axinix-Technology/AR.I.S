# Resumption Protocol & Synthetic In-Context Curriculum (Gen 3 Milestone)

## 1. Executive Summary & Architecture Implementation

To address incipient in-context copying and associative key-value binding observed at Step 5,000 without disrupting natural conversational pretraining, a lightweight **3% synthetic foundational stream** was implemented via `aris/data/synthetic_stream.py` and integrated into `aris/data/pipeline_v2.py`.

The schedule explicitly preserves the full 15× Chinchilla budget (~953.8M tokens, 29,108 optimizer steps) and establishes guaranteed milestone checkpoints at **7.5k, 10k, 15k, and 20k steps**.

---

## 2. Synthetic Stream Specifications (`aris/data/synthetic_stream.py`)

The stream represents exactly **3% of sampled sequences** in `ArisDataPipelineV2`. It is structured into three training categories randomized across 18 distinct templates, while reserving 4 templates and 2 relation types strictly as held-out evaluation baselines:

### Category A: Exact Copying (5 Templates)
- `"Word: {x} -> Output: {x}"`
- `"Input text: '{x}' | Repeat exactly: {x}"`
- `"Echo token: {x} => Result: {x}"`
- `"Item: {x} ; Target: {x}"`
- `"Text to duplicate: {x} -> Output: {x}"`

### Category B: Key-Value Binding (6 Templates, 2–6 Pairs)
- Pairs sampled with diverse delimiters (`" ; "`, `", "`, `" | "`, `" -- "`, `" / "`)
- `"Pairs: [{pairs}]. What is the value of {kq}? {vq}"`
- `"Key-Value map: {pairs}. Lookup for {kq}: {vq}"`
- `"Dictionary: {pairs}. Get({kq}) -> {vq}"`
- `"Entries: {pairs}. What corresponds to {kq}? {vq}"`
- `"Registry: [{pairs}]. Value for {kq} is {vq}"`
- `"Table: {pairs}. The value matching {kq} is {vq}"`

### Category C: Entity-Attribute Forward Relations (7 Templates, 4 Relation Types)
- **Strictly Forward Relations** (Zero kinship or inverted-role templates):
  1. *Location ("lives in", "resides in")*: `"{name} lives in {city}. Where does {name} live? {city}"`
  2. *Profession ("works as", "employed as")*: `"{name} works as a {job}. What is {name}'s profession? {job}"`
  3. *Attribute ("favorite color")*: `"{name}'s favorite color is {color}. What color does {name} like best? {color}"`
  4. *Possession ("drives", "owns pet")*: `"{name} drives a {vehicle}. What vehicle does {name} drive? {vehicle}"`

### Strictly Reserved HELD-OUT Evaluation Templates (4 Templates, 2 Relation Types)
Never emitted during training; utilized solely by `induction_diagnostic_v2.py` for out-of-distribution evaluation:
1. **Held-Out Relation 1 ("studies subject", 10 academic subjects)**:
   - Template H1: `"{name} studies {subject}. What subject does {name} study? {subject}"`
   - Template H2: `"{name} majors in {subject}. Question: Which subject does {name} major in? {subject}"`
2. **Held-Out Relation 2 ("born in month", 12 calendar months)**:
   - Template H3: `"{name} was born in {month}. In which month was {name} born? {month}"`
3. **Held-Out Key-Value Association**:
   - Template H4: `"Association record: ({pairs}). Find matching entry for {kq}: {vq}"`

---

## 3. Explicit LR & Token Budget Configuration

Implemented via `LrScheduleBudgetConfig` in `aris/training/trainer.py`:

```text
========================================================================================================
AR.I.S EXPLICIT LR & TOKEN BUDGET CONFIGURATION
========================================================================================================
Model Parameter Count:       63,585,920 parameters
Tokens Per Parameter:        15.00 tokens/param (15.00x Chinchilla Multiplier)
Total Target Token Budget:   953,788,800 tokens
Batch Size Geometry:         32,768 tokens/step (Batch 8 x SeqLen 1024 x Accum 4)
Total Optimizer Steps:       29,108 steps
LR Warmup Schedule:          500 steps warmup -> Cosine decay to min_lr 6.00e-5 (Peak: 6.00e-4)
Resumption State:            Step 5,000 / 29,108 (163,840,000 tokens done | 17.18%)
Remaining Steps to Goal:     24,108 steps (789,948,800 tokens | 82.82%)
--------------------------------------------------------------------------------------------------------
[BUDGET NOTICE FOR USER DECISION]:
  The active schedule retains the full 15.0x budget (29,108 steps, 953,788,800 tokens).
  To alter total tokens or steps, specify --budget-mult <float> or --steps <int>.
========================================================================================================
```

---

## 4. Kaggle GPU Cloud Resumption & Milestone Archiving

- **Resumption Entrypoint**: `scratch/kaggle_resume_step_5000.py`
- **Milestone Checkpoints Guaranteed**:
  - `models/aris_lm_clean_gen3_15x_step_7500.pt` (Step 7,500)
  - `models/aris_lm_clean_gen3_15x_step_10000.pt` (Step 10,000)
  - `models/aris_lm_clean_gen3_15x_step_15000.pt` (Step 15,000)
  - `models/aris_lm_clean_gen3_15x_step_20000.pt` (Step 20,000)
  - `models/aris_lm_clean_gen3_15x.pt` (Active rolling snapshot)
- **Retest Verification Command**:
  ```bash
  python induction_diagnostic_v2.py models/aris_lm_clean_gen3_15x_step_7500.pt
  ```

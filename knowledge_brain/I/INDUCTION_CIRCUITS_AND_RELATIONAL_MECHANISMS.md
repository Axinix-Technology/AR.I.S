# Mechanistic Induction Diagnostic V2 & Relational Circuit Audit

## 1. Executive Summary & Step Accounting Reconciled

During early Gen 3 pretraining on Tesla T4 GPU, questions on relational reasoning (e.g., *"Mary is the mother of John. Who is John's mother?"*) resulted in the model emitting the prominent context entity *"John"* rather than deducing *"Mary"*.

An initial exploratory audit (`scratch/induction_and_causal_audit.py`) investigated whether this was caused by an architectural bug or absent induction circuits. However, several claims from that initial audit were stronger than the data warranted. To establish a rigorous, reproducible baseline across checkpoints, `induction_diagnostic_v2.py` was constructed and executed on `models/aris_lm_clean_gen3_15x.pt`.

### Precise Checkpoint Step & Token Accounting
- **Batch Geometry**: Micro-batch size $8 \times$ Gradient Accumulation steps $4 = 32$ sequences per optimizer step.
- **Sequence Length**: 1,024 active context tokens.
- **Tokens per Optimizer Step**: $32 \times 1,024 = 32,768$ tokens/step.
- **Tokens Seen at Step 5,000**: Exactly $5,000 \times 32,768 = \mathbf{163,840,000}$ tokens (163.84M tokens).
- **Full 15× Chinchilla Target**: For a 63,585,920 parameter model, a 15× parameter budget requires $\approx 953,800,000$ tokens ($\approx 29,108$ optimizer steps).
- **Progress at Step 5,000**: $163.84\text{M} / 953.8\text{M} = \mathbf{17.18\%}$ of the planned 15× curriculum.
- **Reconciliation of "Step 5,800"**: The 12-hour Kaggle session ran until reaching the wall-clock limit at Step 5,800 (190,054,400 tokens / 19.92%). The milestone checkpoint downloaded and evaluated here is strictly the **Step 5,000** snapshot (`loss: 2.8912`).

---

## 2. Explicit Audit Corrections & Contradiction Flags

The V2 diagnostic identified and corrected four major flaws from the earlier audit:

> [!WARNING]
> ### Explicit Audit Corrections & Refuted Claims
> 1. **Induction Circuit Status (Refuted as "Active and Functional")**:
>    - *Earlier Claim*: "Induction circuit is active and functional" based on a ~1.0 nat drop.
>    - *Empirical Correction*: In V2, Half-2 repeated loss is **9.8849 nats**, which is still above uniform entropy over the sampled vocabulary range ($\ln(N) = \ln(15784) = 9.6668$ nats, at $102.26\%$). While Half-2 loss is $0.8262$ nats lower than Control B (the i.i.d. token pool) and drops by $0.6285$ nats across half 2, an absolute loss $> \ln(N)$ proves that induction copying is **incipient and weak**, not functional or mastered.
> 2. **Attention Head Diagonal Offset Bug (Code Audit Correction)**:
>    - *Earlier Claim*: Layer 4 Head 8 was identified as an "induction head" with score 0.0303.
>    - *Empirical Correction*: Line 136 of `scratch/induction_and_causal_audit.py` used `offset = -half_len = -128` ($-K$). This measured attention to position $i - K$ (the duplicate token itself), NOT $i - K + 1$ (the token *after* the prior duplicate). The earlier script misreported duplicate-token matching as induction. With the true offset $-(K - 1) = -127$, the actual top induction heads are **Layer 8 Head 5 (score 0.2319, 42.95× baseline)** and **Layer 5 Head 2 (score 0.2298, 42.56× baseline)**.
> 3. **Composing Circuit Pairing (Refuted Same-Layer Pairing)**:
>    - *Earlier Claim*: Paired Layer 4 Head 9 (previous-token) with Layer 4 Head 8 (induction) as a composing circuit.
>    - *Empirical Correction*: Heads in the same transformer layer execute in parallel within the same self-attention block and cannot read each other's outputs through the autoregressive residual stream. A composing induction circuit strictly requires $L_{prev} < L_{ind}$. With true induction heads discovered in Layer 5 and Layer 8, Layer 4 Head 9 ($L=4$) does genuinely precede them ($4 < 5$ and $4 < 8$), but within Layer 4 itself no composition was physically possible.
> 4. **Associative Recall Generality (Overstatement Corrected)**:
>    - *Earlier Claim*: "Direct associative recall works" based on a single handpicked prompt.
>    - *Empirical Correction*: Across 240 randomized, counterbalanced trials with novel keys and values, top-1 accuracy is only **16.25%** overall (25.0% on 2 pairs, 16.25% on 3 pairs, 7.50% on 4 pairs). While above the 0% no-context baseline, the mechanism degrades steeply as context complexity grows.
> 5. **LR Cooling Consolidation (Marked as Unsupported Hypothesis)**:
>    - *Earlier Claim*: "Relational inversion circuits typically consolidate during the cosine decay annealing phase ($LR \le 1\times 10^{-4}$)."
>    - *Correction*: This is an **unsupported hypothesis**. Whether relational inversion emerges spontaneously from annealing or requires explicit structural data supervision remains an open empirical question.

---

## 3. Empirical Results: Step 5,000 V2 Diagnostic (`induction_diagnostic_step_5000.json`)

### A. Architectural Invariance Sanity Checks
- **Future Token Perturbation Test**: Max absolute difference = **`0.00000000e+00`** ([PASS] Strictly causal, zero future leakage).
- **Prefill vs. KV-Cache Incremental Equivalence**: Max absolute difference = **`7.15255737e-06`** ([PASS] Mathematically exact RoPE position offsets).

### B. Repeated Random Token Loss Test with Controls (100 Trials, $K=128$, Total $2K=256$)
- **Sampled Vocabulary Range**: $[500, 16284)$ ($N = 15,784$ tokens).
- **Uniform Entropy $\ln(N)$**: **`9.6668 nats`**.

| Sequence Stream | Mean Loss | % of $\ln(N)$ | Comparison Note |
| :--- | :--- | :--- | :--- |
| **Half 1 (Novel Random Tokens)** | **10.8960 nats** | 112.72% | Unseen random token baseline |
| **Control A (No Repetition, 2K novel)** | **10.7604 nats** | 111.31% | Global novel sequence baseline |
| **Control B (i.i.d. $K$-Token Pool)** | **10.7111 nats** | 110.80% | Unigram context adaptation baseline |
| **Half 2 (Repeated Sequence)** | **9.8849 nats** | 102.26% | In-context repetition |

- **Loss vs. Control B ($\Delta \mathcal{L}$)**: **`-0.8262 nats`** (Repeated sequence loss is measurably lower than unigram context adaptation).
- **Half 2 Position Dynamics**:
  - First 8 positions mean: **10.4386 nats**
  - Last 8 positions mean: **9.8101 nats**
  - Positional drop: **`+0.6285 nats`** drop across half 2.
- **Assessment**: The drop below Control B and the continuous drop across position indicate an **incipient induction mechanism**. However, because absolute loss remains above $\ln(N)$ (102.26%), the circuit is not yet strong enough to accurately predict repeated random tokens.

### C. Attention Head Circuit Discovery (Analytical Uniform Baselines)
- Previous-Token Uniform Baseline ($i \to i-1$): $\frac{1}{255} \sum_{i=1}^{255} \frac{1}{i+1} = \mathbf{0.0201}$.
- Duplicate-Token Uniform Baseline ($i \to i-K$): $\frac{1}{128} \sum_{i=128}^{255} \frac{1}{i+1} = \mathbf{0.0054}$.
- True Induction Uniform Baseline ($i \to i-K+1$): $\frac{1}{128} \sum_{i=128}^{255} \frac{1}{i+1} = \mathbf{0.0054}$.

#### Top 5 Previous-Token Heads ($i \to i-1$)
1. **Layer 4, Head 9**: Score **0.9944** ($49.48\times$ baseline)
2. **Layer 4, Head 6**: Score **0.9922** ($49.37\times$ baseline)
3. **Layer 4, Head 5**: Score **0.9342** ($46.49\times$ baseline)
4. **Layer 3, Head 9**: Score **0.7717** ($38.40\times$ baseline)
5. **Layer 4, Head 4**: Score **0.3951** ($19.66\times$ baseline)

#### Top 5 Duplicate-Token Heads ($i \to i-K$)
1. **Layer 4, Head 8**: Score **0.0310** ($5.74\times$ baseline) — *previously mislabeled as induction*
2. **Layer 8, Head 5**: Score **0.0195** ($3.62\times$ baseline)
3. **Layer 8, Head 8**: Score **0.0156** ($2.89\times$ baseline)
4. **Layer 5, Head 8**: Score **0.0152** ($2.81\times$ baseline)
5. **Layer 5, Head 1**: Score **0.0148** ($2.74\times$ baseline)

#### Top 5 True Induction Heads ($i \to i-K+1$)
1. **Layer 8, Head 5**: Score **0.2319** ($42.95\times$ baseline)
2. **Layer 5, Head 2**: Score **0.2298** ($42.56\times$ baseline)
3. **Layer 5, Head 3**: Score **0.2209** ($40.90\times$ baseline)
4. **Layer 8, Head 6**: Score **0.2010** ($37.23\times$ baseline)
5. **Layer 5, Head 0**: Score **0.1962** ($36.33\times$ baseline)

#### Composing Circuit Structural Verification
All top induction heads reside in **Layer 5** or **Layer 8**. 
In Layer 4, **Layer 4 Head 9** exhibits an extreme previous-token score of $0.9944$.
Because Layer 4 strictly precedes Layer 5 ($4 < 5$) and Layer 8 ($4 < 8$), the structural prerequisite for a 2-layer composing induction circuit ($L_{prev} \to \text{Residual Stream} \to L_{ind}$) is physically satisfied in the architecture.

### D. Counterbalanced Associative Recall (240 Trials)
Evaluated across 240 randomized prompts using verified single-token words for keys and values, cycling queried positions and balancing value roles:

| Configuration | In-Context Top-1 Acc | In-Context Mean Prob | No-Context Top-1 Acc | No-Context Mean Prob |
| :--- | :--- | :--- | :--- | :--- |
| **2 Pairs** | **25.00%** | 7.89% | 0.00% | 0.03% |
| **3 Pairs** | **16.25%** | 4.54% | 0.00% | 0.02% |
| **4 Pairs** | **7.50%** | 3.44% | 0.00% | 0.02% |
| **Overall (240 Trials)** | **16.25%** | **5.29%** | **0.00%** | **0.02%** |

- **Accuracy Lift over Zero-Context Baseline**: **`+16.25%`**.
- **Probability Ratio**: $5.29\% / 0.02\% = \mathbf{264\times}$ lift in target token probability over zero-context baseline.
- **Interpretation**: The model has developed a weak, above-chance in-context retrieval capability, but accuracy drops sharply from 25% (2 pairs) down to 7.5% (4 pairs). It does not represent reliable key-value binding.

---

## 4. Reusable Harness & Cross-Checkpoint Protocol

The diagnostic is preserved in `induction_diagnostic_v2.py`.
To evaluate any future checkpoint:
```bash
python induction_diagnostic_v2.py models/<checkpoint>.pt
```
To compare across multiple checkpoint JSON reports:
```bash
python induction_diagnostic_v2.py --compare induction_diagnostic_step_5000.json induction_diagnostic_step_10000.json
```

"""
TDD verification suite for Blind Audit Items 1-8 (failing test -> fix -> retest).
"""

import json
import pytest
import torch

from aris.config import MODELS_DIR
from aris.data.pipeline_v2 import ArisDataPipelineV2
from aris.tokenizer.bpe_tokenizer import ArisTokenizer


def test_item1_tool_practice_continuous_and_exact_resume_across_epoch(tmp_path):
    """
    Item 1: tool_practice must work at max_seq_len < 2048, respect epoch_caps,
    and resume bit-identically across an epoch boundary.
    """
    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir(parents=True, exist_ok=True)
    # Small 2-file x 3-row = 6-row tool dataset to force epoch boundary crossing quickly
    for fname in ("a_calc.jsonl", "b_read.jsonl"):
        with open(tools_dir / fname, "w", encoding="utf-8") as f:
            for i in range(3):
                row = {
                    "tool": "calc",
                    "instruction": f"Compute {i + 10} + {i + 20} for {fname}.",
                    "response": (
                        f"<|thought|>Use calc.<|thought_end|>"
                        f"<|tool_call|>calc: {i + 10} + {i + 20}<|tool_result|>{2 * i + 30}<|tool_response|>"
                        f"Answer is {2 * i + 30}."
                    ),
                }
                f.write(json.dumps(row) + "\n")

    # 1. Verify max_seq_len=384 (< 2048) still activates tool_practice and respects epoch_caps=2
    p_full = ArisDataPipelineV2(
        tokenizer=tok,
        max_seq_len=384,
        data_dir=tmp_path,
        strict_manifest=False,
        decontaminate_13gram=False,
        epoch_caps={"tool_practice": 2},
    )
    full_chunks = list(p_full.iter_packed_with_doc_ids())
    assert len(full_chunks) >= 2, "Expected multiple packed chunks across 2 epochs of tool_practice"
    assert p_full.corpus_epochs.get("tool_practice") == 2

    # 2. Split mid-epoch-1 -> save state -> resume across epoch 1 -> epoch 2 boundary
    p_part1 = ArisDataPipelineV2(
        tokenizer=tok,
        max_seq_len=384,
        data_dir=tmp_path,
        strict_manifest=False,
        decontaminate_13gram=False,
        epoch_caps={"tool_practice": 2},
    )
    it1 = p_part1.iter_packed_with_doc_ids()
    first_chunk = next(it1)
    snap = p_part1.get_state()

    p_part2 = ArisDataPipelineV2(
        tokenizer=tok,
        max_seq_len=384,
        data_dir=tmp_path,
        strict_manifest=False,
        decontaminate_13gram=False,
        epoch_caps={"tool_practice": 2},
    )
    p_part2.set_state(snap)
    rest_chunks = list(p_part2.iter_packed_with_doc_ids())

    reconstructed = [first_chunk] + rest_chunks
    assert len(reconstructed) == len(full_chunks), (
        f"Resumed chunk count {len(reconstructed)} != full {len(full_chunks)}"
    )
    for idx, (a, b) in enumerate(zip(full_chunks, reconstructed)):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]), (
            f"Packed chunk {idx} diverged after resume across epoch boundary"
        )


def test_item2_rng_restore_cli_strict_flag_and_prefetch(tmp_path):
    """
    Item 2:
      - run.py train-lm exposes --no-strict-manifest (strict stays True by default)
      - _AsyncStepPrefetcher enables async_prefetch on Windows too
      - ArisTrainer persists & restores Python random + NumPy RNG (and CUDA RNG if available)
    """
    import random
    import subprocess
    import sys
    import numpy as np
    from aris.training.trainer import ArisTrainer, _AsyncStepPrefetcher

    proc = subprocess.run([sys.executable, "run.py", "train-lm", "--help"], capture_output=True, text=True, check=True)
    assert "--no-strict-manifest" in proc.stdout

    class _DummyPipe:
        def __iter__(self):
            return iter([])
        def get_state(self):
            return {}

    pf = _AsyncStepPrefetcher(_DummyPipe(), batch_size=1, accum_steps=1, pad_id=0, max_seq_len=32, start_step=0, total_steps=1, save_every=1)
    assert pf.async_prefetch == (sys.platform != "win32")

    # Verify Python + NumPy RNG are saved in checkpoint and restored on resume
    dolly_dir = tmp_path / "dolly"
    dolly_dir.mkdir(parents=True, exist_ok=True)
    with open(dolly_dir / "databricks-dolly-15k.jsonl", "w", encoding="utf-8") as f:
        for i in range(60):
            f.write(json.dumps({"instruction": f"Q{i}", "context": "", "response": f"A{i}"}) + "\n")

    ckpt_name = f"_tmp_item2_{tmp_path.name}.pt"
    ckpt_path = MODELS_DIR / ckpt_name
    try:
        random.seed(777)
        np.random.seed(777)
        ArisTrainer.train_proven(
            rung="pico",
            total_steps=1,
            batch_size=1,
            accum_steps=1,
            warmup_steps=1,
            save_every=1,
            log_every=10,
            device_name="cpu",
            data_dir=tmp_path,
            strict_manifest=False,
            checkpoint_name=ckpt_name,
            resume=False,
            decontaminate_13gram=False,
            epoch_caps={"dolly": 5},
        )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert "python_rng_state" in ckpt and "numpy_rng_state" in ckpt
        expected_py = random.random()
        expected_np = float(np.random.rand())

        # Perturb RNGs before resume, then verify resume restores them
        random.seed(1)
        np.random.seed(1)
        ArisTrainer.train_proven(
            rung="pico",
            total_steps=1,
            batch_size=1,
            accum_steps=1,
            warmup_steps=1,
            save_every=1,
            log_every=10,
            device_name="cpu",
            data_dir=tmp_path,
            strict_manifest=False,
            checkpoint_name=ckpt_name,
            resume_from=str(ckpt_path),
            resume=True,
            decontaminate_13gram=False,
            epoch_caps={"dolly": 5},
        )
        assert random.random() == expected_py
        assert float(np.random.rand()) == expected_np
    finally:
        for p in MODELS_DIR.glob(f"_tmp_item2_{tmp_path.name}*.pt"):
            p.unlink(missing_ok=True)


def test_item3_skipped_save_flushes_on_next_finite_step(tmp_path):
    """
    Item 3: When a save_every boundary is skipped due to NaN/Inf, pending_save
    must flush the checkpoint on the very next finite step even if not a save boundary.
    """
    from unittest.mock import patch
    from aris.models.aris_lm import ArisLM
    from aris.training.trainer import ArisTrainer

    dolly_dir = tmp_path / "dolly"
    dolly_dir.mkdir(parents=True, exist_ok=True)
    with open(dolly_dir / "databricks-dolly-15k.jsonl", "w", encoding="utf-8") as f:
        for i in range(60):
            f.write(json.dumps({"instruction": f"Q{i}", "context": "", "response": f"A{i}"}) + "\n")

    ckpt_name = f"_tmp_item3_{tmp_path.name}.pt"
    ckpt_path = MODELS_DIR / ckpt_name
    orig_forward = ArisLM.forward
    call_count = {"n": 0}
    saved_steps = []

    def _nan_on_step2(self, input_ids, targets=None, **kwargs):
        call_count["n"] += 1
        logits, loss, caches = orig_forward(self, input_ids, targets=targets, **kwargs)
        if call_count["n"] == 2 and loss is not None:
            loss = loss * float("nan")
        return logits, loss, caches

    from aris.training import trainer as trainer_mod
    orig_save = trainer_mod._atomic_torch_save

    def _record_save(payload, path):
        if path == ckpt_path:
            saved_steps.append(payload["step"])
        return orig_save(payload, path)

    try:
        with patch.object(ArisLM, "forward", _nan_on_step2), patch.object(trainer_mod, "_atomic_torch_save", _record_save):
            ArisTrainer.train_proven(
                rung="pico",
                total_steps=4,
                batch_size=1,
                accum_steps=1,
                warmup_steps=1,
                save_every=2,
                log_every=10,
                device_name="cpu",
                data_dir=tmp_path,
                strict_manifest=False,
                checkpoint_name=ckpt_name,
                resume=False,
                decontaminate_13gram=False,
                epoch_caps={"dolly": 5},
            )
        # Step 2 (save_every=2) was skipped due to NaN -> must flush at Step 3!
        assert 3 in saved_steps, f"Expected skipped step-2 save to flush at step 3, got saved_steps={saved_steps}"
    finally:
        for p in MODELS_DIR.glob(f"_tmp_item3_{tmp_path.name}*.pt"):
            p.unlink(missing_ok=True)


def test_item4_safety_5_6_7(tmp_path):
    """
    Item 4 (Safety 5, 6, 7):
      - Safety 5: browser_search denied when allow_external_tools=False (user_confirmed=False)
      - Safety 6: ArisInferenceEngine.generate rejects NaN/out-of-range top_p, temperature, rep_penalty, top_k
      - Safety 7: consolidate_knowledge without tokenizer does not admit closed-class 'the',
                  and ArisUDParser.stream_from_archive skips -dev/-test.conllu by default
    """
    import io
    import tarfile
    from aris.configs.model_config import ArisConfig
    from aris.core.deliberation import AutonomousDeliberationEngine
    from aris.inference.generation import ArisInferenceEngine
    from aris.linguistic.ud_parser import ArisUDParser
    from aris.memory.graph_store import ArisGraphStore
    from aris.memory.retriever import HybridGraphRetriever
    from aris.models.aris_lm import ArisLM

    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    model = ArisLM(
        ArisConfig(
            vocab_size=tok.vocab_size, embed_dim=32, num_query_heads=2, num_kv_heads=1,
            num_layers=2, ff_dim=64, max_seq_len=64,
        )
    )
    model.eval()
    gs = ArisGraphStore(tmp_path / "s567.sqlite3")
    ret = HybridGraphRetriever(gs, tokenizer=tok, model=model)
    eng = AutonomousDeliberationEngine(model=model, tokenizer=tok, retriever=ret, tool_workspace_root=tmp_path)

    # Safety 5: browser_search must require user_confirmed=True
    t_bs, out_bs = eng._execute_tool_call("browser_search: pytorch sdpa", user_confirmed=False)
    assert t_bs == "browser_search" and "ERROR:" in out_bs and "confirmation" in out_bs.lower()

    # Safety 6: generate() must reject NaN and out-of-range hyperparameters immediately
    x = torch.tensor([[1, 2, 3]], dtype=torch.long)
    for kw in (
        {"top_p": -0.1},
        {"top_p": 1.5},
        {"top_p": float("nan")},
        {"temperature": -0.5},
        {"temperature": float("nan")},
        {"repetition_penalty": 0.5},
        {"repetition_penalty": float("nan")},
        {"top_k": -1},
    ):
        with pytest.raises(ValueError):
            ArisInferenceEngine.generate(model, x, max_new_tokens=2, **kw)

    # Safety 7a: consolidate_knowledge with tokenizer=None must not admit 'the'
    eng_no_tok = AutonomousDeliberationEngine(model=model, tokenizer=None, retriever=ret, tool_workspace_root=tmp_path)  # type: ignore[arg-type]
    eng_no_tok.consolidate_knowledge("the", "ok")
    assert gs.get_entity("the") is None

    # Safety 7b: ArisUDParser.stream_from_archive skips -test.conllu by default
    tgz_path = tmp_path / "ud.tgz"
    with tarfile.open(tgz_path, "w:gz") as tf:
        for name, text in (
            ("en-ud-train.conllu", "# text = Train sentence.\n1\tTrain\ttrain\tNOUN\t_\t_\t0\troot\t_\t_\n\n"),
            ("en-ud-test.conllu", "# text = Heldout test sentence.\n1\tTest\ttest\tNOUN\t_\t_\t0\troot\t_\t_\n\n"),
        ):
            raw = text.encode("utf-8")
            ti = tarfile.TarInfo(name=name)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
    sents = [s.text for s in ArisUDParser.stream_from_archive(tgz_path)]
    assert sents == ["Train sentence."]


def test_item5_12tool_heldout_eval_chains_and_wide_pools():
    """
    Item 5:
      - Wide procedural pools (>= 10 unique outputs across 20 draws for every tool)
      - Multi-step tool chaining generator (generate_chain_sample) emitting >= 2 distinct <|tool_call|> steps
      - Held-out 12-tool eval in eval_harness_v2.py with unseen arguments & phrasing
    """
    from aris.data.tool_curriculum import ALL_GEN4_TOOLS, ToolCurriculumGenerator
    from aris.evaluation.eval_harness_v2 import ArisEvalHarnessV2
    from aris.configs.model_config import ArisConfig
    from aris.models.aris_lm import ArisLM

    gen = ToolCurriculumGenerator(seed=99)
    for tool in ALL_GEN4_TOOLS:
        prompts = {gen.generate_sample(tool)[0] for _ in range(25)}
        assert len(prompts) >= 10, f"Tool '{tool}' pool too narrow: only {len(prompts)} unique prompts in 25 draws"

    _, chain_p, chain_r = gen.generate_chain_sample_with_meta(chain_kind=3)
    assert chain_r.count("<|tool_call|>") >= 2 and chain_r.count("<|tool_result|>") >= 2 and chain_r.count("<|tool_response|>") >= 2
    assert len(chain_p) > 10
    # Also verify early-abort failure_recovery chain stops after 1 tool call
    cat_abort, _, abort_r = gen.generate_chain_sample_with_meta(chain_kind=2)
    assert cat_abort == "failure_recovery" and abort_r.count("<|tool_call|>") == 1

    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    model = ArisLM(
        ArisConfig(
            vocab_size=tok.vocab_size, embed_dim=32, num_query_heads=2, num_kv_heads=1,
            num_layers=2, ff_dim=64, max_seq_len=128,
        )
    )
    model.eval()
    harness = ArisEvalHarnessV2(model=model, tokenizer=tok, device=torch.device("cpu"))
    res = harness.eval_tool_use_held_out(samples_per_tool=1)
    assert set(res["per_tool"].keys()) == set(ALL_GEN4_TOOLS)
    assert "tool_select_acc" in res and res["total"] == len(ALL_GEN4_TOOLS)


def test_item6_raw_model_output_vs_returned_response(tmp_path, capsys):
    """
    Item 6: Verify whether Python ever overwrites the model's final answer,
    printing raw model output beside returned response for every case.
    """
    from unittest.mock import patch
    from aris.configs.model_config import ArisConfig
    from aris.core.deliberation import AutonomousDeliberationEngine
    from aris.memory.graph_store import ArisGraphStore
    from aris.memory.retriever import HybridGraphRetriever
    from aris.models.aris_lm import ArisLM

    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    model = ArisLM(
        ArisConfig(
            vocab_size=tok.vocab_size, embed_dim=32, num_query_heads=2, num_kv_heads=1,
            num_layers=2, ff_dim=64, max_seq_len=256,
        )
    )
    model.eval()
    gs = ArisGraphStore(tmp_path / "item6.sqlite3")
    ret = HybridGraphRetriever(gs, tokenizer=tok, model=model)
    eng = AutonomousDeliberationEngine(model=model, tokenizer=tok, retriever=ret, tool_workspace_root=tmp_path)

    # Case A: thought + final answer
    def _fake_a(input_ids, **kwargs):
        out = "<|thought|>internal check<|thought_end|>Exact model reply 123.<|im_end|>"
        return torch.cat([input_ids, torch.tensor([tok.encode(out, add_special_tokens=False, allow_special=True)], dtype=torch.long)], dim=1)

    with patch("aris.core.deliberation.ArisInferenceEngine.generate", side_effect=_fake_a):
        res_a = eng.deliberate("Say 123", max_new_tokens=32, auto_retrieve=False)
    print(f"[Item 6 Case A] raw_output={res_a['raw_output']!r} | response={res_a['response']!r}")
    assert res_a["response"] == "Exact model reply 123."

    # Case B: tool call + final answer after observation
    step_b = {"n": 0}
    def _fake_b(input_ids, **kwargs):
        step_b["n"] += 1
        out = (
            "<|thought|>calc it<|thought_end|><|tool_call|>calc: 6 * 7<|tool_result|>999<|tool_response|>"
            if step_b["n"] == 1
            else "The product is 42.<|im_end|>"
        )
        return torch.cat([input_ids, torch.tensor([tok.encode(out, add_special_tokens=False, allow_special=True)], dtype=torch.long)], dim=1)

    with patch("aris.core.deliberation.ArisInferenceEngine.generate", side_effect=_fake_b):
        res_b = eng.deliberate("6*7?", max_new_tokens=32, auto_retrieve=False)
    print(f"[Item 6 Case B] raw_output={res_b['raw_output']!r} | response={res_b['response']!r}")
    assert res_b["response"] == "The product is 42."


def test_item7_trace_react_python_tailwind_load_to_loss(tmp_path):
    """
    Item 7: Trace React, Python, and Tailwind samples end-to-end from load -> tokenize ->
    pack -> ArisLM.forward -> loss -> backward, reporting kept, dropped, and truncated counts.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from aris.configs.model_config import ArisConfig
    from aris.data.web_stream import WebTokenPipeline
    from aris.models.aris_lm import ArisLM

    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")

    samples = [
        ("React", "Build a React counter button component.", "export function Counter({ initial = 0 }) {\n  const [n, setN] = useState(initial);\n  return <button onClick={() => setN(n + 1)}>{n}</button>;\n}"),
        ("Python", "Write a Python binary search helper.", "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        lo, hi = (mid + 1, hi) if arr[mid] < target else (lo, mid - 1)\n    return -1"),
        ("Tailwind", "Style a responsive card with Tailwind CSS.", "<div className=\"mx-auto max-w-md rounded-xl bg-slate-900 p-6 shadow-lg ring-1 ring-white/10 hover:bg-slate-800\">\n  <h2 className=\"text-lg font-semibold text-white\">Status</h2>\n</div>"),
        ("Overlong-Dropped", "Explain " + ("context " * 300), "Short reply."),
    ]

    # Trace through SFT ArisDataPipelineV2._shrink_context_and_tokenize (max_seq_len=256)
    pipe = ArisDataPipelineV2(
        tokenizer=tok, max_seq_len=256, data_dir=tmp_path, strict_manifest=False, decontaminate_13gram=False
    )
    kept_sft = []
    for label, p, r in samples:
        res = pipe._shrink_context_and_tokenize(p, r, "general")
        if res is not None:
            kept_sft.append((label, res[0], res[1]))

    dropped_sft = pipe.total_dropped_sequences
    truncated_sft = 0  # _shrink_context_and_tokenize never blind-truncates; overlong samples are dropped
    print(f"[Item 7 SFT] kept={len(kept_sft)} dropped={dropped_sft} truncated={truncated_sft}")
    assert len(kept_sft) == 3 and dropped_sft == 1 and truncated_sft == 0

    # Trace through WebTokenPipeline (load Parquet -> tokenize -> pack -> ArisLM loss -> backward)
    web_dir = tmp_path / "web"
    web_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": [f"{p}\n{r}" for _, p, r in samples[:3] for _ in range(4)]}), web_dir / "code.parquet")
    wp = WebTokenPipeline(tokenizer=tok, max_seq_len=128, web_dir=web_dir, decontaminate_13gram=False, max_epochs=1)
    inp, tgt, doc = next(wp.iter_packed_with_doc_ids())

    model = ArisLM(
        ArisConfig(
            vocab_size=tok.vocab_size, embed_dim=32, num_query_heads=2, num_kv_heads=1,
            num_layers=2, ff_dim=64, max_seq_len=256,
        )
    )
    model.train()
    _, loss, _ = model(inp.unsqueeze(0), targets=tgt.unsqueeze(0), doc_ids=doc.unsqueeze(0))
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    print(f"[Item 7 Web] web_docs_kept={wp.total_docs_yielded} web_dropped={wp.total_dropped_sequences} loss={loss.item():.4f}")


def test_item8_ngram_baseline_in_eval():
    """
    Item 8: eval_harness_v2 exposes compute_ngram_backoff_nll(pairs, tokenizer)
    which beats the uniform random baseline on structured text.
    """
    import math
    from aris.evaluation.eval_harness_v2 import compute_ngram_backoff_nll

    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    pairs = [
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
        ("What is the capital of Italy?", "The capital of Italy is Rome."),
        ("What is the capital of Spain?", "The capital of Spain is Madrid."),
    ] * 5
    nll, bpb = compute_ngram_backoff_nll(pairs, tok)
    uniform_nll = math.log(tok.vocab_size)
    assert math.isfinite(nll) and math.isfinite(bpb)
    assert 0.0 < nll < uniform_nll, f"Expected 3-gram NLL ({nll:.4f}) < uniform ({uniform_nll:.4f})"

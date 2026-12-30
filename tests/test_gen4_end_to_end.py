"""
End-to-end Gen 4 verification suite (Tokenizer -> Config -> Data -> Trainer -> Inference -> Deliberation/Chat -> CLI).
"""

import subprocess
import sys
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from aris.config import MODELS_DIR
from aris.configs.model_config import ArisConfig
from aris.core.deliberation import AutonomousDeliberationEngine
from aris.data.web_stream import WebTokenPipeline
from aris.inference.generation import ArisInferenceEngine
from aris.memory.graph_store import ArisGraphStore
from aris.memory.retriever import HybridGraphRetriever
from aris.models.aris_lm import ArisLM
from aris.tokenizer.bpe_tokenizer import ArisTokenizer
from aris.training.trainer import ArisTrainer


def test_gen4_config_and_v3_tokenizer():
    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    assert tok.vocab_size == 16384
    for special in ("<|im_start|>", "<|im_end|>", "<|thought|>", "<|thought_end|>", "<|tool_call|>", "<|tool_result|>", "<|tool_response|>", "<|plan|>"):
        assert tok.get_optional_token_id(special) is not None

    cfg = ArisConfig.from_rung("gen4")
    cfg_alias = ArisConfig.from_rung("large")
    assert cfg == cfg_alias
    assert cfg.vocab_size == 16384
    assert cfg.max_seq_len == 2048
    assert cfg.embed_dim == 896
    assert cfg.num_layers == 16
    assert cfg.num_query_heads == 14
    assert cfg.num_kv_heads == 2
    assert cfg.ff_dim == 2432
    assert cfg.rope_theta == 50000.0
    assert cfg.expected_param_count() == 148_665_216


def test_gen4_web_stream_trainer_inference_and_chat_deliberation(tmp_path):
    # 1. Real Parquet web shard packed to Gen 4 max_seq_len=2048
    web_dir = tmp_path / "web"
    web_dir.mkdir(parents=True, exist_ok=True)
    shard = web_dir / "shard_000.parquet"
    docs = [
        ("AR.I.S Gen 4 verifies tool observation loops and long 2048 context reasoning cleanly. " * 25).strip()
        for _ in range(8)
    ]
    pq.write_table(pa.table({"text": docs}), shard)

    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    web_pipe = WebTokenPipeline(tokenizer=tok, max_seq_len=2048, web_dir=web_dir, decontaminate_13gram=False)
    inp_t, tgt_t, doc_t = next(web_pipe.iter_packed_with_doc_ids())
    assert inp_t.shape == (2048,) and tgt_t.shape == (2048,) and doc_t.shape == (2048,)

    # 2. Real 1-step Gen 4 training via ArisTrainer.train_proven (saves & reloads checkpoint)
    ckpt_name = f"_tmp_gen4_{tmp_path.name}.pt"
    ckpt_path = MODELS_DIR / ckpt_name
    try:
        ArisTrainer.train_proven(
            rung="gen4",
            total_steps=1,
            batch_size=1,
            accum_steps=1,
            warmup_steps=1,
            save_every=1,
            log_every=1,
            device_name="cpu",
            data_dir=tmp_path,
            web_tokens=True,
            web_dir=web_dir,
            strict_manifest=False,
            checkpoint_name=ckpt_name,
            resume=False,
            decontaminate_13gram=False,
        )
        assert ckpt_path.exists()

        # 3. Load checkpoint via ArisTrainer.load_model & run ArisInferenceEngine + AutonomousDeliberationEngine
        model, step = ArisTrainer.load_model(ckpt_path, device=torch.device("cpu"))
        assert step == 1
        assert model.config.max_seq_len == 2048
        assert model.config.vocab_size == 16384

        prompt_ids = torch.tensor([tok.encode_chat([{"role": "user", "content": "Hello Gen 4"}], add_generation_prompt=True)], dtype=torch.long)
        gen_out = ArisInferenceEngine.generate(model, prompt_ids, max_new_tokens=4)
        assert gen_out.shape[1] >= prompt_ids.shape[1]

        with ArisGraphStore(tmp_path / "gen4_graph.sqlite3", persistent_connection=True) as gs:
            ret = HybridGraphRetriever(gs, tokenizer=tok, model=model, device=torch.device("cpu"))
            eng = AutonomousDeliberationEngine(model=model, tokenizer=tok, retriever=ret, device=torch.device("cpu"))
            res = eng.deliberate("Summarize Gen 4 readiness", max_new_tokens=4, auto_retrieve=False)
            assert "response" in res and "tool_trace" in res
    finally:
        for p in MODELS_DIR.glob(f"_tmp_gen4_{tmp_path.name}*.pt"):
            p.unlink(missing_ok=True)


def test_cli_accepts_gen4_and_large_rungs():
    proc = subprocess.run(
        [sys.executable, "run.py", "train-lm", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "gen4" in proc.stdout and "large" in proc.stdout

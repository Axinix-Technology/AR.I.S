"""
Non-mocked milestone tests for Gen 4 Brain-Driven Tool Suite & Per-Tool Non-Memorizing Curriculum:
  - All 8 mandatory tools execute cleanly inside AutonomousDeliberationEngine._execute_tool_call
  - Tier 0 governance blocks file_write/cmd/powershell unless user_confirmed=True
  - Path traversal outside tool_workspace_root is blocked
  - ToolCurriculumGenerator exports 8 separate per-tool .jsonl files
  - ArisDataPipelineV2._shrink_context_and_tokenize masks <|tool_result|>...<|tool_response|> with -100
"""

import json

from aris.config import MODELS_DIR
from aris.configs.model_config import ArisConfig
from aris.core.deliberation import AutonomousDeliberationEngine
from aris.data.pipeline_v2 import ArisDataPipelineV2
from aris.data.tool_curriculum import ALL_GEN4_TOOLS, ToolCurriculumGenerator
from aris.memory.graph_store import ArisGraphStore, EntityNode
from aris.memory.retriever import HybridGraphRetriever
from aris.models.aris_lm import ArisLM
from aris.tokenizer.bpe_tokenizer import ArisTokenizer


def test_all_8_gen4_tools_and_governance_boundaries(tmp_path):
    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    model = ArisLM(
        ArisConfig(
            vocab_size=tok.vocab_size,
            embed_dim=32,
            num_query_heads=2,
            num_kv_heads=1,
            num_layers=2,
            ff_dim=64,
            max_seq_len=128,
        )
    )
    model.eval()
    gs = ArisGraphStore(tmp_path / "tools.sqlite3")
    ret = HybridGraphRetriever(gs, tokenizer=tok, model=model)
    gs.add_entity(EntityNode(id="gen4", name="Gen 4", entity_type="verified", description="148.67M param tool-use model"))
    eng = AutonomousDeliberationEngine(model=model, tokenizer=tok, retriever=ret, tool_workspace_root=tmp_path)

    # 1. calc & memory_search
    assert eng._execute_tool_call("calc: 12 * 13") == ("calc", "156")
    t_mem, out_mem = eng._execute_tool_call("memory_search: Gen 4")
    assert t_mem == "memory_search" and "Gen 4" in out_mem

    # 2. file_write blocked without Tier 0 confirmation, succeeds with user_confirmed=True
    t_fw_deny, out_fw_deny = eng._execute_tool_call("file_write: sub/hello.txt | line1\nline2\nline3")
    assert t_fw_deny == "file_write" and "ERROR:" in out_fw_deny

    t_fw_ok, out_fw_ok = eng._execute_tool_call("file_write: sub/hello.txt | line1\nline2\nline3", user_confirmed=True)
    assert t_fw_ok == "file_write" and "FILE_WRITTEN" in out_fw_ok

    # 3. file_open & file_read (full and line range)
    t_fo, out_fo = eng._execute_tool_call("file_open: sub/hello.txt")
    assert t_fo == "file_open" and "exists=True" in out_fo and "lines=3" in out_fo

    t_fr, out_fr = eng._execute_tool_call("file_read: sub/hello.txt | 2-3")
    assert t_fr == "file_read" and out_fr == "line2\nline3"

    # 4. Path traversal blocked
    t_trav, out_trav = eng._execute_tool_call("file_read: ../escape.txt")
    assert t_trav == "file_read" and "escapes workspace root" in out_trav

    # 5. cmd & powershell governed + real execution when confirmed
    assert "ERROR:" in eng._execute_tool_call("cmd: echo hi")[1]
    t_cmd, out_cmd = eng._execute_tool_call("cmd: echo gen4_cmd_ok", user_confirmed=True)
    assert t_cmd == "cmd" and "EXIT=0" in out_cmd and "gen4_cmd_ok" in out_cmd

    assert "ERROR:" in eng._execute_tool_call("powershell: Write-Output hi")[1]
    t_ps, out_ps = eng._execute_tool_call("powershell: Write-Output 'gen4_ps_ok'", user_confirmed=True)
    assert t_ps == "powershell" and "EXIT=0" in out_ps and "gen4_ps_ok" in out_ps

    # 6. browser_search handles empty query cleanly
    t_bs, out_bs = eng._execute_tool_call("browser_search: ")
    assert t_bs == "browser_search" and "ERROR:" in out_bs

    # 7. image_generate & image_analyze (pure stdlib PNG + governor)
    assert "ERROR:" in eng._execute_tool_call("image_generate: img/out.png | sunset")[1]
    t_ig, out_ig = eng._execute_tool_call("image_generate: img/out.png | sunset", user_confirmed=True)
    assert t_ig == "image_generate" and "IMAGE_GENERATED" in out_ig and (tmp_path / "img/out.png").is_file()
    t_ia, out_ia = eng._execute_tool_call("image_analyze: img/out.png")
    assert t_ia == "image_analyze" and "format=PNG width=128 height=128" in out_ia

    # 8. voice_generate & audio_analyze (pure stdlib WAV + governor)
    assert "ERROR:" in eng._execute_tool_call("voice_generate: aud/out.wav | hello")[1]
    t_vg, out_vg = eng._execute_tool_call("voice_generate: aud/out.wav | hello world", user_confirmed=True)
    assert t_vg == "voice_generate" and "AUDIO_GENERATED" in out_vg and (tmp_path / "aud/out.wav").is_file()
    t_aa, out_aa = eng._execute_tool_call("audio_analyze: aud/out.wav")
    assert t_aa == "audio_analyze" and "format=WAV channels=1 sample_rate=16000" in out_aa


def test_per_tool_non_memorizing_curriculum_export_and_masking(tmp_path):
    tok = ArisTokenizer.load(MODELS_DIR / "aris_bpe_tokenizer_v3.json")
    gen = ToolCurriculumGenerator(seed=123)
    tools_dir = tmp_path / "tools"
    written = gen.export_per_tool_jsonl(tools_dir, count_per_tool=5)
    assert set(written.keys()) == set(ALL_GEN4_TOOLS) | {"chain"}

    pipe = ArisDataPipelineV2(
        tokenizer=tok,
        max_seq_len=512,
        data_dir=tmp_path,
        strict_manifest=False,
        decontaminate_13gram=False,
    )

    tr_id = tok.get_optional_token_id("<|tool_result|>")
    resp_id = tok.get_optional_token_id("<|tool_response|>")
    tc_id = tok.get_optional_token_id("<|tool_call|>")

    for tool, fp in written.items():
        lines = fp.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 5
        rows = [json.loads(line) for line in lines]
        assert all(r["tool"] == tool for r in rows)
        tool_rows = [r for r in rows if "<|tool_call|>" in r["response"]]
        if not tool_rows:
            _, p, r = gen.generate_sample_with_meta(tool, category="success")
            tool_rows = [{"instruction": p, "response": r}]
        row = tool_rows[0]
        inp, tgt = pipe._shrink_context_and_tokenize(row["instruction"], row["response"], "tool_practice")
        ids = inp.tolist()
        t_list = tgt.tolist()
        assert tc_id in ids and tr_id in ids and resp_id in ids
        # Verify observation tokens strictly between <|tool_result|> and <|tool_response|> are masked (-100)
        start = ids.index(tr_id) + 1
        end = ids.index(resp_id, start)
        if end > start:
            assert all(t_list[i] == -100 for i in range(start, end))
        # Terminal <|im_end|> remains supervised
        assert t_list[-2] == tok.im_end_id

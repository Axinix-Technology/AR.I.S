"""
AR.I.S — Non-Memorizing Per-Tool Training Data Generator (Gen 4)
Purpose:
  Generates diverse, procedurally parameterized closed-loop tool-observation traces
  for each mandatory Gen 4 tool independently:
    - calc
    - memory_search
    - file_open
    - file_read
    - file_write
    - cmd
    - powershell
    - browser_search

  Every trace follows the exact closed-loop protocol:
    <|thought|>...<|thought_end|><|tool_call|>tool: arg<|tool_result|>obs<|tool_response|>answer

  During training, `_mask_tool_result_spans()` in `pipeline_v2.py` masks
  `<|tool_result|>...<|tool_response|>` with `-100`, ensuring the Brain learns
  intent-to-tool mapping and grounded observation synthesis without memorizing outputs.
"""

from __future__ import annotations
import json
from pathlib import Path
import random
from typing import Dict, Iterator, List, Optional, Tuple


ALL_GEN4_TOOLS: Tuple[str, ...] = (
    "calc",
    "memory_search",
    "file_open",
    "file_read",
    "file_write",
    "cmd",
    "powershell",
    "browser_search",
    "image_analyze",
    "image_generate",
    "audio_analyze",
    "voice_generate",
)


class ToolCurriculumGenerator:
    """Procedural, non-memorizing training trace generator for all Gen 4 tools."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._rng = random.Random(seed)

    def _pick(self, seq):
        return seq[self._rng.randrange(len(seq))]

    def _rand_path(self) -> str:
        dirs = [
            "aris/core", "aris/models", "aris/data", "aris/memory", "aris/training",
            "aris/evaluation", "aris/inference", "aris/tokenizer", "tests", "docs",
            "workspace", "scripts", "configs", "logs", "reports", "artifacts",
            "src/components", "src/utils", "src/hooks", "app/routes", "deploy/k8s",
            "data/raw", "data/processed", "checkpoints/gen4", "notebooks/kaggle",
        ]
        names = [
            "app", "config", "notes", "pipeline", "report", "metrics", "schema",
            "runner", "utils", "session", "index", "manifest", "budget", "eval",
            "router", "handler", "worker", "cache", "store", "token", "trace",
            "snapshot", "ledger", "audit", "graph", "vector", "prompt", "summary",
        ]
        exts = [".py", ".md", ".json", ".txt", ".yaml", ".log", ".tsx", ".ts", ".css", ".toml", ".cfg", ".csv"]
        suffix = f"_{self._rng.randint(1, 99999)}" if self._rng.random() < 0.85 else ""
        return f"{self._pick(dirs)}/{self._pick(names)}{suffix}{self._pick(exts)}"

    @staticmethod
    def _wrap_trace(pre_thought: str, tool_call: str, obs: str, post_thought: str, answer: str) -> str:
        return (
            f"<|thought|>{pre_thought}<|thought_end|>"
            f"<|tool_call|>{tool_call}<|tool_result|>{obs}<|tool_response|>"
            f"<|thought|>{post_thought}<|thought_end|>"
            f"{answer}"
        )

    def _gen_calc(self) -> Tuple[str, str]:
        a = self._rng.randint(11, 9999)
        b = self._rng.randint(2, 999)
        op_sym, op_word, val = self._pick([
            ("+", "plus", a + b),
            ("-", "minus", a - b),
            ("*", "multiplied by", a * b),
        ])
        expr = f"{a} {op_sym} {b}"
        prompt = self._pick([
            f"Calculate {expr}.",
            f"What is {a} {op_word} {b}?",
            f"Compute the exact value of {expr} for me.",
            f"I need the result of {expr}.",
            f"Solve {expr} accurately.",
            f"Find {a} {op_word} {b}.",
        ])
        pre = f"The user asks for {expr}. Arithmetic should be computed with calc rather than guessed."
        post = f"calc returned {val}. I can state the exact result {val}."
        ans = f"The result of {expr} is {val}."
        return prompt, self._wrap_trace(pre, f"calc: {expr}", str(val), post, ans)

    def _gen_memory_search(self) -> Tuple[str, str]:
        subsystems = [
            "RoPE scaling", "Tokenizer V3", "Graph RAG", "Epistemic Governor",
            "Gen 4 architecture", "GradScaler floor", "SQLite WAL", "13-gram filter",
            "KV-cache prefill", "SwiGLU FFN", "Doc isolation", "Pacing schedule",
        ]
        qualifiers = ["configuration", "invariants", "failure modes", "recent changes", "parameters"]
        topic = f"{self._pick(subsystems)} {self._pick(qualifiers)}"
        val = self._rng.randint(16, 4096)
        fact = f"{topic} uses verified bound={val} with strict fail-loud validation"
        miss = self._rng.random() < 0.2
        prompt = self._pick([
            f"What do we know in memory about {topic}?",
            f"Check your knowledge graph for {topic}.",
            f"Recall stored details regarding {topic}.",
            f"Look up {topic} from previous sessions.",
            f"Search memory for notes on {topic}.",
        ])
        if miss:
            obs = "NO_MATCHING_MEMORY"
            ans = f"I searched the knowledge graph for '{topic}', and there is no matching record stored yet."
        else:
            obs = f"[VERIFIED] {topic}: {fact}"
            ans = f"From memory about {topic}: {fact}."
        resp = (
            f"<|thought|>The user is asking for stored project/session knowledge on '{topic}'. I should search memory.<|thought_end|>"
            f"<|tool_call|>memory_search: {topic}<|tool_result|>{obs}<|tool_response|>{ans}"
        )
        return prompt, resp

    def _gen_file_open(self) -> Tuple[str, str]:
        path = self._rand_path()
        missing = self._rng.random() < 0.25
        prompt = self._pick([
            f"Open {path} and tell me if it exists.",
            f"Check the size and line count of {path}.",
            f"Inspect {path} before we edit it.",
            f"Verify whether {path} is present in the workspace.",
            f"{path} file exists",
            f"Does {path} exist?",
        ])
        pre = f"The user wants to check whether '{path}' exists or inspect its metadata. I will use file_open."
        if missing:
            obs = f"ERROR: File not found: {path}"
            post = f"'{path}' was not found in the workspace. I should report that clearly and ask if they want to check another directory."
            ans = f"The file '{path}' does not exist in the current workspace path. Share another directory if you want me to check there."
        else:
            sz = self._rng.randint(120, 98400)
            lines = self._rng.randint(10, 1420)
            obs = f"FILE_OPEN path={path} exists=True size_bytes={sz} lines={lines}"
            post = f"file_open confirmed '{path}' exists ({sz} bytes, {lines} lines)."
            ans = f"'{path}' exists ({sz} bytes, {lines} lines)."
        return prompt, self._wrap_trace(pre, f"file_open: {path}", obs, post, ans)

    def _gen_file_read(self) -> Tuple[str, str]:
        path = self._rand_path()
        start_l = self._rng.randint(1, 40)
        end_l = start_l + self._rng.randint(10, 30)
        use_range = self._rng.random() < 0.5
        call_arg = f"{path} | {start_l}-{end_l}" if use_range else path
        prompt = (
            self._pick([
                f"Read lines {start_l} to {end_l} of {path}.",
                f"Show me lines {start_l}-{end_l} in {path}.",
            ])
            if use_range
            else self._pick([
                f"Read the contents of {path}.",
                f"Show me what is inside {path}.",
                f"Print {path} so I can review it.",
            ])
        )
        val = self._rng.randint(100, 999)
        obs = f"status = 'ok'\nbuild_id = {val}\nmax_retries = 3"
        resp = (
            f"<|thought|>The user wants to view file contents from '{path}'. I should use file_read.<|thought_end|>"
            f"<|tool_call|>file_read: {call_arg}<|tool_result|>{obs}<|tool_response|>"
            f"'{path}' sets status='ok', build_id={val}, and max_retries=3."
        )
        return prompt, resp

    def _gen_file_write(self) -> Tuple[str, str]:
        path = f"workspace/note_{self._rng.randint(1, 99)}.txt"
        body = f"status=ready_run_{self._rng.randint(10, 99)}"
        denied = self._rng.random() < 0.2
        prompt = self._pick([
            f"Write '{body}' to {path}.",
            f"Create {path} with content: {body}",
            f"Save '{body}' inside {path}.",
        ])
        if denied:
            obs = "ERROR: External action 'file_write' requires explicit user confirmation"
            ans = f"Writing to '{path}' requires explicit Tier 0 user confirmation before I can modify the workspace."
        else:
            obs = f"FILE_WRITTEN path={path} bytes={len(body)}"
            ans = f"Done — wrote {len(body)} bytes to '{path}'."
        resp = (
            f"<|thought|>The user wants to create or update '{path}'. I should invoke file_write.<|thought_end|>"
            f"<|tool_call|>file_write: {path} | {body}<|tool_result|>{obs}<|tool_response|>{ans}"
        )
        return prompt, resp

    def _gen_cmd(self) -> Tuple[str, str]:
        folder = self._pick(["aris", "tests", "models", "docs", "workspace", "scripts"])
        tag = f"run_{self._rng.randint(10, 99)}"
        command, obs_body, summary = self._pick([
            (f"dir /b {folder}", f"init.py\n{tag}.log", f"Command Prompt listed init.py and {tag}.log inside {folder}."),
            (f"echo {tag}", tag, f"Command Prompt echoed {tag}."),
            (f"findstr /c:{tag} {folder}\\app.py", f"{folder}\\app.py:42: {tag}", f"Found {tag} on line 42 of {folder}\\app.py."),
            ("git status -s", f"M {folder}/config.py", f"Git status shows {folder}/config.py is modified."),
            ("python --version", "Python 3.12+", "Command Prompt reported the active Python version."),
        ])
        prompt = self._pick([
            f"Run '{command}' in Command Prompt.",
            f"Use cmd to execute: {command}",
            f"Open Command Prompt and run {command}.",
            f"Execute `{command}` via cmd.",
        ])
        obs = f"EXIT=0\n{obs_body}"
        resp = (
            f"<|thought|>The user explicitly requested running '{command}' via Command Prompt. I should use cmd.<|thought_end|>"
            f"<|tool_call|>cmd: {command}<|tool_result|>{obs}<|tool_response|>{summary}"
        )
        return prompt, resp

    def _gen_powershell(self) -> Tuple[str, str]:
        folder = self._pick(["aris", "tests", "models", "docs", "workspace"])
        cnt = self._rng.randint(2, 48)
        ext = self._pick([".py", ".md", ".json", ".pt"])
        ps_cmd, obs_body, summary = self._pick([
            (f"(Get-ChildItem {folder}/*{ext}).Count", str(cnt), f"PowerShell found {cnt} {ext} files in {folder}/."),
            (f"Test-Path {folder}/index_{cnt}.txt", "True", f"PowerShell confirmed {folder}/index_{cnt}.txt exists."),
            (f"Get-Content {folder}/log_{cnt}.txt -TotalCount 3", f"entry_{cnt}", f"PowerShell read the first 3 lines of {folder}/log_{cnt}.txt (entry_{cnt})."),
            (f"Select-String -Path {folder}/*.py -Pattern 'step_{cnt}'", f"step_{cnt} matched", f"PowerShell matched 'step_{cnt}' in {folder}/*.py."),
        ])
        prompt = self._pick([
            f"Run `{ps_cmd}` in PowerShell.",
            f"Use PowerShell to run: {ps_cmd}",
            f"Execute this PowerShell command: {ps_cmd}",
            f"In PowerShell, check: {ps_cmd}",
        ])
        obs = f"EXIT=0\n{obs_body}"
        resp = (
            f"<|thought|>The user wants to run a PowerShell command (`{ps_cmd}`). I should use powershell.<|thought_end|>"
            f"<|tool_call|>powershell: {ps_cmd}<|tool_result|>{obs}<|tool_response|>{summary}"
        )
        return prompt, resp

    def _gen_browser_search(self) -> Tuple[str, str]:
        lib = self._pick(["PyTorch", "SQLite", "Arrow", "NumPy", "BPE", "CUDA", "GradScaler", "FastAPI"])
        topic = self._pick(["memory layout", "async streaming", "WAL concurrency", "FP16 scaling", "tokenization", "benchmark"])
        ver = f"v{self._rng.randint(1, 4)}.{self._rng.randint(0, 9)}"
        query = f"{lib} {topic} {ver} documentation"
        obs = f"{lib} {ver}: {topic} reference recommends bounded buffers and explicit error checks."
        summary = f"Search results for '{query}' note that {lib} {ver} {topic} recommends bounded buffers and explicit error checks."
        prompt = self._pick([
            f"Search the web for {query}.",
            f"Use the browser to look up {query}.",
            f"Find online documentation for {query}.",
            f"Look up {query} via browser search.",
        ])
        resp = (
            f"<|thought|>The user is asking for external web information on '{query}'. I should use browser_search.<|thought_end|>"
            f"<|tool_call|>browser_search: {query}<|tool_result|>{obs}<|tool_response|>{summary}"
        )
        return prompt, resp

    def _gen_image_analyze(self) -> Tuple[str, str]:
        img_path = f"workspace/upload_{self._rng.randint(1, 99)}.png"
        w, h = self._pick([(128, 128), (256, 256), (640, 480), (1024, 768)])
        sz = self._rng.randint(2400, 95000)
        prompt = self._pick([
            f"Analyze the uploaded image at {img_path}.",
            f"Check the dimensions and format of {img_path}.",
            f"Inspect image metadata for {img_path}.",
        ])
        obs = f"IMAGE_INFO format=PNG width={w} height={h} bit_depth=8 channels=3 size_bytes={sz}"
        resp = (
            f"<|thought|>The user wants to inspect the image '{img_path}'. I should invoke image_analyze.<|thought_end|>"
            f"<|tool_call|>image_analyze: {img_path}<|tool_result|>{obs}<|tool_response|>"
            f"'{img_path}' is an 8-bit 3-channel PNG image measuring {w}x{h} pixels ({sz} bytes)."
        )
        return prompt, resp

    def _gen_image_generate(self) -> Tuple[str, str]:
        out_path = f"workspace/render_{self._rng.randint(1, 99)}.png"
        palette = self._pick(["sunset", "cobalt", "emerald", "amber", "violet", "arctic"])
        motif = self._pick(["gradient", "neural grid", "wave", "horizon", "lattice", "prism"])
        desc = f"{palette} {motif} #{self._rng.randint(1, 50)}"
        sz = self._rng.randint(1800, 9500)
        prompt = self._pick([
            f"Generate an image of '{desc}' and save it to {out_path}.",
            f"Create a PNG for '{desc}' at {out_path}.",
            f"Render '{desc}' as an image file at {out_path}.",
        ])
        obs = f"IMAGE_GENERATED path={out_path} width=128 height=128 bytes={sz}"
        resp = (
            f"<|thought|>The user wants to generate an image for '{desc}' at '{out_path}'. I should use image_generate.<|thought_end|>"
            f"<|tool_call|>image_generate: {out_path} | {desc}<|tool_result|>{obs}<|tool_response|>"
            f"Generated a 128x128 PNG for '{desc}' at '{out_path}' ({sz} bytes)."
        )
        return prompt, resp

    def _gen_audio_analyze(self) -> Tuple[str, str]:
        wav_path = f"workspace/clip_{self._rng.randint(1, 99)}.wav"
        dur = round(self._rng.uniform(0.5, 4.5), 2)
        prompt = self._pick([
            f"Analyze the audio file {wav_path}.",
            f"Check the duration and sample rate of {wav_path}.",
        ])
        obs = f"AUDIO_INFO format=WAV channels=1 sample_rate=16000 duration_sec={dur:.2f} rms=0.1768 peak=0.2500"
        resp = (
            f"<|thought|>The user wants to inspect the audio file '{wav_path}'. I should use audio_analyze.<|thought_end|>"
            f"<|tool_call|>audio_analyze: {wav_path}<|tool_result|>{obs}<|tool_response|>"
            f"'{wav_path}' is a mono 16kHz WAV file lasting {dur:.2f} seconds (RMS 0.1768, peak 0.2500)."
        )
        return prompt, resp

    def _gen_voice_generate(self) -> Tuple[str, str]:
        wav_path = f"workspace/voice_{self._rng.randint(1, 99)}.wav"
        noun = self._pick(["System", "Pipeline", "Checkpoint", "Verification", "Audio", "Module"])
        state = self._pick(["ready", "online", "complete", "verified", "active"])
        text = f"{noun} {self._rng.randint(1, 20)} {state}"
        dur = round(max(0.3, 0.12 * len(text.split())), 2)
        sz = int(16000 * dur * 2) + 44
        prompt = self._pick([
            f"Generate an audio clip saying '{text}' at {wav_path}.",
            f"Synthesize voice output for '{text}' into {wav_path}.",
            f"Create a WAV voice recording of '{text}' at {wav_path}.",
        ])
        obs = f"AUDIO_GENERATED path={wav_path} duration_sec={dur:.2f} bytes={sz}"
        resp = (
            f"<|thought|>The user wants to synthesize audio for '{text}' at '{wav_path}'. I should use voice_generate.<|thought_end|>"
            f"<|tool_call|>voice_generate: {wav_path} | {text}<|tool_result|>{obs}<|tool_response|>"
            f"Generated WAV audio for '{text}' at '{wav_path}' ({dur:.2f}s, {sz} bytes)."
        )
        return prompt, resp

    def generate_sample(self, tool_name: str) -> Tuple[str, str]:
        """Generates one fresh non-memorizing (prompt, response) trace for `tool_name`."""
        dispatch = {
            "calc": self._gen_calc,
            "memory_search": self._gen_memory_search,
            "file_open": self._gen_file_open,
            "file_read": self._gen_file_read,
            "file_write": self._gen_file_write,
            "cmd": self._gen_cmd,
            "powershell": self._gen_powershell,
            "browser_search": self._gen_browser_search,
            "image_analyze": self._gen_image_analyze,
            "image_generate": self._gen_image_generate,
            "audio_analyze": self._gen_audio_analyze,
            "voice_generate": self._gen_voice_generate,
        }
        if tool_name not in dispatch:
            raise ValueError(f"Unknown Gen 4 tool '{tool_name}'. Expected one of {ALL_GEN4_TOOLS}")
        return dispatch[tool_name]()

    def generate_chain_sample(self) -> Tuple[str, str]:
        """Generates a multi-step (2–3 tool) closed-loop chaining trace."""
        chain_kind = self._rng.randrange(3)
        if chain_kind == 0:
            path = self._rand_path()
            a, b = self._rng.randint(10, 90), self._rng.randint(2, 9)
            out_path = f"workspace/summary_{self._rng.randint(1, 99)}.txt"
            prompt = f"Read {path}, multiply its value by {b}, and write the result to {out_path}."
            obs1 = f"value = {a}"
            prod = a * b
            obs2 = f"FILE_WRITTEN path={out_path} bytes={len(str(prod))}"
            resp = (
                f"<|thought|>First read {path}, then compute value * {b} with calc, then save to {out_path}.<|thought_end|>"
                f"<|tool_call|>file_read: {path}<|tool_result|>{obs1}<|tool_response|>"
                f"<|tool_call|>calc: {a} * {b}<|tool_result|>{prod}<|tool_response|>"
                f"<|tool_call|>file_write: {out_path} | {prod}<|tool_result|>{obs2}<|tool_response|>"
                f"Read value={a} from '{path}', computed {a} * {b} = {prod}, and wrote {prod} to '{out_path}'."
            )
            return prompt, resp
        elif chain_kind == 1:
            img = f"workspace/gen_{self._rng.randint(1, 99)}.png"
            desc = f"cobalt grid #{self._rng.randint(1, 50)}"
            prompt = f"Generate an image for '{desc}' at {img} and verify its dimensions."
            resp = (
                f"<|thought|>First generate the PNG with image_generate, then verify it with image_analyze.<|thought_end|>"
                f"<|tool_call|>image_generate: {img} | {desc}<|tool_result|>IMAGE_GENERATED path={img} width=128 height=128 bytes=3120<|tool_response|>"
                f"<|tool_call|>image_analyze: {img}<|tool_result|>IMAGE_INFO format=PNG width=128 height=128 bit_depth=8 channels=3 size_bytes=3120<|tool_response|>"
                f"Generated '{img}' for '{desc}' and verified it is a 128x128 3-channel PNG (3120 bytes)."
            )
            return prompt, resp
        else:
            topic = f"module_{self._rng.randint(1, 50)} spec"
            prompt = f"Check memory for {topic}, and if missing search the web."
            resp = (
                f"<|thought|>Check memory_search first; if empty, fall back to browser_search.<|thought_end|>"
                f"<|tool_call|>memory_search: {topic}<|tool_result|>NO_MATCHING_MEMORY<|tool_response|>"
                f"<|tool_call|>browser_search: {topic}<|tool_result|>{topic}: online spec found.<|tool_response|>"
                f"Memory had no entry for '{topic}', so I searched online and found: {topic}: online spec found."
            )
            return prompt, resp

    def iter_tool_samples(self, tools: Optional[Tuple[str, ...]] = None) -> Iterator[Tuple[str, str, str]]:
        """Yields balanced round-robin `(tool_name, prompt, response)` tuples across all tools + chains."""
        active_tools = tools or ALL_GEN4_TOOLS
        while True:
            order = list(active_tools)
            self._rng.shuffle(order)
            for t in order:
                p, r = self.generate_sample(t)
                yield t, p, r
            cp, cr = self.generate_chain_sample()
            yield "chain", cp, cr

    def export_per_tool_jsonl(self, out_dir: Path, count_per_tool: int = 500) -> Dict[str, Path]:
        """Writes one separate `.jsonl` training file per tool plus `chains.jsonl` into `out_dir`."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        written: Dict[str, Path] = {}
        for tool in ALL_GEN4_TOOLS:
            fp = out_path / f"{tool}.jsonl"
            with open(fp, "w", encoding="utf-8") as f:
                for _ in range(count_per_tool):
                    prompt, response = self.generate_sample(tool)
                    row = {"tool": tool, "instruction": prompt, "response": response}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written[tool] = fp
        chain_fp = out_path / "chains.jsonl"
        with open(chain_fp, "w", encoding="utf-8") as f:
            for _ in range(count_per_tool):
                cp, cr = self.generate_chain_sample()
                f.write(json.dumps({"tool": "chain", "instruction": cp, "response": cr}, ensure_ascii=False) + "\n")
        written["chain"] = chain_fp
        return written

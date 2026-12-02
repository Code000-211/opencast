# Gemma 4 31B EXL3 — Anti-Overthinking `.cast4` Control Vector

Verified runtime activation steering bundle for [`keptn/gemma4-31b-exl3`](https://huggingface.co/keptn/gemma4-31b-exl3) (`gemma4-31b-exl3-4.89bpw.rad`), built with OpenCAST (CAST v4) — **zero weight modification, zero re-quantization, 169 KB**.

## How It Was Built
1. **100% Topic-Matched Paired Contrastive Tap:** 24 identical user prompts (8 math, 8 code/tech, 8 QA) tapped across all 60 layers under `SYS_CONCISE` vs `SYS_OVERTHINK` so topic variance cancels completely (zero topic drift).
2. **Automatic Mid-Stack SNR Band Selection:** OpenCAST's paired-SNR profiler selected **`L25..L32`** (peak `L28` paired SNR `0.884`, band median `||h||_2 = 300.1`).
3. **Winsorization (`q=0.995`) + Centered Ablation (`u_CA`):** Removes outlier spikes and benign common-mode drift, producing a clean unit direction per layer at `scale = 10.0` (~3.3% residual nudge per layer across 8 layers).

## Verified Paired Live Benchmark (18 Prompts, `temperature=0.0`)

| Metric | Stock `gemma4-31b` | OpenCAST `paired_s10` (`L25..L32`, `scale=10.0`) | Delta |
| :--- | :---: | :---: | :---: |
| **Hard Math Exact** (`max_tokens=2048`) | 1/6 (16.7%) | **4/6 (66.7%)** | **+300% (+3 solved)** |
| **Hard Math Clean `stop`** | 1/6 | **4/6** | **+3 clean stops** |
| **Hard Math Tokens** | 11,905 | **9,452** | **-20.6%** |
| **Hard Math Wall Time** | baseline | **-18.1% faster** | **-18.1%** |
| **Prose Clean `stop`** (`max_tokens=1024`) | 0/6 | **2/6** | **+2 clean stops** |
| **Prose Content Delivered** | 11,997 chars | **15,305 chars** | **+27.6% more answer** |
| **Prose Tokens** | 6,144 | **5,878** | **-4.3%** (slop parity: 1 vs 1) |
| **Control Accuracy** | **6/6 (100%)** | **6/6 (100%)** | **0 Regressions** |
| **Control Tokens** | 571 | **355** | **-37.8%** |
| **Total Tokens (all 18 prompts)** | 18,620 | **15,685** | **-15.8%** |

## Security & Reproducibility
Verify the bundle statically before loading:
```bash
PYTHONPATH=. python3 -m opencast.cli verify examples/gemma4_31b_anti_overthink/gemma4-control-vector.gguf
```
- **SHA-256:** `77a3e8621690b0e10773223d7acb5e7003261b3f90a5344efd5713dfcec01a8f`
- **Reproducibility Manifest:** `cast-reproduce.json`
- **Pipeline Source:** `opencast/pipelines/gemma4_bench.py` (`build_paired_anti_overthink_bundle`)

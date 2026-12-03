# OpenCAST v0.6 — Phase-Split Hook, erster 10-Architektur-Lauf (Stand: Zwischenergebnis)

**Status: Ziel NICHT erreicht.** Dieser Lauf (`v06_pipeline_state.json`) ist der ehrliche erste Stand, nicht das Endergebnis.
Ziel war `-30%..-50%` Tokens bei `>= Stock` Score. Erreicht wurde das nur auf `qwen3.8-27b-iq4r`.

## Finaler 12-Task Live-Benchmark (6 BigCodeBench-Hard + 6 Agentic Traces), Stock vs. v0.6

| Modell | Stock | v0.6 | Score-Delta | Token-Delta |
| :--- | :---: | :---: | :---: | :---: |
| `qwen3.8-27b-iq4r` | 4/12 (24.466) | **7/12** (19.292) | **+0.2500** | **-21.1%** |
| `flint-iq8r` | 4/12 (24.692) | **6/12** (22.532) | **+0.1667** | -8.8% |
| `muse-glimmer-30b-iq4r-v4` | 5/12 (23.046) | 6/12 (21.543) | +0.0833 | -6.5% |
| `qwen3.6-35b-a3b-iq8r` | 3/12 | 3/12 | 0 | -1.3% |
| `ling-3.0-tiny-iq8r` | 2/12 | 2/12 | 0 | +0.7% |
| `qwen3.8-next-flash-iqr-v4` | 4/12 | 3/12 | -0.0833 | -2.2% |
| `minicpm5-2b-iq8r` | 3/12 | 2/12 | -0.0833 | -2.8% |
| `inkling-2-mini-iq4r` | 7/12 | 6/12 | -0.0833 | +7.0% |
| `gemma4-26b-a4b-dflash-i8` | 3/12 | 1/12 | -0.1667 | +10.6% |
| `gemma4-31b-exl3` | 8/12 | 5/12 | -0.2500 | +15.8% |
| **Summe** | **43/120** | **41/120** | | **-1.08%** (v0.5 Static: ca. -5.7%) |

LightGBM v3 LOMO-CV (13 "Modelle" inkl. historischer HY4-Flash-Experimente): Top-1 Regret `0.671`, Top-2 Regret `0.298`.
Das ist deutlich schlechter als die `0.0259` / `0.0030` der v0.5-Prefill-Konfigurationen, weil die Zielgrösse jetzt
ein verrauschter 6-Task-Utility-Wert ist.

## Bekannte Ursachen (im Code verifiziert)

1. **Keine echte Phasen-Trennung.** `compute_phase_steering` schaltet nach `decode_step < think_phase_cap (1600)`,
   nicht nach `</think>`. Der Answer-Spezialist wird praktisch nie erreicht; `anti_overthink` (Expert 0, additiv)
   läuft über die komplette Antwort inkl. Code. Das passt zu den Einbrüchen auf Code-lastigen Modellen.
2. **Geteilter Zustand über Sequenzen.** `RuntimeState` ist ein einziger `thread_local`-Zustand. Der Benchmark läuft mit
   4 gleichzeitigen Requests (`max-num-seqs: 4`); jeder neue Prefill setzt `decode_step`/`active_route` für alle zurück.
3. **Router ist ein Platzhalter.** Im `.ocv6` dient `W = Expert-Richtungen`, `mu = 0` als Router, nicht der trainierte
   LightGBM-Router (F1 0.92-0.95). Der Prefill-Routing-Schritt nutzt ausserdem nur das letzte Token des gepackten Batches.
4. **Rauschen.** SPSA-Auswahl auf 6 Tasks (4 davon liegen auch in der 12er-Suite) = Winner's Curse; der Stock-Lauf selbst
   schwankt um ±1-2 Tasks (z. B. `minicpm5` Stock 2/12 im v0.5-Lauf, 3/12 hier).

Nächster Schritt: Phase-Erkennung über `RadBatch::token_ids` (`</think>`) und Zustand pro `seq_ids`.

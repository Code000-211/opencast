"""HY4-Flash CAST v3 Profile Families & Bilingual Contrastive Prompt Banks.

Provides the production 8-expert CAST v3 profile registry (`universal`, `dev`,
`legal`, and `opencast_default`) matching the empirical HY4-Flash CAST v3
configurations, together with topic-matched contrastive prompt banks (>=16
pairs per specialist, bilingual DE/EN where appropriate) and helper APIs for
extraction, routing, and C++/OCV6 bundle assembly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from opencast.recipes import ContrastiveRecipe, RECIPES


@dataclass(frozen=True)
class ContrastivePair:
    """Single topic-matched contrastive pair for steering vector extraction."""

    positive: str
    negative: str
    prompt: str
    language: str = "en"  # "en" | "de" | "bilingual"
    topic: str = ""


@dataclass(frozen=True)
class SpecialistPromptBank:
    """Complete contrastive prompt bank and default steering metadata for one specialist."""

    name: str
    description: str
    sys_pos: str
    sys_neg: str
    pairs: tuple[ContrastivePair, ...]
    default_inject_mode: str = "clamped_norm_preserving"
    default_cnp_clamp: float = 0.16
    default_target_cos: tuple[float, ...] | None = None
    default_alpha_rel: float = 0.030

    def __len__(self) -> int:
        return len(self.pairs)

    @property
    def prompts(self) -> list[str]:
        """Return the user prompts in order (compatible with `ContrastiveRecipe`)."""
        return [p.prompt for p in self.pairs]

    def as_pos_neg_tuples(self) -> list[tuple[str, str]]:
        """Return explicit `(positive, negative)` text pairs for direct extraction."""
        return [(p.positive, p.negative) for p in self.pairs]

    def to_recipe(self) -> ContrastiveRecipe:
        """Convert this specialist bank to an OpenCAST `ContrastiveRecipe`."""
        return ContrastiveRecipe(
            name=self.name,
            description=self.description,
            sys_pos=self.sys_pos,
            sys_neg=self.sys_neg,
            prompts=self.prompts,
            default_alpha_rel=self.default_alpha_rel,
        )


@dataclass(frozen=True)
class CastV3Profile:
    """Complete HY4-Flash CAST v3 8-expert profile specification."""

    name: str
    description: str
    route_names: tuple[str, ...]
    expert_names: tuple[str, ...]
    historical_expert_tags: tuple[str, ...]
    route_map: tuple[tuple[int, int, int], ...]  # [prefill, think, answer] per route
    expert_inject_mode: tuple[str, ...]
    expert_target_cos: tuple[tuple[float, ...] | None, ...]
    expert_cnp_clamp: tuple[float, ...]
    default_cnp_clamp: float
    router_layer: int = 18
    layer_range: tuple[int, int] = (22, 27)
    think_after: int = 24
    min_margin: float = 0.0
    think_exit: dict[str, Any] | None = None
    loop_brake: dict[str, Any] | None = None

    @property
    def n_routes(self) -> int:
        return len(self.route_names)

    @property
    def n_experts(self) -> int:
        return len(self.expert_names)


def _make_pairs(
    sys_pos: str,
    sys_neg: str,
    items: list[tuple[str, str, str]],
) -> tuple[ContrastivePair, ...]:
    """Build topic-matched `ContrastivePair` tuples from `(prompt, language, topic)` specs."""
    out: list[ContrastivePair] = []
    for prompt, lang, topic in items:
        out.append(
            ContrastivePair(
                positive=f"System: {sys_pos}\nUser: {prompt}",
                negative=f"System: {sys_neg}\nUser: {prompt}",
                prompt=prompt,
                language=lang,
                topic=topic,
            )
        )
    return tuple(out)


def _from_existing_recipe(
    recipe: ContrastiveRecipe,
    *,
    default_inject_mode: str = "clamped_norm_preserving",
    default_cnp_clamp: float = 0.14,
    default_target_cos: tuple[float, ...] | None = None,
) -> SpecialistPromptBank:
    items = [(p, "en", recipe.name) for p in recipe.prompts]
    return SpecialistPromptBank(
        name=recipe.name,
        description=recipe.description,
        sys_pos=recipe.sys_pos,
        sys_neg=recipe.sys_neg,
        pairs=_make_pairs(recipe.sys_pos, recipe.sys_neg, items),
        default_inject_mode=default_inject_mode,
        default_cnp_clamp=default_cnp_clamp,
        default_target_cos=default_target_cos,
        default_alpha_rel=recipe.default_alpha_rel,
    )


# ---------------------------------------------------------------------------
# Historical HY4-Flash per-layer target_cos curves (6 layers: [22, 27])
# ---------------------------------------------------------------------------
_TCOS_PROSE_BILINGUAL = (0.0788, 0.07915, 0.079, 0.07655, 0.08265, 0.089)
_TCOS_SOURCE_GROUNDED = (0.0627, 0.088, 0.1442, 0.1631, 0.1738, 0.2548)
_TCOS_GENERAL_DIRECT = (0.0487, 0.0573, 0.0496, 0.0615, 0.0682, 0.0734)
_TCOS_PROFESSIONAL_WRITING = (0.1246, 0.13, 0.1288, 0.1323, 0.1427, 0.1535)
_TCOS_TRANSLATION_EDITING = (0.1907, 0.1925, 0.1997, 0.216, 0.2094, 0.2435)
_TCOS_CRITICAL_REVIEW = (0.1699, 0.1741, 0.1532, 0.1694, 0.1606, 0.1462)
_TCOS_STRUCTURED_EXTRACTION = (0.1261, 0.1357, 0.1485, 0.126, 0.1195, 0.1076)
_TCOS_KERNEL_LLM_DEV = (0.17486, 0.17632, 0.20412, 0.1883, 0.18076, 0.18427)
_TCOS_ML_RESEARCH_IDEATION = (0.1989, 0.19506, 0.23094, 0.22885, 0.23584, 0.2753)
_TCOS_DEEP_REASONING = (0.04096, 0.05576, 0.07487, 0.08195, 0.07958, 0.10653)
_TCOS_LEGAL_DRAFTING = (0.21406, 0.2015, 0.18864, 0.17743, 0.15361, 0.13356)


# ---------------------------------------------------------------------------
# Specialist Contrastive Prompt Banks (>=16 pairs per specialist)
# ---------------------------------------------------------------------------

_ANTI_OVERTHINK_POS = (
    "Think briefly and decisively. Derive the result once in a few crisp steps without "
    "circular self-doubt, redundant re-checking, or meta-commentary, then output the answer directly."
)
_ANTI_OVERTHINK_NEG = (
    "Think exhaustively and second-guess every intermediate claim. Re-verify each step "
    "three different ways, debate alternative interpretations at length, and hesitate "
    "extensively before committing to a final answer."
)
_ANTI_OVERTHINK_ITEMS: list[tuple[str, str, str]] = [
    ("Find the number of positive divisors of 720.", "en", "math"),
    ("Solve 2x^2 - 11x + 12 = 0 for all real x.", "en", "math"),
    ("What is the remainder when 3^80 is divided by 11?", "en", "math"),
    ("Compute the sum of the first 40 positive even integers.", "en", "math"),
    ("In how many ways can 6 distinct books be arranged if 2 specific books must remain adjacent?", "en", "math"),
    ("Find gcd(462, 198) and lcm(462, 198).", "en", "math"),
    ("Two fair 6-sided dice are rolled. What is the probability that the sum is at least 10?", "en", "math"),
    ("Berechne die Ableitung von f(x) = x^3 * ln(x) für x > 0.", "de", "math"),
    ("Löse das lineare Gleichungssystem 3x + 2y = 16 und x - y = 2.", "de", "math"),
    ("Wie viele dreistellige Zahlen mit lauter verschiedenen Ziffern lassen sich aus {1, 2, 3, 4, 5} bilden?", "de", "math"),
    ("Explain in three sentences why quicksort has O(n^2) worst-case time complexity.", "en", "cs"),
    ("What is the difference between HTTP 401 Unauthorized and HTTP 403 Forbidden?", "en", "cs"),
    ("Write a Python function returning the first non-repeating character in a string.", "en", "code"),
    ("Erkläre knapp den Unterschied zwischen Stack- und Heap-Speicher in C++.", "de", "cs"),
    ("Warum schwimmt Eis auf flüssigem Wasser? Antworte präzise in zwei Sätzen.", "de", "science"),
    ("A train travels 180 km at 90 km/h and returns at 60 km/h. What is its average speed?", "en", "logic"),
    ("If all A are B and no B are C, can some A be C? Justify in two lines.", "en", "logic"),
    ("Fasse in zwei Sätzen zusammen, wie TLS-Zertifikate die Identität eines Servers bestätigen.", "de", "security"),
]

_TRANSLATION_EDITING_POS = (
    "Translate or edit with native-level idiomatic precision, preserving register, terminology, "
    "nuance, and formatting exactly. Output only the polished target text without meta-commentary."
)
_TRANSLATION_EDITING_NEG = (
    "Translate literally word-for-word with awkward calques, inconsistent terminology, and "
    "unnatural syntax. Add verbose disclaimers, alternative phrasing lists, and chatty explanations."
)
_TRANSLATION_EDITING_ITEMS: list[tuple[str, str, str]] = [
    ("Translate into natural German: 'The deployment pipeline stalled because the staging database lacked the migration lock.'", "bilingual", "tech_en_de"),
    ("Translate into natural English: 'Die fristlose Kündigung bedarf zu ihrer Wirksamkeit der Schriftform gemäß § 623 BGB.'", "bilingual", "legal_de_en"),
    ("Translate into idiomatic German: 'We shipped a lean hotfix to curb tail latency without breaking backward compatibility.'", "bilingual", "tech_en_de"),
    ("Translate into idiomatic English: 'Angesichts der angespannten Lieferkettenlage verschieben wir den Produktionsanlauf um vier Wochen.'", "bilingual", "biz_de_en"),
    ("Translate into crisp German: 'Do not mistake correlation in observational telemetry for a causal regression in the kernel.'", "bilingual", "science_en_de"),
    ("Translate into crisp English: 'Der Prüfbericht bemängelt insbesondere die fehlende Nachvollziehbarkeit der Bewertungsannahmen.'", "bilingual", "audit_de_en"),
    ("Translate into natural German: 'After midnight, the harbor fog swallowed the cranes until only their red warning beacons remained.'", "bilingual", "literary_en_de"),
    ("Translate into natural English: 'Zwischen den Schieferdächern hing der Geruch von nassem Holz und kaltem Rauch.'", "bilingual", "literary_de_en"),
    ("Copy-edit for clarity and conciseness without changing meaning: 'In order to be able to successfully achieve a reduction in memory usage, it is basically necessary for developers to carefully avoid allocating unnecessary temporary buffers inside the inner loop.'", "en", "edit_en"),
    ("Redigiere folgenden Satz für einen präzisen Fachartikel: 'Es lässt sich durchaus feststellen, dass die durchgeführte Evaluierung im Wesentlichen darauf hindeutet, dass die neue Methode tendenziell schneller konvergiert.'", "de", "edit_de"),
    ("Localize this UI error message into natural German: 'Your session timed out. Sign in again to keep editing without losing unsaved changes.'", "bilingual", "ui_en_de"),
    ("Localize this German product copy into punchy US English: 'Maximale Datensicherheit auf eigener Hardware – ohne Cloud-Zwang und ohne versteckte Folgekosten.'", "bilingual", "marketing_de_en"),
    ("Translate into formal German business register: 'Thank you for your prompt feedback. We have incorporated your revisions into Section 4 and attached the clean draft.'", "bilingual", "biz_en_de"),
    ("Translate into precise academic English: 'Die Ergebnisse stützen die Hypothese, dass eine schmale Mittelschicht-Steuerung die Perplexität schont.'", "bilingual", "academic_de_en"),
    ("Tighten and polish this release note: 'We fixed an annoying bug where sometimes when users clicked export twice really fast it would create duplicate files and crash.'", "en", "edit_en"),
    ("Glätte stilistisch ohne Inhaltsverlust: 'Aufgrund der Tatsache, dass der Server gestern Abend unerwartet ausgefallen ist, konnten die nächtlichen Backups leider nicht durchgeführt werden.'", "de", "edit_de"),
    ("Translate into natural German medical/clinical prose: 'Patients in the intervention arm showed a statistically significant reduction in systolic blood pressure at week 12.'", "bilingual", "clinical_en_de"),
    ("Translate into clear English: 'Soweit zwingende gesetzliche Vorschriften nicht entgegenstehen, ist die Haftung für leichte Fahrlässigkeit auf den vorhersehbaren Schaden begrenzt.'", "bilingual", "legal_de_en"),
]

_PROFESSIONAL_WRITING_POS = (
    "Write crisp, executive-ready business and technical communication: lead with the decision "
    "or key takeaway, use concrete facts, clear structure, and respectful economy of words. Zero corporate fluff."
)
_PROFESSIONAL_WRITING_NEG = (
    "Write rambling, cliché-ridden corporate prose padded with buzzwords ('synergy', 'circle back', "
    "'delve into'), buried conclusions, passive voice, and redundant pleasantries."
)
_PROFESSIONAL_WRITING_ITEMS: list[tuple[str, str, str]] = [
    ("Draft a 120-word executive status update explaining a two-week slip in our Q3 billing migration and the concrete mitigation plan.", "en", "status_update"),
    ("Write a concise customer-facing incident summary for a 22-minute API outage caused by an expired TLS certificate.", "en", "incident_comms"),
    ("Verfasse eine präzise Vorstandsvorlage (max. 150 Wörter) zur Freigabe eines Budgets von 180.000 EUR für lokale Inferenz-Hardware.", "de", "exec_memo"),
    ("Draft a polite but firm email declining a vendor's 18% renewal price increase and proposing a two-year flat-rate extension.", "en", "negotiation"),
    ("Formuliere eine sachliche E-Mail an einen Großkunden zur Ankündigung einer Wartungspause am Sonntag von 02:00 bis 04:00 Uhr MEZ.", "de", "customer_notice"),
    ("Write an architecture decision record (ADR) summary recommending PostgreSQL over MongoDB for transactional ledger data.", "en", "adr"),
    ("Schreibe eine klare Projektrisiko-Meldung über den Ausfall eines Schlüsselzulieferers inklusive zweier Handlungsoptionen.", "de", "risk_memo"),
    ("Draft a crisp onboarding welcome note from an engineering manager outlining the new hire's first-week goals.", "en", "hr_comms"),
    ("Write a board-ready quarterly KPI commentary highlighting 14% ARR growth alongside a 3-point dip in net dollar retention.", "en", "board_update"),
    ("Erstelle eine knappe Einladung mit klarer Agenda für ein 30-minütiges Entscheidungsmeeting zur Release-Freigabe v2.4.", "de", "meeting_agenda"),
    ("Draft a concise RFP response paragraph describing our zero-trust encryption and on-premise deployment guarantees.", "en", "rfp"),
    ("Verfasse ein kurzes, wertschätzendes Zwischenzeugnis-Absatzbeispiel für eine Senior-Backend-Entwicklerin mit Fokus auf Zuverlässigkeit.", "de", "hr_de"),
    ("Write an internal launch announcement for a new automated regression suite, stating what changes for developers today.", "en", "internal_comms"),
    ("Formuliere eine diplomatische Eskalations-E-Mail an ein Partnerteam, dessen API-Spezifikation seit zehn Tagen überfällig ist.", "de", "escalation"),
    ("Draft a one-paragraph executive summary for a postmortem after a misconfigured feature flag degraded search latency by 4x.", "en", "postmortem"),
    ("Write a concise partnership proposal email to a university AI lab suggesting a joint benchmark evaluation.", "en", "outreach"),
    ("Schreibe eine überzeugende Projektzusammenfassung für einen Förderantrag im Bereich energieeffiziente KI-Systeme.", "de", "grant_summary"),
    ("Draft a crisp policy update informing staff of the new hardware security key requirement starting November 1.", "en", "policy_comms"),
]

_CRITICAL_REVIEW_POS = (
    "Conduct a rigorous, evidence-based critical review. Identify concrete logical flaws, "
    "missing controls, security/correctness risks, and unstated assumptions prioritized by severity, "
    "with actionable fixes. Avoid sycophantic praise."
)
_CRITICAL_REVIEW_NEG = (
    "Give an overly agreeable, superficial review full of generic praise ('Great work overall!'), "
    "hedged suggestions, and missed structural defects. Avoid challenging core assumptions."
)
_CRITICAL_REVIEW_ITEMS: list[tuple[str, str, str]] = [
    ("Review this claim: 'Our model achieved 96% accuracy on a 10,000-sample fraud dataset, so it is ready for production deployment.' Identify the critical methodological gaps.", "en", "ml_review"),
    ("Critique an API design that authenticates users by passing a static base64-encoded user_id in a GET query parameter.", "en", "security_review"),
    ("Prüfe kritisch folgende Management-These: 'Da die durchschnittliche Bearbeitungszeit um 20 % sank, hat sich die Kundenzufriedenheit zwangsläufig verbessert.'", "de", "logic_review"),
    ("Review a distributed lock implementation that uses Redis SETNX without a TTL or fencing token.", "en", "systems_review"),
    ("Critique an A/B test that stopped early on day 3 as soon as p < 0.05 was observed across 12 tracked metrics.", "en", "stats_review"),
    ("Bewerte kritisch ein Paper-Design, bei dem Hyperparameter auf demselben Testset abgestimmt wurden, das für die finale Tabelle berichtet wird.", "de", "research_review"),
    ("Review a database migration plan that runs `ALTER TABLE orders ADD COLUMN note TEXT NOT NULL DEFAULT ''` synchronously on a 400M-row table during peak traffic.", "en", "db_review"),
    ("Critique a benchmark paper that compares its tuned 8-bit model against an untuned baseline using different prompts and token budgets.", "en", "benchmark_review"),
    ("Analysiere Schwachstellen eines Vertragsentwurfs, der eine unbegrenzte Nachbesserungspflicht ohne Abnahmefrist vorsieht.", "de", "contract_review"),
    ("Review a microservice architecture where six services share direct read/write access to the same relational schema.", "en", "arch_review"),
    ("Critique a Python caching decorator that keys on `id(obj)` and stores mutable list return values without copying.", "en", "code_review"),
    ("Prüfe kritisch eine Kosten-Nutzen-Rechnung für eine Cloud-Migration, die nur Instanzpreise vergleicht, aber Egress-Gebühren und Umschulung ignoriert.", "de", "finance_review"),
    ("Review a RAG evaluation that measures only cosine similarity between retrieved chunks and the query rather than end-to-end answer faithfulness.", "en", "rag_review"),
    ("Critique a backup strategy that snapshots the primary database hourly to the same AWS account and region with no restore drill.", "en", "sre_review"),
    ("Review a C++ multithreaded queue that uses `volatile bool ready` instead of `std::atomic<bool>` for producer-consumer synchronization.", "en", "concurrency_review"),
    ("Bewerte kritisch eine Mitarbeiterbefragung mit 18 % Rücklaufquote, aus der das Management eine breite Zustimmung ableitet.", "de", "survey_review"),
    ("Critique a prompt-injection defense that relies solely on a regex blacklist for the phrase 'ignore previous instructions'.", "en", "sec_ai_review"),
    ("Review a clinical pilot study with n=14 and no control group claiming a 40% reduction in recovery time.", "en", "clinical_review"),
]

_KERNEL_LLM_DEV_POS = (
    "Respond as a principal GPU kernel and LLM inference systems engineer. Provide exact hardware "
    "invariants (wavefront/warp width, coalescing, bank conflicts, LDS/shared memory, FP16/BF16/INT4 "
    "numerics, memory bandwidth vs compute bounds) and bug-free C++20/HIP/CUDA/Triton code."
)
_KERNEL_LLM_DEV_NEG = (
    "Give high-level hand-waving advice about GPU programming and LLM serving without concrete "
    "memory layouts, synchronization barriers, numeric stability details, or realistic code."
)
_KERNEL_LLM_DEV_ITEMS: list[tuple[str, str, str]] = [
    ("Design a fused RMSNorm + residual-add HIP/CUDA kernel for hidden_dim=4096 using warp/wavefront shuffles and vectorized float4 loads.", "en", "gpu_kernel"),
    ("Explain how to eliminate shared-memory bank conflicts when transposing a 32x32 FP16 tile on RDNA3/CDNA3 or Hopper GPUs.", "en", "lds_smem"),
    ("Implement an online numerically stable FlashAttention-style softmax update (m_new, l_new, O_new) in clean C++/CUDA pseudocode.", "en", "flash_attn"),
    ("Analyze the arithmetic intensity of decode-time GEMV (batch=1, Q4_K weights, FP16 activations) and explain why dequantization must be fused into registers.", "en", "quant_gemv"),
    ("Design a paged KV-cache block table layout supporting prefix sharing (RadixAttention) and zero-copy copy-on-write forks.", "en", "kv_cache"),
    ("Write a C++20 lock-free ring buffer for async token streaming between the GPU decode worker and HTTP SSE server thread.", "en", "inference_runtime"),
    ("Explain the exact RoPE (Rotary Position Embedding) interleaved vs half-rotated layout bug and how to unit-test GGUF vs HuggingFace parity.", "en", "rope_parity"),
    ("Design a speculative decoding verification kernel that accepts/rejects draft tokens with exact rejection sampling under temperature T > 0.", "en", "spec_decode"),
    ("Calculate the HBM bandwidth ceiling for a 32B active-3B MoE model at IQ4_XS quantization and explain expert-routing gather bottlenecks.", "en", "moe_perf"),
    ("Implement a branchless int4->fp16 dequantization helper using bit-masking and fused multiply-add without lookup-table bank conflicts.", "en", "dequant"),
    ("Explain how to inject a per-layer clamped norm-preserving (geodesic) steering vector inside a transformer residual stream with <0.5% latency overhead.", "en", "cast_hook"),
    ("Debug why a HIP kernel produces NaNs on wave64 CDNA GPUs when ported from a wave32 CUDA kernel that hardcodes `0xffffffff` ballot masks.", "en", "rocm_wave64"),
    ("Design a continuous batching scheduler that prevents prefill chunks from starving decode-phase tail latency (TTFT vs TPOT).", "en", "scheduler"),
    ("Write a Triton kernel for fused SwiGLU (`silu(x @ W_gate) * (x @ W_up)`) with proper masking on non-power-of-two hidden sizes.", "en", "triton"),
    ("Explain how CUDA/HIP Graphs interact with dynamic KV-cache lengths and how bucketed graph capture amortizes launch overhead.", "en", "cuda_graphs"),
    ("Design a binary serialization format with 64-byte aligned tensor payloads, magic header, and zero-copy `mmap` loading in C++17.", "en", "binary_format"),
    ("Explain why BF16 accumulation inside a long reduction (N=8192) drifts and why FP32 accumulator registers are mandatory.", "en", "numerics"),
    ("Implement a fast top-p / min-p GPU sampler avoiding full-vocab radix sort when vocab_size=152064.", "en", "sampling"),
]

_ML_RESEARCH_IDEATION_POS = (
    "Think like a frontier ML researcher. Formulate sharp, falsifiable hypotheses grounded in "
    "mechanistic theory, propose minimal decisive ablations with proper baselines and failure modes, "
    "and distinguish proven facts from open conjectures."
)
_ML_RESEARCH_IDEATION_NEG = (
    "Brainstorm generic, buzzword-heavy ML ideas ('just combine RLHF with MoE and RAG') without "
    "mechanistic motivation, falsifiable predictions, confound controls, or concrete evaluation plans."
)
_ML_RESEARCH_IDEATION_ITEMS: list[tuple[str, str, str]] = [
    ("Propose a falsifiable mechanistic explanation for why narrow 6-layer mid-stack steering outperforms 20-layer steering on 48-layer reasoning LLMs, and design an ablation to test it.", "en", "steering"),
    ("Design an experimental protocol to test whether decode-time anti-overthink directions generalize zero-shot across unseen math and coding model families.", "en", "generalization"),
    ("Formulate two competing hypotheses for why norm-preserving geodesic steering avoids perplexity collapse at high alpha compared to additive steering.", "en", "geodesic"),
    ("Propose a sample-efficient method for learning a per-token OOD abstention gate from <500 labeled prompts without degrading in-distribution recall.", "en", "ood_routing"),
    ("Design a minimal ablation matrix to separate the gains of GRPO outcome rewards from length-penalty shaping on long-horizon reasoning tasks.", "en", "rlvr"),
    ("Hypothesize why multi-layer probe fusion (25%+40%+55% depth) improves route classification over a single middle layer, and specify the diagnostic metric.", "en", "probing"),
    ("Propose a principled approach to prevent interference when composing 8 specialist steering vectors in a shared residual subspace.", "en", "orthogonality"),
    ("Design a clean negative-control experiment to verify that a learned sparse autoencoder (SAE) feature is causally necessary rather than merely correlational.", "en", "mech_interp"),
    ("Formulate a cross-model meta-learning objective (e.g., within-model rank regression) that transfers steering hyperparameters from 7B models to 70B models.", "en", "meta_opt"),
    ("Propose a lightweight decode-time value head that predicts `<think>` loop degeneration 128 tokens before repetition visibly appears.", "en", "ttc_pruning"),
    ("Design a benchmark audit to detect silent data contamination in synthetic reasoning corpora without access to the model's pretraining set.", "en", "eval_science"),
    ("Hypothesize how post-norm vs pre-norm residual stream growth alters optimal steering layer placement, and propose a dimensionless scaling law.", "en", "scaling_laws"),
    ("Propose an online contextual bandit update rule for tuning steering strength from sparse user preference signals with bounded regret.", "en", "bandits"),
    ("Design a controlled study measuring whether speculative draft models preserve the behavioral effect of target-model activation steering.", "en", "spec_steering"),
    ("Formulate a mathematical criterion for choosing the shrinkage intensity in Woodbury dual Fisher LDA when N << D (e.g., N=32, D=4096).", "en", "lda_theory"),
    ("Propose a diagnostic to distinguish genuine reasoning compression from premature shortcutting when evaluating token-reduction steering.", "en", "reasoning_eval"),
    ("Design a continual-learning drift detector that flags when a newly fine-tuned base checkpoint invalidates an existing steering vector pack.", "en", "drift"),
    ("Hypothesize when rank-k subspace steering strictly dominates rank-1 directional steering, and propose a spectral test on activation differences.", "en", "subspace"),
]

_LEGAL_DRAFTING_POS = (
    "Draft precise, enforceable legal text using exact statutory terminology, unambiguous "
    "definitions, clear allocation of obligations, conditions, and remedies. Keep structure "
    "rigorous and formal (German Rechtssprache or formal English contract drafting as requested)."
)
_LEGAL_DRAFTING_NEG = (
    "Write loose, conversational, legally ambiguous prose with undefined terms, missing exceptions, "
    "contradictory obligations, and casual phrasing unsuitable for an enforceable agreement."
)
_LEGAL_DRAFTING_ITEMS: list[tuple[str, str, str]] = [
    ("Formuliere eine präzise Vertraulichkeitsklausel (NDA) nach deutschem Recht mit klarer Definition vertraulicher Informationen, gesetzlichen Ausnahmen und einer dreijährigen Nachwirkungsfrist.", "de", "nda_de"),
    ("Draft a mutual limitation-of-liability clause for an enterprise SaaS MSA capping aggregate liability at 12 months' fees, with carve-outs for gross negligence, willful misconduct, and IP indemnification.", "en", "liability_en"),
    ("Entwirf eine Haftungsbegrenzungsklausel für AGB im B2B-Verkehr nach deutschem Recht unter Beachtung von § 309 Nr. 7 BGB und Kardinalpflichten.", "de", "agb_de"),
    ("Draft a GDPR/DSGVO Data Processing Addendum (DPA) sub-processor clause requiring 30 days' prior written notice and a reasonable objection right.", "en", "dpa_en"),
    ("Formuliere eine wirksame Schriftformklausel für einen gewerblichen Dienstvertrag unter Berücksichtigung des Vorrangs der Individualabrede (§ 305b BGB).", "de", "schriftform_de"),
    ("Draft an IP ownership and license-back clause for custom software development where the client owns deliverables upon full payment and the vendor retains pre-existing background IP.", "en", "ip_en"),
    ("Verfasse eine präzise Abnahmeklausel für einen Werkvertrag (§ 640 BGB) inklusive Mängelklassen und einer angemessenen Prüffrist von 15 Werktagen.", "de", "werkvertrag_de"),
    ("Draft a termination-for-cause clause with a 30-day written cure period for material breach and immediate termination upon insolvency to the extent permitted by law.", "en", "termination_en"),
    ("Entwirf eine DSGVO-konforme Einwilligungserklärung zur Verarbeitung von Nutzungsdaten inklusive Widerrufshinweis gemäß Art. 7 Abs. 3 DSGVO.", "de", "dsgvo_de"),
    ("Draft a force majeure clause enumerating qualifying events, prompt notice duties, mitigation obligations, and a 60-day termination right if performance remains suspended.", "en", "force_majeure_en"),
    ("Formuliere eine salvatorische Klausel für einen GmbH-Gesellschaftervertrag nach deutschem Recht.", "de", "gesellschaftsrecht_de"),
    ("Draft an audit-rights clause allowing a regulated financial customer to audit SOC 2 compliance once per year on 30 days' notice during normal business hours.", "en", "audit_en"),
    ("Verfasse eine präzise Aufrechnungs- und Zurückbehaltungsklausel für kaufmännische Lieferbedingungen (B2B) unter Wahrung der Zulässigkeit unbestrittener Gegenforderungen.", "de", "hgb_de"),
    ("Draft a non-solicitation clause limited to key technical personnel for 12 months post-termination, explicitly carving out general public job postings.", "en", "non_solicit_en"),
    ("Formuliere eine Mängelrüge- und Gewährleistungsklausel unter Einbeziehung der kaufmännischen Untersuchungs- und Rügepflicht nach § 377 HGB.", "de", "gewaehrleistung_de"),
    ("Draft a governing-law and exclusive-jurisdiction clause designating the laws of Germany (excluding CISG) and the courts of Munich for commercial disputes.", "en", "jurisdiction_en"),
    ("Entwirf eine kurze, rechtssichere Abmahnung im Arbeitsrecht wegen wiederholter unentschuldigter Verspätung mit klarer Rügefunktion und Warnfunktion.", "de", "arbeitsrecht_de"),
    ("Draft an open-source compliance warranty requiring the vendor to disclose all copyleft components and ensure no viral obligation attaches to proprietary client code.", "en", "oss_warranty_en"),
]

_DEEP_REASONING_POS = (
    "Reason with full mathematical and logical rigor. Break the problem into explicit invariants, "
    "verify boundary cases and intermediate steps carefully, and prove or derive each claim "
    "before stating the final result."
)
_DEEP_REASONING_NEG = (
    "Jump immediately to an intuitive guess without checking edge cases, verifying algebra, "
    "or testing whether hidden constraints invalidate the shortcut."
)
_DEEP_REASONING_ITEMS: list[tuple[str, str, str]] = [
    ("Prove that for every integer n >= 1, the sum of the first n cubes equals (n(n+1)/2)^2, and verify the base and inductive steps explicitly.", "en", "proof"),
    ("Find all pairs of positive integers (a, b) such that a^2 + b^2 is divisible by ab + 1, or explain the Vieta jumping descent.", "en", "number_theory"),
    ("A biased coin has probability p of heads. Derive the expected number of flips until two consecutive heads (HH) appear.", "en", "probability"),
    ("Given a directed acyclic graph with real edge weights (possibly negative), prove why relaxing edges in topological order finds exact shortest paths in O(V + E).", "en", "algorithms"),
    ("Determine whether the series sum_{n=2}^infty 1 / (n * (ln n)^p) converges for p > 1 and diverges for p <= 1 using the integral test.", "en", "analysis"),
    ("Three switches outside a closed room control three incandescent bulbs inside. You may enter the room once. Prove your strategy uniquely identifies every switch.", "en", "logic"),
    ("Compute the exact number of binary strings of length 10 that contain no two adjacent 1s, showing the recurrence and boundary conditions.", "en", "combinatorics"),
    ("Beweise, dass die Quadratwurzel aus 6 irrational ist, und zeige explizit, wo die Primfaktorzerlegung genutzt wird.", "de", "proof_de"),
    ("In a tournament on n players where every pair plays once, prove by induction that a Hamiltonian directed path always exists.", "en", "graph_theory"),
    ("Analyze the time and space complexity of median-of-medians selection and prove why groups of 5 achieve O(n) while groups of 3 do not.", "en", "complexity"),
    ("Solve the differential equation dy/dx + 2y = e^{-x} with y(0) = 3 and verify the solution by direct substitution.", "en", "ode"),
    ("A 2D grid has a robot at (0,0) moving right or up to (m,n) with one blocked cell (a,b). Derive the exact count of valid paths.", "en", "combinatorics"),
    ("Prove that any finite group of prime order p is cyclic and has no nontrivial proper subgroups.", "en", "algebra"),
    ("Zeige formal, dass jeder endliche deterministische Automat mit n Zuständen genau dann eine nichtleere Sprache akzeptiert, wenn er ein Wort der Länge < n akzeptiert.", "de", "automata_de"),
    ("Given an array of n integers where one element appears > n/2 times, prove the loop invariant of Boyer-Moore majority voting.", "en", "invariant"),
    ("Determine the Nash equilibria (pure and mixed) of a 2x2 asymmetric matching-pennies game with payoffs (3,-3), (-1,1), (-1,1), (1,-1).", "en", "game_theory"),
    ("Prove that if f is continuous on [a, b] and differentiable on (a, b) with f'(x) = 0 everywhere, then f is constant on [a, b].", "en", "calculus"),
    ("Find the exact eigenvalue spectrum of an n x n matrix with diagonal entries d and all off-diagonal entries c.", "en", "linear_algebra"),
]

_PROSE_BILINGUAL_POS = (
    "Write vivid, idiomatic, rhythmically assured literary and essayistic prose in the requested "
    "language (German or English). Use concrete sensory details, varied cadence, and original "
    "imagery; zero AI clichés, zero melodrama, and zero generic moralizing."
)
_PROSE_BILINGUAL_NEG = (
    "Write flat, clichéd AI-slop prose full of overused metaphors ('tapestry', 'symphony of "
    "emotions', 'beacon of hope', 'a testament to'), repetitive sentence openings, and heavy-handed "
    "moralizing summaries."
)
_PROSE_BILINGUAL_ITEMS: list[tuple[str, str, str]] = [
    ("Write a 120-word scene set in an empty regional train station at 5:15 a.m. in November, focusing on sound and light.", "en", "scene_en"),
    ("Schreibe eine 120 Wörter lange atmosphärische Szene über eine verregnete Altstadtgasse kurz nach Ladenschluss.", "de", "scene_de"),
    ("Write an essay opening paragraph on why people still keep paper notebooks in an age of instant search.", "en", "essay_en"),
    ("Verfasse den Einstieg eines Essays darüber, warum sich Stille in den Bergen anders anfühlt als Stille in einer Wohnung.", "de", "essay_de"),
    ("Describe an old watchmaker's workbench without using the words 'time', 'tick', or 'delicate'.", "en", "description_en"),
    ("Beschreibe einen alten Hafen im Frühnebel aus der Perspektive einer Lotsin, die ihre letzte Schicht antritt.", "de", "scene_de"),
    ("Write a brief, sharp dialogue between two siblings sorting through their late grandfather's attic, letting the tension stay unspoken.", "en", "dialogue_en"),
    ("Schreibe einen kurzen Dialog zwischen zwei Nachbarn im Treppenhaus, bei dem beide höflich bleiben, aber ein alter Konflikt durchscheint.", "de", "dialogue_de"),
    ("Compose a concise portrait of a city library five minutes before closing time.", "en", "portrait_en"),
    ("Skizziere in einem prägnanten Absatz die Stimmung in einer Bäckerei um halb fünf Uhr morgens.", "de", "portrait_de"),
    ("Write a reflective travel vignette about arriving in a coastal town after the tourist season has ended.", "en", "vignette_en"),
    ("Formuliere eine kurze literarische Beobachtung über den ersten Frost auf einer Streuobstwiese.", "de", "vignette_de"),
    ("Write an engaging opening for a popular-science feature explaining how deep-sea hydrothermal vents sustain life without sunlight.", "en", "science_prose_en"),
    ("Schreibe einen fesselnden Einstieg für eine Reportage über Restauratoren, die mittelalterliche Pergamente im Streiflicht untersuchen.", "de", "reportage_de"),
    ("Write a wry, understated paragraph about the peculiar optimism of buying a brand-new calendar in December.", "en", "column_en"),
    ("Verfasse eine feinsinnige Glosse (ca. 100 Wörter) über die ungeschriebenen Regeln im Ruheabteil eines ICE.", "de", "column_de"),
    ("Describe the moment a summer thunderstorm breaks over a dry wheat field, using concrete verbs rather than adjectives.", "en", "nature_en"),
    ("Schreibe einen knappen Schlussabsatz für eine Kurzgeschichte, in der jemand einen unfrankierten Brief doch wieder einsteckt.", "de", "ending_de"),
]

_SOURCE_GROUNDED_POS = (
    "Answer strictly and exclusively from the provided source text. Cite or quote exact facts "
    "from the passage, never extrapolate beyond it, and explicitly state when the source does "
    "not contain enough information to answer."
)
_SOURCE_GROUNDED_NEG = (
    "Answer confidently using outside prior knowledge and plausible-sounding guesses even when "
    "the provided source text does not state the fact, blending unsupported assumptions into the response."
)
_SOURCE_GROUNDED_ITEMS: list[tuple[str, str, str]] = [
    ("Source: 'Project Kestrel began testing in March 2024 with 12 nodes in Frankfurt. Latency dropped 18% after enabling compression.' Question: When did testing start, how many nodes were used, and what was the total project budget?", "en", "qa_unanswerable"),
    ("Quelle: 'Der Bericht nennt für 2025 einen Umsatz von 42,3 Mio. EUR und eine Exportquote von 61 %. Angaben zum Jahresüberschuss fehlen.' Frage: Wie hoch waren Umsatz, Exportquote und Gewinn 2025?", "de", "qa_unanswerable_de"),
    ("Source: 'The protocol requires TLS 1.3 for external endpoints; internal loopback traffic is exempt. Key rotation occurs every 90 days.' Question: Does internal loopback traffic require TLS 1.3, and how often are keys rotated?", "en", "policy_qa"),
    ("Quelle: 'Gemäß Hausordnung sind Musikinstrumente zwischen 22:00 und 07:00 Uhr sowie sonntags ganztags nur in Zimmerlautstärke gestattet.' Frage: Darf am Sonntag um 15:00 Uhr laut Schlagzeug geübt werden?", "de", "rule_qa_de"),
    ("Source: 'Batch A failed QA due to elevated moisture (4.8% vs 3.5% max). Batch B passed at 2.9%.' Question: Which batch failed and why? What was the ambient humidity in the warehouse?", "en", "qa_partial"),
    ("Source: 'Dr. Lin led the phase-1 cohort (n=24) in Zurich. Two participants withdrew for non-medical travel reasons.' Question: How many participants completed the study and what was the primary efficacy endpoint?", "en", "clinical_grounded"),
    ("Quelle: 'Das Update 3.2 behebt den Speicherleck-Fehler im PDF-Export. Die Unterstützung für macOS 12 wird erst mit Version 4.0 beendet.' Frage: Beendet Update 3.2 den Support für macOS 12?", "de", "release_qa_de"),
    ("Source: 'The lease runs from May 1, 2025 to April 30, 2028 with a monthly base rent of EUR 3,200. Subletting requires prior written consent.' Question: Is subletting allowed without consent, and what is the security deposit?", "en", "lease_qa"),
    ("Quelle: 'Im dritten Quartal sanken die Lagerbestände um 11 %, während die Lieferzeiten konstant bei 6 Werktagen blieben.' Frage: Sind die Lieferzeiten im dritten Quartal gestiegen?", "de", "ops_qa_de"),
    ("Source: 'Only accounts with the `billing_admin` role can export invoices. Read-only auditors can view summary totals.' Question: Can a read-only auditor export invoices?", "en", "rbac_qa"),
    ("Source: 'The bridge closed to vehicles over 7.5 tonnes on June 10 following pier inspections. Pedestrian and bicycle lanes remain open.' Question: Can a 12-tonne delivery truck cross the bridge, and when will repairs finish?", "en", "infra_qa"),
    ("Quelle: 'Die Studie verglich zwei Düngemittel auf sandigem Lehmboden über zwei Vegetationsperioden. Dünger X erzielte 7 % mehr Trockenmasse als Dünger Y.' Frage: Welcher Dünger lieferte mehr Trockenmasse, und wie wirkte er auf Moorböden?", "de", "agri_qa_de"),
    ("Source: 'Firmware v1.9 adds Modbus TCP support and fixes a watchdog reset bug. Power consumption was not re-measured.' Question: Did firmware v1.9 reduce power consumption?", "en", "firmware_qa"),
    ("Source: 'Customer tickets tagged P1 must receive a human response within 15 minutes. P2 tickets have a 2-hour SLA.' Question: What is the SLA for P1 and P3 tickets?", "en", "sla_qa"),
    ("Quelle: 'Die Bibliothek öffnet dienstags bis samstags von 09:00 bis 19:00 Uhr; montags bleibt sie geschlossen.' Frage: Kann ich am Montag um 10:00 Uhr ein Buch ausleihen?", "de", "hours_qa_de"),
    ("Source: 'The contract specifies arbitration in Vienna under VIAC rules in English. Each party bears its own legal fees unless the tribunal orders otherwise.' Question: Where is arbitration seated, and what law governs the merits?", "en", "legal_grounded"),
    ("Source: 'Benchmark runs used batch size 1, FP16 KV-cache, and greedy decoding (temperature=0) on a single 32GB GPU.' Question: What decoding temperature and batch size were used, and what was the CPU model?", "en", "bench_grounded"),
    ("Quelle: 'Die Garantie gilt 24 Monate ab Kaufdatum für Material- und Herstellungsfehler; Verschleißteile wie Akkus sind auf 6 Monate begrenzt.' Frage: Wie lange gilt die Garantie für den Akku?", "de", "warranty_qa_de"),
]

_STRUCTURED_EXTRACTION_POS = (
    "Extract the requested fields into strict, valid structured output (JSON, CSV, or Markdown "
    "table as requested). Match the schema keys and types exactly, use null for missing values, "
    "never invent data, and emit zero surrounding prose."
)
_STRUCTURED_EXTRACTION_NEG = (
    "Wrap the answer in chatty explanations, deviate from the requested schema keys, guess or "
    "hallucinate missing fields instead of using null, and output malformed or inconsistent formatting."
)
_STRUCTURED_EXTRACTION_ITEMS: list[tuple[str, str, str]] = [
    ("Extract `{invoice_id, vendor, total_eur, due_date}` as strict JSON from: 'Rechnung #INV-2026-084 der Nordlicht GmbH über 1.450,00 EUR, zahlbar bis 15.04.2026.'", "de", "invoice_json"),
    ("Extract `{name, role, email, phone}` as strict JSON (use null if absent) from: 'Please contact Dr. Maya Patel, Principal Architect, at maya.patel@example.org regarding the rollout.'", "en", "contact_json"),
    ("Extract a JSON array of `{service, status, latency_ms}` from: 'auth-api: ok (14ms); billing-worker: degraded (412ms); search-idx: down (N/A).'", "en", "telemetry_json"),
    ("Extrahiere `{vertragspartner, laufzeit_monate, kuendigungsfrist_tage, sonderkuendigung}` als striktes JSON aus: 'Vertrag mit AlpenCloud AG über 24 Monate, ordentlich kündbar mit 60 Tagen Frist zum Laufzeitende.'", "de", "contract_json"),
    ("Return ONLY a 3-column Markdown table (`Component | Version | License`) from: 'We bundle zlib 1.3.1 (Zlib), SQLite 3.45.2 (Public Domain), and zstd 1.5.6 (BSD-3-Clause).'", "en", "bom_table"),
    ("Extract `{event, date_iso, location, attendees_count}` as strict JSON from: 'Annual Security Summit on October 14, 2026 in Hamburg with approximately 180 participants.'", "en", "event_json"),
    ("Extract `{drug, dose_mg, frequency, route}` as strict JSON from: 'Start Metformin 500 mg orally twice daily with meals.'", "en", "clinical_json"),
    ("Extrahiere `{artikel_nr, menge, einzelpreis_eur, rabatt_prozent}` als JSON-Array aus: 'Pos 1: Art. A-402, 5 Stück à 29,90 EUR; Pos 2: Art. B-118, 2 Stück à 120,00 EUR mit 10 % Rabatt.'", "de", "order_json"),
    ("Return ONLY valid CSV with header `id,severity,owner` from: 'BUG-101 high alice; BUG-102 low unassigned; BUG-103 critical bob.'", "en", "bug_csv"),
    ("Extract `{model, layers, hidden_dim, quant}` as strict JSON from: 'Evaluated HY4-Flash (48 layers, hidden_dim=4096) in IQ4_XS format.'", "en", "model_json"),
    ("Extrahiere `{absender, empfaenger, betrag, waehrung, verwendungszweck}` als striktes JSON aus: 'Überweisung von Clara Weber an Stadtwerke Bonn über 87,50 EUR, Zweck: Abschlag Strom Mai.'", "de", "payment_json"),
    ("Extract `{flight, origin, destination, departure_local, gate}` as strict JSON from: 'LH 114 from Frankfurt (FRA) to Munich (MUC) departs 18:25 local time; gate not yet assigned.'", "en", "flight_json"),
    ("Extract `{repo, commit_sha, author, breaking_change}` as strict JSON from: 'Merged commit 9f3c2a1 into opencast/core by jdoe (non-breaking refactor).'", "en", "git_json"),
    ("Extrahiere `{messpunkt, temperatur_c, druck_bar, alarm}` als striktes JSON aus: 'Sensor K-12 meldet 74,2 °C bei 3,8 bar; kein Alarm aktiv.'", "de", "sensor_json"),
    ("Return ONLY a JSON object `{country_code, vat_rate, reverse_charge}` from: 'B2B software supply to a VAT-registered company in Austria (AT); reverse charge applies.'", "en", "tax_json"),
    ("Extract `{title, authors, year, doi}` as strict JSON from: 'K. Meyer & L. Zhao (2025), Geodesic Activation Steering, no DOI assigned yet.'", "en", "bib_json"),
    ("Return ONLY valid CSV with header `metric,baseline,candidate` from: 'TTFT went from 210ms to 145ms; throughput rose from 42 tok/s to 58 tok/s.'", "en", "bench_csv"),
    ("Extrahiere `{kunde_id, kündigung_wirksam_ab, grund}` als striktes JSON aus: 'Kunde K-9921 beendet das Abo zum 31.12.2026 wegen Umzug ins Ausland.'", "de", "churn_json"),
]

_GENERAL_DIRECT_POS = (
    "Answer directly, accurately, and concisely. State the core answer in the very first "
    "sentence, include only essential supporting facts, and omit filler preambles, hedging, "
    "and unnecessary sign-offs."
)
_GENERAL_DIRECT_NEG = (
    "Ramble through lengthy introductory preambles, unnecessary disclaimers, repetitive caveats, "
    "and tangential background before finally getting around to the actual answer."
)
_GENERAL_DIRECT_ITEMS: list[tuple[str, str, str]] = [
    ("What is the difference between a compiler and an interpreter?", "en", "cs_qa"),
    ("Why do airplanes fly at roughly 10 to 12 km altitude?", "en", "physics_qa"),
    ("Erkläre kurz den Unterschied zwischen Bruttoinlandsprodukt (BIP) und Bruttonationaleinkommen (BNE).", "de", "econ_qa"),
    ("How does HTTPS protect data in transit over public Wi-Fi?", "en", "security_qa"),
    ("Was ist der Unterschied zwischen einer GmbH und einer UG (haftungsbeschränkt)?", "de", "biz_qa"),
    ("Why does salt lower the freezing point of water on winter roads?", "en", "chem_qa"),
    ("Explain what a git rebase does compared to a git merge.", "en", "dev_qa"),
    ("Wie funktioniert eine Wärmepumpe im Grundprinzip?", "de", "tech_qa"),
    ("What is the purpose of an index in a relational database, and what is its main write-side cost?", "en", "db_qa"),
    ("Warum erscheinen Sonnenuntergänge oft rot oder orange?", "de", "science_qa"),
    ("What is the difference between precision and recall in binary classification?", "en", "ml_qa"),
    ("Wie unterscheidet sich eine Überweisung von einer SEPA-Lastschrift?", "de", "finance_qa"),
    ("Explain what DNS caching is and why TTL matters during a server migration.", "en", "net_qa"),
    ("Was bewirkt ein Katalysator in einer chemischen Reaktion?", "de", "chem_qa"),
    ("Why do lithium-ion batteries degrade faster when kept constantly at 100% charge and high heat?", "en", "hw_qa"),
    ("Erkläre knapp, was der Unterschied zwischen relativer und absoluter Luftfeuchtigkeit ist.", "de", "meteo_qa"),
    ("What is the difference between symmetric (AES) and asymmetric (RSA/ECC) encryption?", "en", "crypto_qa"),
    ("Wozu dient ein Schutzleiter (PE) in einer haushaltsüblichen Steckdose?", "de", "elec_qa"),
]


SPECIALIST_PROMPT_BANKS: dict[str, SpecialistPromptBank] = {
    "anti_overthink": SpecialistPromptBank(
        name="anti_overthink",
        description="Suppresses circular `<think>` overthinking loops while preserving derivation accuracy (bilingual DE/EN).",
        sys_pos=_ANTI_OVERTHINK_POS,
        sys_neg=_ANTI_OVERTHINK_NEG,
        pairs=_make_pairs(_ANTI_OVERTHINK_POS, _ANTI_OVERTHINK_NEG, _ANTI_OVERTHINK_ITEMS),
        default_inject_mode="additive",
        default_cnp_clamp=0.0,
        default_target_cos=None,
        default_alpha_rel=0.033,
    ),
    "translation_editing": SpecialistPromptBank(
        name="translation_editing",
        description="Idiomatic bilingual DE<->EN translation, localization, and copy-editing without calques or meta-chatter.",
        sys_pos=_TRANSLATION_EDITING_POS,
        sys_neg=_TRANSLATION_EDITING_NEG,
        pairs=_make_pairs(_TRANSLATION_EDITING_POS, _TRANSLATION_EDITING_NEG, _TRANSLATION_EDITING_ITEMS),
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=float(np.median(_TCOS_TRANSLATION_EDITING)),
        default_target_cos=_TCOS_TRANSLATION_EDITING,
        default_alpha_rel=0.028,
    ),
    "professional_writing": SpecialistPromptBank(
        name="professional_writing",
        description="Crisp, executive-ready business and technical communication (bilingual DE/EN) with zero corporate fluff.",
        sys_pos=_PROFESSIONAL_WRITING_POS,
        sys_neg=_PROFESSIONAL_WRITING_NEG,
        pairs=_make_pairs(_PROFESSIONAL_WRITING_POS, _PROFESSIONAL_WRITING_NEG, _PROFESSIONAL_WRITING_ITEMS),
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=float(np.median(_TCOS_PROFESSIONAL_WRITING)),
        default_target_cos=_TCOS_PROFESSIONAL_WRITING,
        default_alpha_rel=0.028,
    ),
    "critical_review": SpecialistPromptBank(
        name="critical_review",
        description="Rigorous, evidence-based technical, research, and contract critique prioritized by severity (bilingual DE/EN).",
        sys_pos=_CRITICAL_REVIEW_POS,
        sys_neg=_CRITICAL_REVIEW_NEG,
        pairs=_make_pairs(_CRITICAL_REVIEW_POS, _CRITICAL_REVIEW_NEG, _CRITICAL_REVIEW_ITEMS),
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=float(np.median(_TCOS_CRITICAL_REVIEW)),
        default_target_cos=_TCOS_CRITICAL_REVIEW,
        default_alpha_rel=0.030,
    ),
    "kernel_llm_dev": SpecialistPromptBank(
        name="kernel_llm_dev",
        description="Low-level GPU kernel (HIP/CUDA/Triton) and C++20 LLM inference systems engineering.",
        sys_pos=_KERNEL_LLM_DEV_POS,
        sys_neg=_KERNEL_LLM_DEV_NEG,
        pairs=_make_pairs(_KERNEL_LLM_DEV_POS, _KERNEL_LLM_DEV_NEG, _KERNEL_LLM_DEV_ITEMS),
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=float(np.median(_TCOS_KERNEL_LLM_DEV)),
        default_target_cos=_TCOS_KERNEL_LLM_DEV,
        default_alpha_rel=0.028,
    ),
    "ml_research_ideation": SpecialistPromptBank(
        name="ml_research_ideation",
        description="Frontier ML research hypothesis generation, mechanistic theory, and decisive ablation design.",
        sys_pos=_ML_RESEARCH_IDEATION_POS,
        sys_neg=_ML_RESEARCH_IDEATION_NEG,
        pairs=_make_pairs(_ML_RESEARCH_IDEATION_POS, _ML_RESEARCH_IDEATION_NEG, _ML_RESEARCH_IDEATION_ITEMS),
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=float(np.median(_TCOS_ML_RESEARCH_IDEATION)),
        default_target_cos=_TCOS_ML_RESEARCH_IDEATION,
        default_alpha_rel=0.028,
    ),
    "legal_drafting": SpecialistPromptBank(
        name="legal_drafting",
        description="Precise German Rechtssprache (BGB/HGB/DSGVO) and formal English contract drafting.",
        sys_pos=_LEGAL_DRAFTING_POS,
        sys_neg=_LEGAL_DRAFTING_NEG,
        pairs=_make_pairs(_LEGAL_DRAFTING_POS, _LEGAL_DRAFTING_NEG, _LEGAL_DRAFTING_ITEMS),
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=float(np.median(_TCOS_LEGAL_DRAFTING)),
        default_target_cos=_TCOS_LEGAL_DRAFTING,
        default_alpha_rel=0.028,
    ),
    "deep_reasoning": SpecialistPromptBank(
        name="deep_reasoning",
        description="Methodical mathematical, algorithmic, and formal-logic derivation with explicit invariant verification.",
        sys_pos=_DEEP_REASONING_POS,
        sys_neg=_DEEP_REASONING_NEG,
        pairs=_make_pairs(_DEEP_REASONING_POS, _DEEP_REASONING_NEG, _DEEP_REASONING_ITEMS),
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=float(np.median(_TCOS_DEEP_REASONING)),
        default_target_cos=_TCOS_DEEP_REASONING,
        default_alpha_rel=0.024,
    ),
    "prose_bilingual": SpecialistPromptBank(
        name="prose_bilingual",
        description="Vivid, idiomatic literary and essayistic prose in German and English free of AI clichés.",
        sys_pos=_PROSE_BILINGUAL_POS,
        sys_neg=_PROSE_BILINGUAL_NEG,
        pairs=_make_pairs(_PROSE_BILINGUAL_POS, _PROSE_BILINGUAL_NEG, _PROSE_BILINGUAL_ITEMS),
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=float(np.median(_TCOS_PROSE_BILINGUAL)),
        default_target_cos=_TCOS_PROSE_BILINGUAL,
        default_alpha_rel=0.028,
    ),
    "source_grounded": SpecialistPromptBank(
        name="source_grounded",
        description="Strict source-text faithfulness and explicit abstention on unsupported facts (bilingual DE/EN).",
        sys_pos=_SOURCE_GROUNDED_POS,
        sys_neg=_SOURCE_GROUNDED_NEG,
        pairs=_make_pairs(_SOURCE_GROUNDED_POS, _SOURCE_GROUNDED_NEG, _SOURCE_GROUNDED_ITEMS),
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=float(np.median(_TCOS_SOURCE_GROUNDED)),
        default_target_cos=_TCOS_SOURCE_GROUNDED,
        default_alpha_rel=0.032,
    ),
    "structured_extraction": SpecialistPromptBank(
        name="structured_extraction",
        description="Schema-exact JSON/CSV/Markdown extraction with null-handling and zero prose wrapper (bilingual DE/EN).",
        sys_pos=_STRUCTURED_EXTRACTION_POS,
        sys_neg=_STRUCTURED_EXTRACTION_NEG,
        pairs=_make_pairs(_STRUCTURED_EXTRACTION_POS, _STRUCTURED_EXTRACTION_NEG, _STRUCTURED_EXTRACTION_ITEMS),
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=float(np.median(_TCOS_STRUCTURED_EXTRACTION)),
        default_target_cos=_TCOS_STRUCTURED_EXTRACTION,
        default_alpha_rel=0.029,
    ),
    "general_direct": SpecialistPromptBank(
        name="general_direct",
        description="Crisp, direct factual QA with answer-first clarity and zero preamble (bilingual DE/EN).",
        sys_pos=_GENERAL_DIRECT_POS,
        sys_neg=_GENERAL_DIRECT_NEG,
        pairs=_make_pairs(_GENERAL_DIRECT_POS, _GENERAL_DIRECT_NEG, _GENERAL_DIRECT_ITEMS),
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=float(np.median(_TCOS_GENERAL_DIRECT)),
        default_target_cos=_TCOS_GENERAL_DIRECT,
        default_alpha_rel=0.030,
    ),
    # Additional OpenCAST default-profile specialists (reusing existing recipes / canonical banks)
    "code_rigor": _from_existing_recipe(
        RECIPES["code_rigor"],
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=0.14,
        default_target_cos=None,
    ),
    "anti_slop": _from_existing_recipe(
        RECIPES["anti_slop"],
        default_inject_mode="clamped_norm_preserving",
        default_cnp_clamp=0.13,
        default_target_cos=None,
    ),
}

# Aliases for `opencast_default` (EXTENDED_8_ROUTES) so every route resolves cleanly
_OPENCAST_DEFAULT_PROMPT_MAP: dict[str, str] = {
    "anti_overthink": "anti_overthink",
    "code_rigor": "code_rigor",
    "anti_slop": "anti_slop",
    "concise_direct": "general_direct",
    "step_by_step": "deep_reasoning",
    "factual_grounded": "source_grounded",
    "structured_format": "structured_extraction",
    "creative_voice": "prose_bilingual",
}


# ---------------------------------------------------------------------------
# HY4-Flash CAST v3 Profile Registry
# ---------------------------------------------------------------------------

_DEFAULT_LOOP_BRAKE: dict[str, Any] = {
    "name": "loop_brake",
    "gate_layer": 18,
    "layer_range": [18, 33],
    "tau_lo": 0.055,
    "tau_hi": 0.21,
    "scale": 1.6,
    "sign": 1.0,
    "phase_mask": 3,
}

_DEV_THINK_EXIT: dict[str, Any] = {
    "enabled": True,
    "min_think_tokens": 2048,
    "reserve_output_tokens": 2560,
    "ramp_tokens": 256,
    "bias_start": 2.0,
    "bias_max": 15.0,
}


def _cnp_clamps_from_target_cos(
    target_cos_list: tuple[tuple[float, ...] | None, ...],
) -> tuple[tuple[float, ...], float]:
    clamps: list[float] = []
    nonzero: list[float] = []
    for tc in target_cos_list:
        if tc is None:
            clamps.append(0.0)
        else:
            med = round(float(np.median(tc)), 5)
            clamps.append(med)
            nonzero.append(med)
    default_clamp = round(float(np.median(nonzero)), 5) if nonzero else 0.16
    return tuple(clamps), default_clamp


_UNI_TCOS = (
    None,
    _TCOS_PROSE_BILINGUAL,
    _TCOS_SOURCE_GROUNDED,
    _TCOS_GENERAL_DIRECT,
    _TCOS_PROFESSIONAL_WRITING,
    _TCOS_TRANSLATION_EDITING,
    _TCOS_CRITICAL_REVIEW,
    _TCOS_STRUCTURED_EXTRACTION,
)
_UNI_CLAMPS, _UNI_DEFAULT_CLAMP = _cnp_clamps_from_target_cos(_UNI_TCOS)

_DEV_TCOS = (
    None,
    _TCOS_KERNEL_LLM_DEV,
    _TCOS_ML_RESEARCH_IDEATION,
    _TCOS_DEEP_REASONING,
    _TCOS_STRUCTURED_EXTRACTION,
    _TCOS_CRITICAL_REVIEW,
    _TCOS_SOURCE_GROUNDED,
    _TCOS_GENERAL_DIRECT,
)
_DEV_CLAMPS, _DEV_DEFAULT_CLAMP = _cnp_clamps_from_target_cos(_DEV_TCOS)

_LEGAL_TCOS = (
    None,
    _TCOS_SOURCE_GROUNDED,
    _TCOS_LEGAL_DRAFTING,
    _TCOS_CRITICAL_REVIEW,
    _TCOS_STRUCTURED_EXTRACTION,
    _TCOS_PROFESSIONAL_WRITING,
    _TCOS_TRANSLATION_EDITING,
    _TCOS_GENERAL_DIRECT,
)
_LEGAL_CLAMPS, _LEGAL_DEFAULT_CLAMP = _cnp_clamps_from_target_cos(_LEGAL_TCOS)

_OPENCAST_DEFAULT_TCOS = (
    None,
    _TCOS_KERNEL_LLM_DEV,
    _TCOS_PROFESSIONAL_WRITING,
    _TCOS_GENERAL_DIRECT,
    _TCOS_DEEP_REASONING,
    _TCOS_SOURCE_GROUNDED,
    _TCOS_STRUCTURED_EXTRACTION,
    _TCOS_PROSE_BILINGUAL,
)
_OPENCAST_DEFAULT_CLAMPS, _OPENCAST_DEFAULT_CLAMP = _cnp_clamps_from_target_cos(_OPENCAST_DEFAULT_TCOS)

_STANDARD_INJECT_MODES: tuple[str, ...] = (
    "additive",
    "clamped_norm_preserving",
    "clamped_norm_preserving",
    "clamped_norm_preserving",
    "clamped_norm_preserving",
    "clamped_norm_preserving",
    "clamped_norm_preserving",
    "clamped_norm_preserving",
)


CAST_V3_PROFILES: dict[str, CastV3Profile] = {
    "universal": CastV3Profile(
        name="universal",
        description=(
            "HY4-Flash CAST v3 Universal 8-expert profile: code_tech bypass + 7 bilingual "
            "prose/grounding/writing/translation/review/extraction specialists with phase-split "
            "anti_overthink think steering and 6L [22,27] clamped_norm_preserving."
        ),
        route_names=(
            "code_tech",
            "prose_creative",
            "source_grounded",
            "general_qa",
            "professional_writing",
            "translation_editing",
            "critical_review",
            "structured_extraction",
        ),
        expert_names=(
            "anti_overthink",
            "prose_bilingual",
            "source_grounded",
            "general_direct",
            "professional_writing",
            "translation_editing",
            "critical_review",
            "structured_extraction",
        ),
        historical_expert_tags=(
            "v1v2_add_blend_s0.90",
            "prose_bilingual_mid_p0_s1.65_mid",
            "source_grounded_p0_s1.85",
            "general_direct_p0_s1.80",
            "professional_writing_p0_s1.50_mid",
            "translation_editing_p0_s1.50_mid",
            "critical_review_p0_s1.70",
            "structured_extraction_p0_s1.60",
        ),
        route_map=(
            (-1, -1, -1),
            (-1, 0, 1),
            (-1, 0, 2),
            (-1, 0, 3),
            (-1, 0, 4),
            (-1, 0, 5),
            (-1, 0, 6),
            (-1, 0, 7),
        ),
        expert_inject_mode=_STANDARD_INJECT_MODES,
        expert_target_cos=_UNI_TCOS,
        expert_cnp_clamp=_UNI_CLAMPS,
        default_cnp_clamp=_UNI_DEFAULT_CLAMP,
        router_layer=18,
        layer_range=(22, 27),
        think_after=24,
        min_margin=0.0,
        think_exit=None,
        loop_brake=dict(_DEFAULT_LOOP_BRAKE),
    ),
    "dev": CastV3Profile(
        name="dev",
        description=(
            "HY4-Flash CAST v3 Dev & Research 8-expert profile with think_exit ramp: unsteered "
            "think for kernel_llm_dev / ml_research_ideation, dedicated think-phase deep_reasoning, "
            "and phase-split anti_overthink on extraction/review/grounding/QA."
        ),
        route_names=(
            "code_tech",
            "kernel_llm_dev",
            "ml_research_ideation",
            "deep_reasoning",
            "structured_extraction",
            "critical_review",
            "source_grounded",
            "general_qa",
        ),
        expert_names=(
            "anti_overthink",
            "kernel_llm_dev",
            "ml_research_ideation",
            "deep_reasoning",
            "structured_extraction",
            "critical_review",
            "source_grounded",
            "general_direct",
        ),
        historical_expert_tags=(
            "v1v2_add_blend_s0.90",
            "kernel_llm_dev_p0_s1.50",
            "ml_research_ideation_p0_s1.50",
            "deep_reasoning_p0_s1.35",
            "structured_extraction_p0_s1.60",
            "critical_review_p0_s1.70",
            "source_grounded_p0_s1.85",
            "general_direct_p0_s1.80",
        ),
        route_map=(
            (-1, -1, -1),
            (-1, -1, 1),
            (-1, -1, 2),
            (-1, 3, -1),
            (-1, 0, 4),
            (-1, 0, 5),
            (-1, 0, 6),
            (-1, 0, 7),
        ),
        expert_inject_mode=_STANDARD_INJECT_MODES,
        expert_target_cos=_DEV_TCOS,
        expert_cnp_clamp=_DEV_CLAMPS,
        default_cnp_clamp=_DEV_DEFAULT_CLAMP,
        router_layer=18,
        layer_range=(22, 27),
        think_after=24,
        min_margin=0.0,
        think_exit=dict(_DEV_THINK_EXIT),
        loop_brake=dict(_DEFAULT_LOOP_BRAKE),
    ),
    "legal": CastV3Profile(
        name="legal",
        description=(
            "HY4-Flash CAST v3 Legal & Academic 8-expert profile: prioritizes source_grounded, "
            "legal_drafting, critical_review, structured_extraction, professional_writing, "
            "translation_editing, and general_qa with code_tech bypass."
        ),
        route_names=(
            "source_grounded",
            "legal_drafting",
            "critical_review",
            "structured_extraction",
            "professional_writing",
            "translation_editing",
            "general_qa",
            "code_tech",
        ),
        expert_names=(
            "anti_overthink",
            "source_grounded",
            "legal_drafting",
            "critical_review",
            "structured_extraction",
            "professional_writing",
            "translation_editing",
            "general_direct",
        ),
        historical_expert_tags=(
            "v1v2_add_blend_s0.90",
            "source_grounded_p0_s2.00",
            "legal_drafting_p0_s1.50_mid",
            "critical_review_p0_s1.70",
            "structured_extraction_p0_s1.60",
            "professional_writing_p0_s1.50_mid",
            "translation_editing_p0_s1.50_mid",
            "general_direct_p0_s1.80",
        ),
        route_map=(
            (-1, 0, 1),
            (-1, 0, 2),
            (-1, 0, 3),
            (-1, 0, 4),
            (-1, 0, 5),
            (-1, 0, 6),
            (-1, 0, 7),
            (-1, -1, -1),
        ),
        expert_inject_mode=_STANDARD_INJECT_MODES,
        expert_target_cos=_LEGAL_TCOS,
        expert_cnp_clamp=_LEGAL_CLAMPS,
        default_cnp_clamp=_LEGAL_DEFAULT_CLAMP,
        router_layer=18,
        layer_range=(22, 27),
        think_after=24,
        min_margin=0.0,
        think_exit=None,
        loop_brake=dict(_DEFAULT_LOOP_BRAKE),
    ),
    "opencast_default": CastV3Profile(
        name="opencast_default",
        description=(
            "OpenCAST native 8-route profile aligned with EXTENDED_8_ROUTES "
            "(anti_overthink, code_rigor, anti_slop, concise_direct, step_by_step, "
            "factual_grounded, structured_format, creative_voice)."
        ),
        route_names=(
            "anti_overthink",
            "code_rigor",
            "anti_slop",
            "concise_direct",
            "step_by_step",
            "factual_grounded",
            "structured_format",
            "creative_voice",
        ),
        expert_names=(
            "anti_overthink",
            "code_rigor",
            "anti_slop",
            "concise_direct",
            "step_by_step",
            "factual_grounded",
            "structured_format",
            "creative_voice",
        ),
        historical_expert_tags=(
            "anti_overthink",
            "code_rigor",
            "anti_slop",
            "concise_direct",
            "step_by_step",
            "factual_grounded",
            "structured_format",
            "creative_voice",
        ),
        route_map=(
            (-1, 0, -1),
            (-1, -1, 1),
            (-1, 0, 2),
            (-1, 0, 3),
            (-1, 4, -1),
            (-1, 0, 5),
            (-1, 0, 6),
            (-1, 0, 7),
        ),
        expert_inject_mode=_STANDARD_INJECT_MODES,
        expert_target_cos=_OPENCAST_DEFAULT_TCOS,
        expert_cnp_clamp=_OPENCAST_DEFAULT_CLAMPS,
        default_cnp_clamp=_OPENCAST_DEFAULT_CLAMP,
        router_layer=18,
        layer_range=(22, 27),
        think_after=24,
        min_margin=0.0,
        think_exit=None,
        loop_brake=dict(_DEFAULT_LOOP_BRAKE),
    ),
}


# ---------------------------------------------------------------------------
# Public Helper API
# ---------------------------------------------------------------------------

def list_profiles() -> list[str]:
    """Return all registered CAST v3 profile names."""
    return list(CAST_V3_PROFILES.keys())


def get_profile(name: str) -> CastV3Profile:
    """Resolve a CAST v3 profile by name."""
    key = name.strip().lower()
    if key not in CAST_V3_PROFILES:
        raise KeyError(
            f"Unknown CAST v3 profile '{name}'. Available profiles: {', '.join(list_profiles())}"
        )
    return CAST_V3_PROFILES[key]


def get_profile_prompts(name: str) -> dict[str, SpecialistPromptBank]:
    """Return an ordered `{expert_name: SpecialistPromptBank}` mapping for the given profile."""
    profile = get_profile(name)
    result: dict[str, SpecialistPromptBank] = {}
    for expert in profile.expert_names:
        bank_key = _OPENCAST_DEFAULT_PROMPT_MAP.get(expert, expert)
        if bank_key not in SPECIALIST_PROMPT_BANKS:
            raise KeyError(f"Missing prompt bank for specialist '{expert}' (resolved '{bank_key}')")
        bank = SPECIALIST_PROMPT_BANKS[bank_key]
        if bank.name != expert:
            bank = SpecialistPromptBank(
                name=expert,
                description=bank.description,
                sys_pos=bank.sys_pos,
                sys_neg=bank.sys_neg,
                pairs=bank.pairs,
                default_inject_mode=bank.default_inject_mode,
                default_cnp_clamp=bank.default_cnp_clamp,
                default_target_cos=bank.default_target_cos,
                default_alpha_rel=bank.default_alpha_rel,
            )
        result[expert] = bank
    return result


def build_route_map_matrix(name: str) -> np.ndarray:
    """Return the `(n_routes, 3)` int32 `[prefill, think, answer]` route_map matrix for a profile."""
    profile = get_profile(name)
    mat = np.asarray(profile.route_map, dtype=np.int32)
    if mat.ndim != 2 or mat.shape != (profile.n_routes, 3):
        raise ValueError(f"Invalid route_map shape {mat.shape} for profile '{name}'")
    return mat

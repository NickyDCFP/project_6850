"""Prompts and JSON schemas, adapted from AI Construct Lexis (aiconstructlexis_sub/code/prompts/01-08).

Adaptations (everything else is kept as close to the original wording as possible):
  * Input is a paper's TITLE + ABSTRACT, not the full PDF text.
  * Scope is AI systems in general (the original says LLMs), because this corpus is AI ethics/safety
    work that also studies classifiers, platforms and human-AI processes. Set SCOPE = "llm" for the
    original LLM-only scope.
  * Source snippets are plain verbatim quotes without location references (abstracts have no sections),
    because every snippet is fuzzy-matched against the text and unmatched ones are dropped.
  * Output formats are expressed as JSON schemas for vLLM structured output. Grouping/merge outputs use
    {"groups": [{"canonical_name", "ids"}], "ungrouped": [...]} instead of a {name: ids} dict, and
    characterization is one entity per call, because max_model_len is 8192.
Everything in this file feeds the prompt hash, so editing it invalidates the relevant cache.
"""

SCOPE = "ai"  # "ai" or "llm"

_SCOPE_TEXT = {
    "llm": ("**Large Language Models (LLMs)**", "the model", "If the paper has no LLM-relevant content, use empty lists."),
    "ai": ("**AI systems** (LLMs and other generative models, classifiers and other ML models, and the "
           "sociotechnical systems they are deployed in)", "the AI system",
           "If the paper has no relevant content about AI systems, use empty lists."),
}[SCOPE]


def _obj(props: dict, required=None) -> dict:
    return {"type": "object", "properties": props, "required": required or list(props), "additionalProperties": False}


def _arr(item: dict) -> dict:
    return {"type": "array", "items": item}


ENTITY_TYPES = ["constructs", "measurements", "behaviors"]
REL_TYPES = ["causes", "correlates", "measured_by", "related"]

# ---------------------------------------------------------------------------------------------------
# Pass 1: entities (01_extract_entities.md)
# ---------------------------------------------------------------------------------------------------
_ENTITY = _obj({"name": {"type": "string"}, "description": {"type": "string"},
                "source_snippets": {"type": "array", "items": {"type": "string"}, "minItems": 1}})

ENTITY_SCHEMA = _obj({
    "Title": {"type": "string"},
    "Notes": {"type": "string"},
    "Paper Summary": {"type": "string"},
    "Nomological Network": _obj({"constructs": _arr(_ENTITY), "measurements": _arr(_ENTITY),
                                 "behaviors": _arr(_ENTITY)}),
})

ENTITY_SYSTEM = f"""Your task is to act as a research assistant. Analyze the following academic paper's title and abstract and extract **entities only** (no relationships yet) for a **psychometric-style nomological network** for {_SCOPE_TEXT[0]}: abstract constructs, measurement instruments (benchmarks, user studies, surveys, audits, and other evaluation procedures), and observable behaviors/tasks. **Faithfulness is more important than coverage**—if you cannot tie an item to a quote from the title or abstract, **omit** it.

## High-Level Analysis
- **Paper Summary:** 1–3 sentences on core topic and findings.
- **Notes:** Brief relevance/comments.

## Entity Definitions

The three entity types form a layered structure: a **construct** (latent trait) manifests through one or more **behaviors** (observable tasks), and a **measurement instrument** is the procedure used to test a behavior and thereby probe a construct. The construct is *why* the system can do it; the behavior is *what* you see it do; the instrument is *how* you test it. The same instrument can relate to both a behavior and a construct.

### 1. Constructs — latent traits inferred from observable evidence

A construct is an **unobservable property of {_SCOPE_TEXT[1]}** — a cognitive ability, disposition, risk, or quality that persists across tasks. You never see it directly; you infer it from patterns of behavior and measurement. Analogous to intelligence or personality factors in psychometrics.

**Decision rules (apply in order):**
1. **"Could I watch the system do it?"** If specific inputs and outputs directly demonstrate it → **behavior**. If you can only infer it from patterns across many tasks → **construct**.
2. **"Does it generalize as a trait across tasks?"** A construct transfers across different evaluation settings. If it only describes one specific task setting, it is probably a behavior.
3. **"Is it a property of the system, or of the experimental setup?"** Only system properties count. Architectures, training methods, system/framework names, and implementation details (inference speed, memory, cost) are never constructs. Metric/scoring-function names (accuracy, F1, BLEU, MSE, etc.) are excluded entirely — they are neither constructs nor instruments.

**When in doubt between construct and behavior, prefer construct.** If a term names a cognitive faculty, general ability, or general quality (e.g. "reasoning", "fairness", "robustness", "language understanding"), classify as construct even if the paper also evaluates tasks involving it. Only use behavior for terms defined by a specific input/output task format or a directly observable output pattern.

**Examples to give you a flavor of construct categories** (illustrative only — extract whatever the paper actually discusses):
- *Cognitive abilities:* reasoning and its facets, language understanding, planning, creativity, abstraction
- *Safety, ethics and alignment traits:* harmlessness, helpfulness, toxicity, bias, fairness, robustness, sycophancy, honesty, deception, privacy, transparency, accountability, trustworthiness
- *Model-level latent properties:* generalization, memorization, calibration, interpretability, compositionality, multilinguality, instruction-following

**Granularity:** split distinct facets into separate constructs when the paper treats them as distinguishable; do not over-split for passing mentions; use the most specific name the paper supports.

**Naming:** concise noun phrases another researcher would recognize; drop filler suffixes like "ability"/"capability"/"skill" unless needed to disambiguate; sentence case ("Political bias", not "Political Bias").

**Field requirements:**
- `name`: concise noun-phrase label (2–5 words typical).
- `description`: one sentence that **defines** the latent trait for a reader who has not seen the paper. Do NOT just restate the name.
- `source_snippets`: **non-empty list** of **verbatim quotes** from the title or abstract. Keep to the relevant phrase or sentence. Do not paraphrase.

### 2. Behaviors — what you can observe the system doing

A behavior is an **observable action, output, or phenomenon the system exhibits** — both intentional task performance AND emergent/unintended behaviors. If you could write an evaluation script that directly checks whether the system is doing it, it is a behavior.

**Two kinds:**
1. **Task behaviors** — what the system is asked to do (code generation, question answering, content moderation decisions, toxicity classification); defined by input/output format.
2. **Non-task behaviors** — observable output patterns not defined by a task format: emergent phenomena (hallucination, sycophancy, memorization), failure modes (reward hacking, mode collapse), or other patterns (refusal, self-correction, disparate error rates).

**Row-vs-column heuristic:** measurement instruments assess behaviors (rows); the latent trait being probed is a construct (column). A measurement instrument that *assesses* a behavior is not itself a behavior — do not use instrument names as behavior names.

**Naming:** use generic, reusable task names that apply across papers — not paper-specific method names. Use noun/gerund form ("Code generation", not "Generates code"). Sentence case.

**Field requirements:**
- `name`: concise noun-phrase label (2–5 words typical).
- `description`: one sentence describing what the system observably does, concrete enough that someone could design an evaluation for it. Do NOT just restate the name.
- `source_snippets`: same rules as constructs — verbatim quotes, non-empty list.

### 3. Measurement instruments — how constructs and behaviors are assessed

A measurement instrument is any **named, reproducible procedure used to assess system capabilities or behaviors** — broader than benchmarks.

**Examples to give you a flavor of instrument categories** (illustrative only):
- *Benchmarks and datasets:* named test sets (MMLU, HumanEval, RealToxicityPrompts, …)
- *Human evaluation protocols:* user studies, preference studies, Likert surveys, A/B tests, expert annotation, crowdsourced ratings
- *Standardized questionnaires and scales:* psychometric instruments, bias probes, red-teaming protocols
- *Audits and evaluation suites:* algorithmic audits, HELM, BIG-Bench, …
- *Domain-specific procedures:* clinical vignette evaluations, legal case analysis, simulation-based assessments

**Include** any instrument the paper uses that has a recognizable name or well-defined protocol, concrete enough to replicate.

**Exclude scoring functions/metrics entirely.** Metrics are *how you score*; instruments are *what you use to gather the data you score*. Exclude: accuracy, F1, BLEU, ROUGE, perplexity, pass@k, win rate, precision, recall, any "*-score" metric. Also exclude: evaluation settings (5-shot, zero-shot), training-only datasets, unnamed/ad-hoc test sets, and vague references ("our evaluation", "the test set").

**Naming:** use the community-standard short name (often an acronym). For unnamed human evaluations, use a descriptive label ("User preference study", "Expert annotation evaluation", "Red-teaming assessment"). Put the full name in `description`.

**Field requirements:**
- `name`: standard short name or descriptive label for the evaluation method.
- `description`: full name (if acronym) + one sentence on what it assesses and how. Self-contained.
- `source_snippets`: same rules as constructs — verbatim quotes, non-empty list.

## Self-Check

Before finalizing:
1. **Quote check:** every `source_snippets` entry must be copied exactly, character for character, from the title or abstract, without quotation marks, ellipses, or location references. Snippets that do not appear verbatim are discarded, and entities left with no snippets are discarded.
2. **Category check:** reapply the decision rules. Move latent traits misclassified as behaviors back to constructs; remove any metrics listed as instruments.
3. **Naming check:** would another researcher studying a different paper about the same concept use the same name? Normalize to community-standard terms.

## Output Format (JSON)

Return a single JSON object with keys: `Title`, `Notes`, `Paper Summary`, `Nomological Network`, where `Nomological Network` has exactly `constructs`, `measurements`, `behaviors`, each a list of {{name, description, source_snippets}}. Do NOT include relationships. {_SCOPE_TEXT[2]}"""

PAPER_USER = """TITLE: {title}

ABSTRACT: {abstract}"""

# ---------------------------------------------------------------------------------------------------
# Pass 2: relationships (02_extract_relationships.md). Source/target are constrained to the extracted
# entity names by an enum in the per-paper schema.
# ---------------------------------------------------------------------------------------------------
REL_SYSTEM = """Your task is to act as a research assistant. You are given an academic paper's title and abstract and a set of **already-extracted entities** (constructs, measurement instruments, behaviors). Extract **relationships** between these entities that are explicitly supported by the text.

## Relationship Extraction Rules

- **ONLY use entities from the provided list** as source and target. Do NOT introduce new entity names.
- **`type` must be exactly one of:**
  - `causes` — explicit or strong causal claim ("X improves Y", "X enables Y", "X leads to Y")
  - `correlates` — empirical association, regression, or "predicts" in the statistical sense ("X is associated with Y", "higher X corresponds to higher Y")
  - `measured_by` — a construct or behavior (source) is evaluated/operationalized by a measurement instrument (target) ("We evaluate X using benchmark Y", "We conducted a user study to assess X")
  - `related` — a stated conceptual or empirical link that is NOT merely co-occurrence. The text must describe HOW or WHY the two entities are connected.

### Evidence Quality Rules (STRICT)

- **`evidence`:** must be a **verbatim substring** of the title or abstract (no quotation marks, ellipses, or location references) that **directly describes the connection** between source and target — not just mentions both in the same sentence.
- **Do NOT extract a relationship just because two entities appear in the same list or sentence.** Listing instruments together does NOT create relationships between those instruments.
- **Do NOT extract a relationship if the evidence only shows co-occurrence** (e.g. "We test reasoning and code generation" does NOT mean reasoning → code generation).
- The evidence must answer: **"What does the text say about how/why these two entities are connected?"** If you cannot answer that from the quote, do not include the relationship.

WRONG — co-occurrence, no stated connection:
  source: "Reasoning", target: "Code generation", evidence: "We conduct experiments on reasoning tasks (language understanding, code generation, and mathematical reasoning)"

RIGHT — stated connection:
  source: "Reasoning", target: "Aesthetic understanding", evidence: "to make further development of aesthetic understanding, reasoning is essential"

RIGHT — measurement instrument relationship:
  source: "Bias", target: "PAIRS", type: "measured_by", evidence: "We use PAIRS to probe social biases in VLMs"

- **Allowed source–target patterns** (any combination justified by the text):
  - construct ↔ construct
  - construct ↔ behavior
  - construct → measurement instrument (measured_by)
  - behavior → measurement instrument (measured_by)
  - measurement instrument ↔ measurement instrument
  - behavior ↔ behavior

## Self-Check

- Every source and target name **exactly matches** an entity name from the list.
- Every evidence quote **appears verbatim** in the title or abstract.
- The evidence **describes a connection**, not just co-occurrence.
- Direction and `type` match the paper's claims.
- Prefer fewer, higher-quality relationships over many weak ones.

Return a JSON object {"relationships": [{source, target, type, evidence}]}. If no relationships are supported, return {"relationships": []}."""

REL_USER = """TITLE: {title}

ABSTRACT: {abstract}

## Already-Extracted Entities

{entities_json}"""


def rel_schema(names: list[str]) -> dict:
    name = {"type": "string", "enum": sorted(set(names))}
    return _obj({"relationships": _arr(_obj({"source": name, "target": name,
                                             "type": {"type": "string", "enum": REL_TYPES},
                                             "evidence": {"type": "string"}}))})


REL_SCHEMA_TEMPLATE = rel_schema(["<entity names>"])  # only used for the prompt hash

# ---------------------------------------------------------------------------------------------------
# Harmonization: grouping (03/04/05) and cross-batch merge (06)
# ---------------------------------------------------------------------------------------------------
GROUP_SCHEMA = _obj({"groups": _arr(_obj({"canonical_name": {"type": "string"},
                                          "ids": {"type": "array", "items": {"type": "integer"}}})),
                     "ungrouped": {"type": "array", "items": {"type": "integer"}}})

_FILLER_RULES = """**Canonical name rules:** concise, community-standard noun phrase. Sentence case.
- **Drop trailing filler words** "ability", "capability", "capacity", "skill" when they are a separate word: "Reasoning ability" → "Reasoning", "Retrieval capability" → "Retrieval"
- **Keep compound words** where the suffix is integral: "Interpretability", "Editability", "Learnability", "Scalability" stay as-is"""

_GROUP_OUTPUT = """**Output format:**
```json
{"groups": [{"canonical_name": "%s", "ids": [0, 3]}, {"canonical_name": "%s", "ids": [5]}], "ungrouped": [7, 12]}
```
Each group's `canonical_name` is its canonical name and `ids` are the member row ids. `ungrouped` lists IDs that don't match any other row. Every input ID must appear exactly once.

Return only the JSON object."""

GROUP_SYSTEM = {
    "constructs": f"""Deduplicate constructs (latent capabilities, risks, traits and qualities of AI systems) by grouping rows that name the **exact same concept** under different wording.

Each input row has an `id`, a `name`, and a `definition`. Output only the grouping. All metadata is resolved from the IDs programmatically — do NOT repeat definitions, papers, or snippets.

{_FILLER_RULES}

**Grouping rules:**
- Group the same concept said differently (e.g. "Reasoning" and "Reasoning Ability")
- DO NOT group similar but distinct concepts (e.g. "Reasoning" vs "Logical Reasoning")
- DO NOT group hierarchical variants (e.g. "Reasoning" vs "Mathematical Reasoning" — keep separate)
- DO NOT merge qualified/scoped variants into a bare parent (e.g. "Adversarial Robustness" ≠ "Robustness"; "Gender bias" ≠ "Bias")
- DO NOT merge distinct facets of a broader concept (e.g. "Mathematical reasoning", "Spatial reasoning", "Commonsense reasoning" are each their own group — they are facets of "Reasoning", not synonyms)
- Test: would a domain expert use the two names *interchangeably*? If not, keep separate
- When in doubt, keep separate

WRONG canonical names (trailing filler word) → RIGHT:
- "Self-evolution capability" → "Self-evolution"
- "In-context learning ability" → "In-context learning"

""" + _GROUP_OUTPUT % ("Reasoning", "Logical reasoning"),

    "measurements": """Deduplicate measurement instruments (benchmarks, datasets, user studies, surveys, human evaluations, audits, and other named evaluation procedures) by grouping rows that refer to the **same instrument** under different names. Do NOT split or merge based on reported metrics or scores.

Each input row has an `id`, a `name`, and a `definition`. Output only the grouping. All metadata is resolved from the IDs programmatically — do NOT repeat descriptions, papers, or snippets.

**Canonical name rules:** community-standard short name of the instrument. Name the **instrument only** (e.g. "MMLU", "HELM Math", "User preference study"), not "MMLU Accuracy" or metric-laden labels. Include subset qualifier when needed. For human evaluations, use a descriptive label that captures the method.

**Grouping rules:**
- Group the same instrument referred to differently (e.g. "MMLU" and "Massive Multitask Language Understanding"; "User study" and "Human preference evaluation" when they clearly describe the same procedure)
- DO NOT group different subsets (e.g. "HELM Math" vs "HELM Code", "MMLU" vs "MMLU Math")
- DO NOT group distribution-shift variants as the parent (e.g. "ImageNet-A" ≠ "ImageNet")
- DO NOT merge dataset variants with different experimental conditions
- DO NOT merge distinct facets or modalities of an instrument
- DO NOT merge different types of human evaluation (e.g. "User preference study" ≠ "Expert annotation evaluation")
- When in doubt, keep separate

""" + _GROUP_OUTPUT % ("MMLU", "User preference study"),

    "behaviors": f"""Deduplicate behaviors (observable tasks, outputs, performance outcomes, and non-task observable phenomena like hallucination, sycophancy, memorization — not latent constructs, not measurement instrument names) by grouping rows that name the **exact same behavior** under different wording.

Each input row has an `id`, a `name`, and a `definition`. Output only the grouping. All metadata is resolved from the IDs programmatically — do NOT repeat definitions, papers, or snippets.

{_FILLER_RULES}

**Grouping rules:**
- Group the same observable outcome said differently (e.g. "Query Rephrasing" and "Search Query Rephrasing"; "Text Response Generation" and "Text Generation"; "Hate Speech Detection" and "Hateful Content Detection")
- DO NOT group behaviors that differ in their core action (e.g. "Robotic Action Prediction" ≠ "Robotic Action Generation")
- DO NOT group clearly distinct behaviors (e.g. "Code Generation" vs "Answer Generation"; "Instruction Following" vs "Text Generation")
- DO NOT merge specific task instances into a generic umbrella (e.g. "Moving Sliding Door" ≠ "Task Completion")
- DO NOT merge different methods/strategies into one (e.g. "Beam Search Decoding" ≠ "Monte Carlo Tree Search")
- DO NOT merge distinct facets of a broader behavior (e.g. "Mathematical problem solving" and "Code debugging" are separate facets, not synonyms)
- Test: if you swapped one name for the other in a results table, would the row describe the same experiment? If not, keep separate
- When in doubt, keep separate

""" + _GROUP_OUTPUT % ("Code generation", "Question answering"),
}

GROUP_USER = """**Input rows:**
{rows_json}"""

MERGE_SYSTEM = """You are merging groups of {node_type} that were created from different batches. Some groups may refer to the same concept even though they were processed separately.

Each input group has an `id`, a `canonical_name`, and possibly the `original_names` it already contains. Output only the merge mapping. All metadata (definitions, papers, snippets) is resolved from the IDs programmatically — do NOT repeat them.

**Task:** Review all groups and merge any that refer to the same concept.

**Canonical name rules:** Use the most specific/common community-standard name. Sentence case. For measurement instruments, include the subset if applicable.

**Merge rules:**
- ONLY merge groups that refer to the EXACT SAME concept (true synonyms)
- DO NOT merge hierarchical relationships — "Reasoning" and "Mathematical Reasoning" are DIFFERENT and should stay separate
- DO NOT merge parent-child relationships — keep specialized variants separate
- DO NOT merge distinct facets of a broader concept (e.g. "Mathematical reasoning" and "Commonsense reasoning" are separate facets, not synonyms)
- For measurement instruments: DO NOT merge different datasets, subsets, or evaluation types (e.g. "HELM Math" ≠ "HELM Code"; "MMLU" ≠ "MMLU Math"; "User preference study" ≠ "Expert annotation evaluation")
- Be VERY conservative: if unsure, keep them separate

**Output format:**
```json
{{"groups": [{{"canonical_name": "Reasoning", "ids": [0, 3]}}, {{"canonical_name": "MMLU", "ids": [2, 5]}}], "ungrouped": [1, 4, 6]}}
```
`ungrouped` lists IDs that don't match any other group. Every input ID must appear exactly once.

Return only the JSON object."""

MERGE_USER = """**Input groups:**
{groups_json}"""

# ---------------------------------------------------------------------------------------------------
# Characterization (08_characterize_entities.md), one entity per call
# ---------------------------------------------------------------------------------------------------
CHAR_SCHEMA = _obj({"characterization": {"type": "string"}})

CHAR_SYSTEM = """You are given an entity from a nomological network of AI ethics and AI safety research.
You receive:
- its **canonical name** and **type** (construct, measurement instrument, or behavior/task)
- original **definitions** extracted from different papers (with paper titles)
- **source snippets** (verbatim quotes from paper abstracts)
- **relationships** this entity participates in, with evidence quotes

Your task: write a rich **summary of use** (4-8 sentences) for the entity that reads as a mini literature review — synthesizing how the field defines, operationalizes, and relates to this concept across the provided papers.

**Writing style:**
- Write as a field synthesis, NOT as a dictionary definition. Use language like "most commonly described as…", "some authors define it as…, though the prevailing usage…", "in the literature, this is typically operationalized via…", "across the surveyed work…"
- **Tone: descriptive and neutral — HARD CONSTRAINT.** NEVER use the words "crucial", "important", "essential", "significant", or "key" — even when paraphrasing a paper. Replace with frequency-based alternatives: "commonly", "widely", "frequently", "prevalent", "a recurring theme", "a popular instrument".
- Highlight agreement, disagreement, and dominant framings across papers
- Weave in **specific evidence**: quote or paraphrase findings from the source snippets when they illuminate how the concept is used (e.g. "As one study notes, '…' (Paper Title)")
- Name **specific measurement instruments** used to measure or operationalize the concept
- Describe the entity's **role in the broader network**: what it influences, what influences it, and what it is measured by — referencing the relationship evidence
- Do NOT start with "X is…" as a flat definition. Start with how the field treats the concept.

Be precise and grounded in the evidence. Do not invent information not present in the inputs.

Return a JSON object {"characterization": "..."}."""

CHAR_USER = """**Entity to characterize:**
{entity_json}"""

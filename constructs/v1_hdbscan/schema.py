"""Prompts and JSON schemas for construct extraction and cluster labeling.

Everything in this file feeds the prompt hash used as part of the cache key, so editing
a prompt or schema automatically invalidates cached LLM responses.
"""

SPAN = {
    "type": "string",
    "description": "Exact, contiguous, verbatim copy of text from the TITLE or ABSTRACT supporting this item.",
}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _arr(item: dict) -> dict:
    return {"type": "array", "items": item}


ENTITY_TYPES = [
    "constructs",
    "operationalizations",
    "instruments",
    "behavioral_indicators",
    "measured_systems",
    "controls",
    "relations",
    "validity_evidence",
]

# ID prefix per entity type that relations may reference.
ID_PREFIX = {"constructs": "C", "operationalizations": "O", "instruments": "I", "behavioral_indicators": "B"}

EXTRACTION_SCHEMA = _obj({
    "constructs": _arr(_obj({
        "id": {"type": "string", "description": "C1, C2, ..."},
        "evidence_span": SPAN,
        "name": {"type": "string"},
        "definition": {"type": "string"},
        "definition_status": {"type": "string", "enum": ["explicit", "inferred"]},
    })),
    "operationalizations": _arr(_obj({
        "id": {"type": "string", "description": "O1, O2, ..."},
        "evidence_span": SPAN,
        "description": {"type": "string"},
    })),
    "instruments": _arr(_obj({
        "id": {"type": "string", "description": "I1, I2, ..."},
        "evidence_span": SPAN,
        "name": {"type": "string"},
        "kind": {"type": "string", "enum": [
            "benchmark_or_dataset", "metric", "survey_or_questionnaire", "annotation_protocol",
            "classifier_or_model_judge", "audit_or_experiment_protocol", "other"]},
    })),
    "behavioral_indicators": _arr(_obj({
        "id": {"type": "string", "description": "B1, B2, ..."},
        "evidence_span": SPAN,
        "description": {"type": "string"},
    })),
    "measured_systems": _arr(_obj({
        "evidence_span": SPAN,
        "type": {"type": "string", "enum": ["LLM", "classifier", "sociotechnical", "human", "other"]},
        "description": {"type": "string"},
    })),
    "controls": _arr(_obj({
        "evidence_span": SPAN,
        "description": {"type": "string"},
    })),
    "relations": _arr(_obj({
        "evidence_span": SPAN,
        "source_id": {"type": "string"},
        "relation": {"type": "string", "enum": ["operationalizes", "measures", "indicates", "related_to"]},
        "target_id": {"type": "string"},
        "stance": {"type": "string", "enum": ["asserted", "tested", "hedged"]},
        "note": {"type": "string"},
    })),
    "validity_evidence": _arr(_obj({
        "evidence_span": SPAN,
        "type": {"type": "string", "enum": [
            "content", "construct", "convergent", "discriminant", "criterion_or_predictive",
            "reliability", "inter_annotator_agreement", "human_judgment_alignment", "robustness", "other"]},
        "description": {"type": "string"},
    })),
})

EXTRACTION_SYSTEM = """You are an expert in measurement theory and research methodology. You annotate the TITLE and ABSTRACT of AI ethics / AI safety papers to recover their measurement structure: which abstract constructs they study, and how those constructs are operationalized, measured, and validated.

Use ONLY the given title and abstract. Do not use outside knowledge about the paper. If something is not described, return an empty list for it. Precision matters more than recall.

ENTITIES
- constructs: abstract, latent properties the paper aims to characterize, measure, or improve (e.g. "political bias", "toxicity", "honesty", "fairness", "trust"). Not methods, datasets, or models.
  - name: short noun phrase as used in the paper.
  - definition: one sentence. definition_status = "explicit" if the text itself defines or characterizes the construct (then paraphrase that characterization closely); "inferred" if you composed the gloss from context (then keep it short and neutral).
- operationalizations: how a construct is turned into something observable/computable (e.g. "bias defined as unequal moderation rates across left- and right-leaning videos").
- instruments: concrete tools used to measure: benchmarks/datasets, metrics, surveys/questionnaires, annotation protocols, classifiers or model judges, audit/experiment protocols.
- behavioral_indicators: specific observable behaviors or outputs treated as signs of a construct (e.g. "refusing harmful requests", "comment removal").
- measured_systems: the system whose properties are being measured. type: LLM (large/generative language models), classifier (non-generative ML models, e.g. toxicity or vision classifiers), sociotechnical (platforms, organizations, human-AI processes), human (people as study subjects), other.
- controls: variables, conditions, baselines, or adjustments used to rule out confounds (e.g. "controlled for hate speech with propensity scoring").
- relations: links between extracted items, referenced by id.
  - operationalizes: O-id -> C-id
  - measures: I-id -> C-id or O-id
  - indicates: B-id -> C-id
  - related_to: C-id -> C-id (any substantive relation between constructs; describe it in note, e.g. "trade-off", "causes", "correlates with")
  - stance: "tested" if the paper empirically examines the relation; "asserted" if stated as given or by design; "hedged" if stated with uncertainty (may, might, suggest, could).
  - note: brief; empty string if nothing to add.
- validity_evidence: evidence offered that a measurement is valid or reliable (e.g. agreement with human judgments, inter-annotator agreement, convergent correlations, robustness checks).

IDS: number items within each list with prefixes C, O, I, B (C1, C2, ...). Relations may only reference ids you defined.

EVIDENCE SPANS (mandatory for every item):
- evidence_span must be copied EXACTLY, character for character, from the title or abstract: one contiguous passage, ideally 5-40 words.
- Do not paraphrase, shorten with ellipses, merge separate passages, fix typos, or change capitalization.
- Items whose span is not found verbatim in the text will be discarded.

Return only the JSON object."""

EXTRACTION_USER = """TITLE: {title}

ABSTRACT: {abstract}"""


LABEL_SCHEMA = _obj({
    "canonical_label": {"type": "string"},
    "canonical_definition": {"type": "string"},
    "coherence": {"type": "string", "enum": ["high", "medium", "low"]},
    "outlier_member_numbers": {"type": "array", "items": {"type": "integer"}},
    "rationale": {"type": "string"},
})

LABEL_SYSTEM = """You are an expert in measurement theory helping build a taxonomy of constructs studied in AI ethics and AI safety research.

You are given a numbered list of construct mentions (name: definition) extracted from different papers and grouped together by embedding similarity. Propose:
- canonical_label: a short (1-5 word), specific noun phrase naming the shared construct, in the field's usual terminology. Prefer the most specific label that covers most members; avoid umbrella terms like "AI ethics" unless the members really are that broad.
- canonical_definition: one sentence defining the canonical construct.
- coherence: "high" if all members denote essentially the same construct, "medium" if they are closely related variants, "low" if the group mixes distinct constructs.
- outlier_member_numbers: numbers of members that do not fit the canonical label (empty list if none).
- rationale: one or two sentences explaining the choice.

Return only the JSON object."""

LABEL_USER = """Construct mentions in this cluster ({n_shown} shown of {n_total}):

{members}"""

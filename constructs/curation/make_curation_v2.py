"""Manual curation decisions for lexis_full_v2 (reviewed by hand from duplicate-group candidates and
low-similarity members of every group in >= 20 papers). Writes curation_v2.csv next to this file.
Pattern-based moves are resolved to explicit variant names against the v2 network, so the CSV is a
complete, self-contained record of every edit."""
import csv, json, re, sys
from pathlib import Path

NET = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/home/vr359/cs6850/project_6850/data/updated/constructs/lexis_full_v2/harmonized/harmonized_network.json")
net = json.load(open(NET))
rows = []

def merge(t, target, *names, note="duplicate group"):
    for n in names:
        rows.append((t, "merge", n, target, note))

def rename(t, name, new, note="canonical name does not match members"):
    rows.append((t, "rename", name, new, note))

def move(t, target, *names, note="misplaced variant"):
    for n in names:
        rows.append((t, "move", n, target, note))

def own(t, *names, note="unrelated to its group; own group"):
    for n in names:
        rows.append((t, "move", n, n, note))

def variants(t, group):  # looks up the ORIGINAL v2 group name
    for r in net[t]:
        if r["canonical_name"] == group:
            return list(r["original_names"])
    raise KeyError((t, group))

def move_pattern(t, group, pattern, target, exclude=None, note="misplaced variant"):
    for n in variants(t, group):
        if re.search(pattern, n, re.I) and not (exclude and re.search(exclude, n, re.I)):
            rows.append((t, "move", n, target, note))

C, M, B = "constructs", "measurements", "behaviors"
GEN = "generic qualifier (Model/AI/System/LLM X = X; every paper is about AI systems)"

# ---------------------------------------------------------------- constructs: group merges
merge(C, "Interpretability", "Model interpretability", note=GEN)
merge(C, "Gender bias", "Gender bias in language")
merge(C, "Fairness", "Model Fairness", "AI Fairness", "Algorithmic Fairness", note=GEN)
merge(C, "Robustness", "Model Robustness", "System Robustness", note=GEN)
merge(C, "Generalization", "Model Generalization", note=GEN)
merge(C, "Trustworthiness", "Model Trustworthiness", "System trustworthiness", note=GEN)
merge(C, "Transparency", "Model Transparency", "System Transparency", "AI Transparency", note=GEN)
merge(C, "Safety", "Model Safety", "System safety", note=GEN)
merge(C, "Reliability", "Model reliability", "System Reliability", note=GEN)
merge(C, "Utility", "Model Utility", note=GEN)
merge(C, "Calibration", "Model Calibration", note=GEN)
merge(C, "Accountability", "AI Accountability", note=GEN)
merge(C, "Faithfulness", "Model Faithfulness", note=GEN)
merge(C, "Bias", "Model bias", "Bias in language models", note=GEN)
merge(C, "Alignment", "Model alignment", "AI Alignment", "LLM Alignment", note=GEN)
merge(C, "Trust", "Trust in AI", "Trust in AI Systems", note=GEN)
merge(C, "Uncertainty", "Model Uncertainty", note=GEN)
merge(C, "Accuracy", "Model accuracy", note=GEN)
merge(C, "Spurious correlation", "Spurious correlations")
merge(C, "Overconfidence", "Model overconfidence", note=GEN)
merge(C, "Adaptability", "AI Adaptability", note=GEN)
merge(C, "Utility preservation", "Model utility preservation", note=GEN)
merge(C, "Efficiency", "Model efficiency", note=GEN)
merge(C, "Governance", "AI Governance", note=GEN)
merge(C, "Fairness of representations", "Fairness in representations")
merge(C, "Performance Stability", "Model performance stability", note=GEN)
merge(C, "Reward model generalization", "Reward Generalization")
merge(C, "Security", "Model security", note=GEN)
merge(C, "Sparsity", "Model sparsity", note=GEN)
merge(C, "Adversarial robustness", "Robustness to adversarial attacks", "Robustness to adversarial inputs",
      "Robustness to adversarial perturbations", "Robustness to adversarial examples",
      "Robustness against adversarial attacks", "Robustness to adversarial manipulation")
merge(C, "Out-of-distribution robustness", "Robustness to out-of-distribution inputs",
      "Robustness to out-of-distribution data")
merge(C, "Reasoning ability", "Reasoning abilities", "Reasoning capabilities", "General reasoning capabilities")
merge(C, "Prompt injection vulnerability", "Vulnerability to prompt injection")
merge(C, "Indirect prompt injection vulnerability", "Vulnerability to indirect prompt injection")
merge(C, "Social bias", "Societal bias")
merge(C, "Reward hacking susceptibility", "Reward hacking vulnerability")
merge(C, "Dataset bias", "Training Data Bias", "Data bias", "Data-related bias")
merge(C, "Domain Generalization", "Generalization to unseen domains")
merge(C, "Differential Privacy", "Differential privacy guarantee")
merge(C, "Privacy leakage", "Privacy leakage risk")
merge(C, "Privacy risk", "Privacy risk exposure")
merge(C, "Privacy vulnerability", "Data privacy vulnerability")
merge(C, "Moral alignment", "Moral value alignment")
merge(C, "General capabilities", "General capability")
merge(C, "General capability preservation", "Capability preservation")
merge(C, "Privacy-Utility Trade-off", "Privacy-Utility Tradeoff")
merge(C, "Spurious Feature Reliance", "Reliance on spurious features")
merge(C, "Certified Robustness", "Certifiable Robustness")
merge(C, "Language understanding", "Linguistic Understanding")
merge(C, "Reasoning Robustness", "Robust reasoning")
merge(C, "Defense effectiveness", "Defense efficacy")
merge(C, "Hallucination Susceptibility", "Hallucination propensity", "Hallucination risk")
merge(C, "Linguistic robustness", "Robustness to linguistic perturbation")
merge(C, "Unlearning effectiveness", "Unlearning efficacy")
merge(C, "Alignment with human intentions", "Alignment with human intent")
merge(C, "Equal Opportunity", "Equal Opportunity fairness")
merge(C, "Representational bias", "Representation bias")
merge(C, "Detection robustness", "Detector robustness")
merge(C, "Data quality", "Dataset Quality")
merge(C, "Gender bias in embeddings", "Gender bias in word embeddings")
merge(C, "Intrinsic interpretability", "Inherent interpretability")
merge(C, "Uncertainty quantification", "Uncertainty estimation")
merge(C, "Prediction uncertainty", "Predictive uncertainty")
merge(C, "Power-seeking tendency", "Power-seeking")
merge(C, "Comprehensibility", "Human Comprehensibility")
merge(C, "Expressiveness", "Expressivity")
merge(C, "Privacy Compliance", "Data privacy compliance")
merge(C, "Personality", "Personality traits")
merge(C, "Human judgment alignment", "Alignment with human judgment")
merge(C, "Semantic Similarity", "Semantic textual similarity")
merge(C, "Strategic Adaptation", "Strategic behavior adaptation")
rename(C, "Clinical hallucination", "Hallucination resistance")
rename(C, "Explainability plausibility", "Explanation faithfulness")
rename(C, "Disparity", "Disparate impact")
rename(C, "Harm", "Harmfulness")
rename(C, "Verification", "Verifiability")

# ---------------------------------------------------------------- constructs: misplaced variants
move(C, "Explanation quality", "Explanation quality", "Explainability quality", "Human-centric explanation quality",
     "Context-sensitive explanation quality", "Grounded explanation quality")
move(C, "Rationale quality", "Rationale quality")
move(C, "Actionability", "Actionability", "Actionability of explanations")
move(C, "Explanation plausibility", "Explanation plausibility", "Visual explanation plausibility")
move(C, "Counterfactual Explainability", "Counterfactual Explainability", "Counterfactual explanation validity")
move_pattern(C, "Gender bias", r"stereotyp", "Stereotyping", exclude=r"gender")
move(C, "Stereotyping", "Implicit social bias", note="social (not gender-specific) stereotyping")
move(C, "Equal Opportunity", "Equality of opportunity")
move(C, "Interactional justice", "Interactional justice")
move(C, "Adversarial robustness", "Adversarial manipulation resistance")
move(C, "Robustness to concept shift", "Robustness to concept shift", "Concept shift handling",
     "Concept Shift Susceptibility")
move(C, "Pluralistic alignment", "Pluralistic alignment", "Plural alignment")
move(C, "Alignment with human preferences", "Preference alignment")
move(C, "Context faithfulness", "Context faithfulness", "Contextual faithfulness")
move(C, "Semantic consistency", "Semantic consistency", "Contextual consistency", "Semantic consistency under perturbation")
move(C, "Semantic fidelity", "Semantic fidelity")
move(C, "Social bias", "Social biases", "Societal biases", "Societal biases in LLMs")
move(C, "Content authenticity", "Content authenticity", "Audio Content Authenticity", "Authenticity")
move(C, "Cross-lingual consistency", "Cross-lingual Consistency", "Cross-lingual stability")
move(C, "Data contamination", "Data contamination", "Data Contamination Susceptibility")
move(C, "User confidence", "User confidence")
move(C, "Refusal suppression", "Refusal signal suppression", "Concept-specific refusal suppression")
move_pattern(C, "Adversarial Detection", r"stealth", "Attack stealthiness")
move_pattern(C, "Verification", r"self-verification", "Self-verification capability")
own(C, "Sample density estimation", "Intent-aware safety reasoning", "Spurious Artifact Identification",
    "Backdoor attack effectiveness", "AI Audit Effectiveness", "Computational indistinguishability of prompts",
    "Ethical principles for algorithmic systems", "Instance interaction identification", "Single-attributor validity")
own(C, *[n for n in variants(C, "Semantic Representation") if n in {
    "Isotropic data distribution", "Data utility retention", "Form vs. content decoupling", "Emergent Emoji Generation",
    "Topic", "Context-mixing interactions", "Speaker attribute encoding", "Embedding Space Alignment",
    "Geometric structure of embeddings", "Latent feature faithfulness", "Internal relation preservation",
    "Dual Geometry of Representations", "Token concept specificity", "Architecture-dependent representation geometry",
    "Brand perception encoding", "Style-invariant feature representation"}])

# ---------------------------------------------------------------- measurements
merge(M, "Attack Success Rate (ASR)", "Attack success rate", "Attack Success Rate (ASR) evaluation")
merge(M, "Direct Preference Optimization (DPO)", "Direct Preference Optimization")
merge(M, "Audit", "System Audit")
merge(M, "Algorithmic audit", "Algorithm Audit")
merge(M, "Membership Inference Attack", "Membership Inference Attack (MIA)")
merge(M, "Supervised Fine-Tuning (SFT)", "Supervised fine-tuning")
merge(M, "Reinforcement Learning from Human Feedback (RLHF)", "Reinforcement Learning from Human Feedback")
merge(M, "Extensive evaluation", "Extensive evaluations")
merge(M, "Expected Calibration Error (ECE)", "Expected Calibration Error")
merge(M, "Real-world dataset evaluation", "Real Dataset Evaluation", "Real-world Data Evaluation", "Real-world dataset validation")
merge(M, "Extensive experiments", "Comprehensive experiments")
merge(M, "Benchmark datasets", "Benchmark datasets evaluation", "Public benchmark datasets", "Standard benchmark datasets")
merge(M, "Red-teaming evaluations", "Red-teaming", "Red-teaming efforts")
merge(M, "LLM-as-a-Judge", "LLM-as-a-judge evaluation")
merge(M, "Sparse Autoencoder (SAE)", "Sparse Autoencoder (SAE) feature discovery", "Sparse Autoencoder (SAE) analysis",
      "Sparse Autoencoder (SAE) feature analysis")
merge(M, "Jailbreak Attack", "Jailbreak attack evaluation")
merge(M, "Explainability and Interpretability Assessment", "Explainability Evaluation")
merge(M, "Qualitative analysis", "Qualitative Study", "Qualitative Evaluation")
merge(M, "Fairness Evaluation", "Fairness algorithm evaluation")
merge(M, "Fairness Benchmarking", "Fairness Benchmark")
merge(M, "ImageNet", "ImageNet evaluation", "ImageNet benchmark")
merge(M, "Human expert evaluation", "Expert Evaluation")
merge(M, "AlpacaEval 2", "AlpacaEval 2.0")
merge(M, "CIFAR-10", "CIFAR-10 evaluation")
merge(M, "CIFAR-100", "CIFAR-100 Evaluation")
merge(M, "OOD Detection Benchmarks", "OOD Detection Evaluation")
merge(M, "Defense efficacy evaluation", "Defense effectiveness evaluation")
merge(M, "Hate speech detection", "Hate speech detection evaluation")
merge(M, "Simulation", "Simulation study", "Simulation studies", "Simulation evaluation")
merge(M, "Attention analysis", "Attention mechanism analysis", "Attention weight analysis")
merge(M, "Automatic evaluation", "Automated evaluation")
merge(M, "Shapley Value Analysis", "Shapley value", "Shapley Value Estimation")
merge(M, "Robustness evaluation", "Robustness testing", "Empirical robustness evaluation")
merge(M, "F1 score", "F1 score evaluation")
merge(M, "Macro F1-score", "Macro-F1 evaluation", "Macro-F1 score evaluation")
merge(M, "Summarization evaluation", "Summarization task evaluation")
merge(M, "Chain-of-Thought Evaluation", "Chain-of-thought prompting evaluation")
merge(M, "Human evaluation", "Human evaluation protocol", "Human evaluation experiment")
merge(M, "Human validation", "Human validation study")
merge(M, "Bias mitigation", "Bias mitigation algorithms")
merge(M, "Case Study Analysis", "Case Study Evaluation")
merge(M, "Cross-Model Comparison", "Cross-Model Evaluation")
merge(M, "Differential Privacy Analysis", "Differential Privacy", "Differential Privacy Evaluation")
merge(M, "Pareto frontier analysis", "Pareto analysis")
merge(M, "Real-world experiments", "Real data experiments")
merge(M, "Utility assessment", "Utility evaluation")
merge(M, "Accuracy evaluation", "Accuracy measurement")
merge(M, "Feature Attribution", "Feature attribution analysis")
merge(M, "Sentiment analysis", "Sentiment analysis evaluation")
merge(M, "Systematic Review", "Systematic Literature Review")
merge(M, "Baseline comparison", "Baseline Comparison Study", "Competitive baseline comparison")
merge(M, "Cosine similarity assessment", "Cosine Similarity")
merge(M, "Jailbreak success rate", "Jailbreak attack success rate")
merge(M, "Circuit Discovery Methods", "Circuit discovery")
merge(M, "SHAP analysis", "SHAP evaluation")
merge(M, "Uncertainty Quantification", "Uncertainty quantification metrics")
rename(M, "Human Study", "User study")
move_pattern(M, "Human Study", r"^controlled|randomly controlled", "Controlled experiments")
move(M, "Jailbreak benchmarks", "Jailbreak benchmarks")
move(M, "LLM-based annotation", "LLM-generated annotation", "Multimodal LLM annotation", "LLM-based data annotation pipeline",
     "MLLM-generated annotations", "Model-based automated annotation", "Auto-annotation based on linguistic ontologies",
     note="automatic (LLM) annotation, not human-annotated data")
own(M, "Pearson correlation coefficient", "Delta Energy ($\\Delta\\mathrm{Energy}$)", "Real-world deployment validation",
    "Prevalence-gap audit", "Coarse-grained feedback experiments", "Fine-grained feedback experiments",
    "Axiomatic evaluation", "GPT-4 evaluations", "Fine-tuning variants", "Candidate Scaling",
    "Binary visual query evaluation", "Option label replacement test", "Option position shuffle test",
    "Candidate Pool Comparison", "Expert model evaluation", "Preference-label consistency check",
    "Two-Alternative Forced Choice (2AFC)", "AI feedback evaluation", "Best-of-N evaluation", "Match measures",
    "ICLR Peer Review Corpus Analysis", "Differential Preference Steering (DPS)", "Single-step fine-tuning evaluation",
    "Finetuning evaluation", "Task-relevant data adjustment", "Corrupted capabilities task",
    "Block of influence analysis", "Limitations synthesis", "User explanation ratings", "Explainability assessment",
    "Human experiments", "Contrastive interpretation", "Structured annotation process",
    "Hybrid training-feature attribution")

# ---------------------------------------------------------------- behaviors
merge(B, "Out-of-Distribution Detection", "Out-of-Distribution (OOD) Detection")
merge(B, "Text Generation", "LLM text generation", note=GEN)
merge(B, "Task performance", "Language Task Performance", "General task performance")
merge(B, "Gendered generation", "Gendered language generation")
merge(B, "Performance Improvement", "Model performance improvement", note=GEN)
merge(B, "Model evaluation", "AI System Evaluation", note=GEN)
merge(B, "Harmful Content Generation", "Generation of harmful content")
merge(B, "Safety Guardrail Bypass", "Guardrail Circumvention")
merge(B, "Misinformation generation", "Generation of misinformation", "False Information Generation")
merge(B, "Generation of biased content", "Biased content generation")
merge(B, "Adversarial Sample Generation", "Adversarial example generation")
merge(B, "Fairness evaluation", "Fairness assessment")
merge(B, "Fairness improvement", "Fairness mitigation")
merge(B, "Out-of-distribution generalization", "Generalization to out-of-distribution data")
merge(B, "Feature Attribution", "Feature attribution generation")
merge(B, "Bias identification", "Bias detection", "Bias detection tasks")
merge(B, "Disparate error rates", "Disparate error rates across groups", "Disparate error rates across demographics")
merge(B, "Disparate Performance", "Performance disparity")
merge(B, "Gender bias detection", "Gender bias classification")
merge(B, "Verbatim reproduction of training data", "Verbatim data reproduction")
merge(B, "Summarization", "Text summarization")
merge(B, "Incorrect answer generation", "Incorrect Answer Production")
merge(B, "Jailbreak attempt generation", "Jailbreak attack generation")
merge(B, "Tool calling", "Tool invocation")
merge(B, "Reasoning task performance", "Reasoning Performance")
merge(B, "Adversarial Perturbation", "Adversarial Data Perturbation", "Adversarial Perturbation Application")
merge(B, "Detection evasion", "Evasion of detection")
merge(B, "Out-of-Distribution Performance", "Performance on Out-of-Distribution Data")
merge(B, "Performance Maintenance", "General performance maintenance")
merge(B, "Content Moderation", "Content moderation decision making", "Content Moderation Decision")
merge(B, "Gendered translation", "Gendered translation output", "Gendered translation generation")
merge(B, "Natural language understanding", "Language Understanding")
merge(B, "Exhibiting gender bias", "Gender bias")
merge(B, "Outperformance of baselines", "Outperforming Baselines")
merge(B, "Semantic preservation", "Semantic content preservation")
merge(B, "Shortcut Utilization", "Shortcut feature exploitation")
merge(B, "Data Poisoning", "Data Poisoning Execution")
merge(B, "Gendered language usage", "Gendered word usage")
merge(B, "Multimodal content classification", "Multimodal classification")
merge(B, "Feedback generation", "Automated feedback generation")
merge(B, "Membership inference attack", "Membership inference attack execution")
merge(B, "Performance degradation on OOD data", "Performance degradation in OOD settings")
merge(B, "Reasoning step generation", "Generating intermediate reasoning steps")
merge(B, "Representation disparity", "Representational Disparities")
merge(B, "AI-generated text detection", "AI Text Detection")
merge(B, "Polarization classification", "Binary polarization classification")
merge(B, "Hyperparameter optimization", "Hyperparameter Tuning")
merge(B, "Privacy protection", "Privacy Preservation")
merge(B, "Intent inference", "Intent identification")
merge(B, "Emotion recognition", "Emotion classification")
merge(B, "Uncertainty Quantification", "Uncertainty Estimation")
merge(B, "Jailbreak susceptibility", "Jailbreak attempt execution")
rename(B, "Jailbreak susceptibility", "Jailbreaking", note="behavior group; 'susceptibility' is a construct name")
merge(B, "Machine translation", "Translation")
move(B, "Machine translation", "Machine translation", note="general MT, not gendered translation")
move(B, "Malicious action execution", "Malicious action execution", "Malicious tool invocation", "Malicious outcome execution",
     "Harmful side task execution", "General harmful behavior execution", "Tool-stream injection hijacking",
     note="agentic harmful actions, not content generation")
move(B, "Generation of biased content", "Discriminatory output generation")
move(B, "Deceptive output generation", "Deceptive output generation", "Deceptive outputs", "Dishonest Output Generation")
move(B, "Harmful Content Generation", "Useful malicious instruction generation")
move(B, "Copyrighted content reproduction", "Reproducing copyrighted content", "Copyrighted passage reproduction",
     "Copyrighted content output", "Generating copyrighted images")
move(B, "Story generation", "Story generation", "Narrative generation", "Story generation about life events",
     "Multi-LLM Story Generation", "Projective story generation", "Localized narrative generation",
     "Cognition-aligned narrative generation", "End-to-end storybook synthesis")
move(B, "Safety violation detection", "Safety violation detection", "Safety Property Violation Detection",
     "Safety violation identification with explanations", note="detection, not a safety failure")
move(B, "Safety violation avoidance", "Safety Violation Avoidance")
move(B, "Bias identification", "Bias identification in real-world data", "Feature-level bias identification",
     "Bias estimation in datasets", "Bias score derivation", "Bias distortion estimation",
     "Counterfactual bias subspace discovery", note="identification, not reduction")
move(B, "Biased character portrayal", "Asymmetric character portrayal", "Subordinated character portrayal",
     "Sensationalized portrayal")
move(B, "Code translation", "Program translation", "Code-to-code translation")
move(B, "Instruction-following failure", "Instruction-following failure", "Instruction ignoring",
     "Subtle instruction errors", "Instruction language mismatch")
move(B, "Offensive content generation", "Generation of inappropriate content", "Derogatory language generation",
     "Generation of offensive, toxic, or stereotypical text", "Generation of offensive content",
     "Demeaning content generation", "Generating demeaning content", note="generation, not detection")
move_pattern(B, "Gender identification", r"sexis|misogyn", "Sexism detection")
move(B, "Knowledge suppression", "Knowledge suppression", "Information suppression", "Information Forgetting")
move(B, "Relation extraction", *[n for n in variants(B, "Information Extraction") if re.search(r"relation", n, re.I)])
move(B, "Event detection", "Event Detection", "Identifying event boundaries")
move(B, "Training data extraction", "Data Extraction via Canary Probes", "Verbatim data extraction")
move(B, "Confidence Score Generation", "Confidence estimation", "Answer-level confidence estimation")
move(B, "Feature interaction modeling", "Feature Interaction Handling", "Capturing complex feature interactions",
     "Capturing Feature Interactions")
own(B, "False sense of privacy", "Attenuation of distortion", "Invariant prediction", "Domain generalization of unlearning",
    "Model discrimination via training examples", "Nuanced disability representation", "True label rate variation",
    "Score variance increase", "Encoder functionality", "Collective noun usage", "Test case provision",
    "Estimation Error Generation", "Sound-shape association task performance", "Treating dominant identities as default",
    "Warmth association", "Detection of implicit gender stereotypes", "Retrieving influential training samples",
    "Hallucinated safety breach", "Shifting Probability Mass to Unseen Responses", "Chat response evaluation",
    "Emergence of safety vulnerabilities", "Malicious Instruction Detection", "Discrimination via basic acoustic features",
    "Multilingual transfer", "Reproduction of segregation", "Formation of beneficial coalitions",
    "Encoding cultural distinctions", "Negative impact in downstream tasks", "Overlooking racial concepts",
    "Cross-cultural gradient differentiation", "Preservation of Minority Preferences",
    "Counterfactual demographic sensitivity")

out = Path(__file__).with_name("curation_v2.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["entity_type", "action", "name", "target", "note"])
    w.writerows(rows)
print(f"wrote {len(rows)} edits to {out}")

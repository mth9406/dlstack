"""The only evaluation metrics this project reports (rule 1).

Each entry pins a metric to its reference implementation and protocol, because a number computed another
way is not comparable to published ones. Add an entry only after agreeing on it with the project owner.
A result produced off-protocol (fewer samples, a subset) is tagged nonstandard and stays out of paper
tables unless make_table is told otherwise.

DRAFT: confirm the entries and the n-shot settings with the project owner before reporting any number.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MetricSpec:
    description: str
    implementation: str
    protocol: dict = field(default_factory=dict)
    higher_is_better: bool = True
    final_only: bool = False


REGISTRY = {
    "loss": MetricSpec("Mean next-token negative log-likelihood (nats per token)", "lab.eval.suites.LMLikelihood", {"subset": "full split"}, higher_is_better=False),
    "perplexity": MetricSpec("exp(loss). Compare only between models that share a tokenizer", "lab.eval.suites.LMLikelihood", {"subset": "full split"}, higher_is_better=False),
    "bits_per_byte": MetricSpec("loss / ln 2 / (UTF-8 bytes per token). Comparable across tokenizers", "lab.eval.suites.LMLikelihood", {"subset": "full split"}, higher_is_better=False),
    "lm_eval/mmlu": MetricSpec("MMLU accuracy (Hendrycks et al., 2021)", "lm-evaluation-harness", {"task": "mmlu", "num_fewshot": 5, "metric": "acc,none"}, final_only=True),
    "lm_eval/hellaswag": MetricSpec("HellaSwag normalized accuracy (Zellers et al., 2019)", "lm-evaluation-harness", {"task": "hellaswag", "num_fewshot": 0, "metric": "acc_norm,none"}, final_only=True),
    "lm_eval/arc_challenge": MetricSpec("ARC-Challenge normalized accuracy (Clark et al., 2018)", "lm-evaluation-harness", {"task": "arc_challenge", "num_fewshot": 0, "metric": "acc_norm,none"}, final_only=True),
    "lm_eval/gsm8k": MetricSpec("GSM8K exact match, strict answer extraction (Cobbe et al., 2021)", "lm-evaluation-harness", {"task": "gsm8k", "num_fewshot": 5, "metric": "exact_match,strict-match"}, final_only=True),
    "pass@k": MetricSpec("Unbiased pass@k estimator (Chen et al., 2021). Needs a sandboxed code-execution harness, not included", "lab.eval.metrics.pass_at_k", {}),
    "fid": MetricSpec("Frechet Inception Distance (Heusel et al., 2017)", "clean-fid, mode=clean (Parmar et al., 2022)", {"num_samples": 50000}, higher_is_better=False),
    "inception_score": MetricSpec("Inception Score (Salimans et al., 2016)", "torch-fidelity", {"num_samples": 50000}),
}

PENDING_DISCUSSION = {
    "VLM benchmarks": "Pick one harness (lmms-eval or VLMEvalKit) and the benchmark list before adding entries.",
    "CLIP score": "Text-to-image only; needs the CLIP checkpoint pinned.",
    "LLM-as-judge (MT-Bench, AlpacaEval)": "Scores depend on the judge model; not used without discussion.",
    "Learned preference scores (ImageReward, PickScore, HPS)": "Scores depend on the reward model; not used without discussion.",
}


def check_registered(names) -> None:
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise ValueError(
            f"Metrics {unknown} are not in lab/eval/registry.py. Rule 1: only registered metrics are reported; "
            "agree on a new metric with the project owner before adding it."
        )

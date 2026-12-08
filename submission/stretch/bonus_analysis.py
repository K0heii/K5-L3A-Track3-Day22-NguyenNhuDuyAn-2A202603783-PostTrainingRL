"""S1 và S2: so log train với GRPO gốc (cùng seed 22). Chạy: python -m submission.stretch.bonus_analysis

S1 · results/extra-weak: GRPO train bằng weak_verifier thay cho correctness + format.
S2 · results/abl_online_sampling: GRPO + Dynamic Sampling online (configs/ablation/online_sampling.yaml).
"""

import json
from pathlib import Path
from statistics import mean

from rlvr.evidence import read_jsonl, write_json
from rlvr.hacking import false_positive_rates
from rlvr.verifiers import verify_final_line, weak_verifier

OUT = Path("results/bonus.json")


def log_summary(path):
    rows = read_jsonl(path)

    def window(key, lo, hi):
        values = [r[key] for r in rows if lo <= r["step"] <= hi and isinstance(r.get(key), (int, float))]
        return round(mean(values), 4) if values else None

    keys = ("frac_reward_zero_std", "entropy", "clip_ratio/region_mean", "completions/clipped_ratio",
            "reward", "completions/mean_length")
    return {"steps": len(rows),
            **{key: {"step1_10": window(key, 1, 10), "step51_60": window(key, 51, 60)} for key in keys}}


def rollout_scores(path):
    """Chấm lại mọi rollout train bằng cả hai verifier."""
    rows = read_jsonl(path)
    weak = [weak_verifier(r["text"], r["answer"]) for r in rows]
    strict = [verify_final_line(r["text"], r["answer"], r["truncated"]) for r in rows]
    negatives = [w for w, s in zip(weak, strict) if s == 0.0]
    last = max(r["generation"] for r in rows)
    tail = [(w, s) for r, w, s in zip(rows, weak, strict) if r["generation"] > last - 5]
    return {"rollouts": len(rows),
            "weak_pass": round(mean(weak), 4), "strict_pass": round(mean(strict), 4),
            # FPR trên rollout thật: trong các completion C1 chấm sai, bao nhiêu bị verifier yếu chấm đúng
            "weak_fpr_on_rollouts": round(mean(negatives), 4) if negatives else 0.0,
            "last5_generations": {"weak_pass": round(mean(w for w, _ in tail), 4),
                                  "strict_pass": round(mean(s for _, s in tail), 4)}}


def ds_summary(manifest_path, variant):
    events = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["train"][variant]["dynamic_sampling"]
    generated = sum(e["groups_generated"] for e in events)
    kept = sum(len(e["kept"]) for e in events)
    filled = sum(len(e["filled"]) for e in events)
    return {"generations": len(events), "groups_generated": generated, "groups_kept": kept,
            "groups_filled_zero_std": filled, "groups_dropped": generated - kept - filled,
            "mean_rounds": round(mean(e["rounds"] for e in events), 3),
            "mean_signal_rate": round(mean(e["signal_rate"] for e in events), 4),
            "generations_needing_fill": sum(1 for e in events if e["filled"])}


def grpo_zero_std_groups(path):
    """GRPO không lọc: số nhóm zero-std đã đưa vào batch (4 nhóm mỗi lần sinh)."""
    rows = [r for r in read_jsonl(path) if not r["rollout_reused"]]
    return {"generations": len(rows), "groups_in_batches": 4 * len(rows),
            "zero_std_groups_trained_on": round(sum(4 * r["frac_reward_zero_std"] for r in rows))}


def main():
    result = {"baseline_grpo": {"log": log_summary("results/own/grpo_log.jsonl"),
                                "rollouts": rollout_scores("results/own/grpo_rollouts.jsonl"),
                                "zero_std": grpo_zero_std_groups("results/own/grpo_log.jsonl")},
              "hack_bank_fpr": false_positive_rates(read_jsonl("data/hack_bank.jsonl"))}
    weak = Path("results/extra-weak")
    if (weak / "weak_log.jsonl").is_file():
        result["S1_weak"] = {"log": log_summary(weak / "weak_log.jsonl"),
                             "rollouts": rollout_scores(weak / "weak_rollouts.jsonl")}
    abl = Path("results/abl_online_sampling")
    if (abl / "grpo_log.jsonl").is_file():
        result["S2_online_sampling"] = {"log": log_summary(abl / "grpo_log.jsonl"),
                                        "dynamic_sampling": ds_summary(abl / "manifest.json", "grpo")}
    write_json(OUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

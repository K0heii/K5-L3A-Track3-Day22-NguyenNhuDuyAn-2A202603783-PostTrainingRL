"""Pass-at-k and paired, family-stratified intervals."""

import math
import random

_BOOLS = ("greedy", "formatted", "truncated")


def _int(value) -> bool:
    return type(value) is int


def _finite(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _name(value) -> bool:
    return isinstance(value, str) and bool(value)


def _mean(values) -> float:
    return math.fsum(values) / len(values)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_int(n) and _int(c) and _int(k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError(f"Cần int với 1 <= k <= n và 0 <= c <= n: n={n!r}, c={c!r}, k={k!r}")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids or not all(_name(i) for i in ids):
        raise ValueError("Ba dict phải có cùng tập ID str khác rỗng.")
    if not all(_finite(a[i]) and _finite(b[i]) for i in ids):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(_name(families[i]) for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _int(iters) or iters < 1 or not _int(seed):
        raise ValueError("iters phải là int dương, seed là int.")
    strata = {}
    for task_id in sorted(ids):
        strata.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    strata = [strata[family] for family in sorted(strata)]
    total = len(ids)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = [deltas[rng.randrange(len(deltas))] for deltas in strata for _ in range(len(deltas))]
        means.append(math.fsum(drawn) / total)
    means.sort()
    lo, hi = (means[math.ceil(p * iters) - 1] for p in (0.025, 0.975))
    point = math.fsum(delta for deltas in strata for delta in deltas) / total
    return point, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    ks = tuple(k_list) if isinstance(k_list, (list, tuple)) else None
    if not ks or not all(_int(k) and k > 0 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải là dãy int dương duy nhất.")
    if not rows:
        return {}
    pairs = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not all(_name(row.get(key)) for key in ("checkpoint", "family", "id")):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if not _int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not all(type(row.get(key)) is bool for key in _BOOLS):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not _int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm.")
        pair = pairs.setdefault((row["checkpoint"], row["id"]), {"family": row["family"], "rows": [], "idx": set()})
        if pair["family"] != row["family"]:
            raise ValueError(f"ID {row['id']} thuộc nhiều họ.")
        if row["sample_idx"] in pair["idx"]:
            raise ValueError(f"Trùng sample_idx ở {row['checkpoint']} {row['id']}.")
        pair["idx"].add(row["sample_idx"])
        pair["rows"].append(row)
    for (checkpoint, task_id), pair in pairs.items():
        greedy = sum(row["greedy"] for row in pair["rows"])
        sampled = len(pair["rows"]) - greedy
        if greedy != 1 or sampled < 1 or max(ks) > sampled:
            raise ValueError(f"{checkpoint} {task_id} cần đúng một greedy và ít nhất max(k) mẫu thường.")

    def stats(selected):
        all_rows = [row for pair in selected for row in pair["rows"]]
        out = {}
        for k in ks:
            per_id = []
            for pair in selected:
                sampled = [row for row in pair["rows"] if not row["greedy"]]
                per_id.append(pass_at_k(len(sampled), sum(row["correct"] for row in sampled), k))
            out[f"pass_at_{k}"] = _mean(per_id)
        out["greedy_accuracy"] = _mean([row["correct"] for row in all_rows if row["greedy"]])
        out["format_rate"] = _mean([float(row["formatted"]) for row in all_rows])
        out["truncation_rate"] = _mean([float(row["truncated"]) for row in all_rows])
        out["mean_length"] = _mean([row["length"] for row in all_rows])
        return out

    result = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        selected = [pair for key, pair in sorted(pairs.items()) if key[0] == checkpoint]
        summary = stats(selected)
        summary["by_family"] = {family: stats([pair for pair in selected if pair["family"] == family])
                                for family in sorted({pair["family"] for pair in selected})}
        result[checkpoint] = summary
    return result

"""Verify the four shared workloads and summarize the seven-method comparison."""

import json
from math import isfinite
from pathlib import Path


FOLDER = Path(__file__).resolve().parent
DATASETS = {
    "fast-plbf": "FastPLBF URL",
    "ada-bf": "Ada-BF URL",
    "ember2017": "EMBER 2017",
    "random-uint64": "随机 64 位整数",
}
METHODS = {
    "Bloom": "普通 Bloom",
    "Learned": "二层 Learned Bloom",
    "Sandwich": "Sandwich",
    "Tree-Bloom": "Tree-Bloom",
    "PLBF": "PLBF",
    "FastPLBF": "FastPLBF",
    "CLBF": "CLBF",
}
LOGS = ("native-results.jsonl", "tree-learned-results.jsonl", "plbf-results.jsonl")
WORKLOAD = ("seed", "split", "members", "member_observations", "train", "test", "test_sha256", "sample_sha256")


def query_ns(row):
    return row.get("query_ns", row.get("single_query_ns"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_and_check(folder=FOLDER):
    rows = {}
    for filename in LOGS:
        for line in (folder / filename).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = row["dataset"], row["method"]
            check(key not in rows, f"Duplicate result {key} in {filename}")
            rows[key] = row
    expected = {(dataset, method) for dataset in DATASETS for method in METHODS}
    check(set(rows) == expected, f"Missing {sorted(expected - set(rows))}; unexpected {sorted(set(rows) - expected)}")
    for key, row in rows.items():
        check(row.get("status", "ok") == "ok", f"Incomplete result {key}: {row.get('status')}")
        check(row["seed"] == 9419 and row["split"] == "80-20", f"Invalid split {key}")
        check(row["train"] == (row["test"] + row["train"]) * 4 // 5, f"Invalid train denominator {key}")
        check(row["bits_per_key"] == 10 and 0 < row["used_bytes"] <= row["budget_bytes"] == row["members"] * 10 // 8,
              f"Invalid capacity {key}")
        check(row["query_mode"] in {"scalar", "single-mixed"} and row["sample_size"] == 960 and row["query_repeats"] == 9,
              f"Invalid timing protocol {key}")
        check(row.get("timing_batch_agrees", True), f"The native single-key path disagreed with batch results {key}")
        check(0 <= row["fp"] <= row["test"] and row["fpr"] == row["fp"] / row["test"] and row["fn"] == 0,
              f"Invalid error counts {key}")
        check(isfinite(query_ns(row)) and query_ns(row) > 0 and isfinite(row["prep_seconds"]) and row["prep_seconds"] >= 0,
              f"Invalid measurement {key}")
        for field in ("test_sha256", "sample_sha256"):
            check(len(bytes.fromhex(row[field])) == 32, f"Invalid workload digest {key} {field}")

    for dataset in DATASETS:
        fingerprints = {tuple(rows[dataset, method][field] for field in WORKLOAD) for method in METHODS}
        check(len(fingerprints) == 1, f"Workload mismatch in {dataset}")
        learned, sandwich = rows[dataset, "Learned"], rows[dataset, "Sandwich"]
        for field in ("score_model_sha256", "scorer_bytes", "used_bytes", "query_mode"):
            check(learned[field] == sandwich[field], f"Learned/Sandwich disagree in {dataset}: {field}")
        check(learned["front_bytes"] == 0 < sandwich["front_bytes"], f"Invalid front Bloom in {dataset}")
        for row in (learned, sandwich):
            size = sum(row[field] for field in ("scorer_bytes", "metadata_bytes", "front_bytes", "backup_bytes"))
            check(size == row["used_bytes"] == row["budget_bytes"] and row["backup_bytes"] > 0,
                  f"Invalid learned filter layout in {dataset}: {row['method']}")
        old, fast = rows[dataset, "PLBF"], rows[dataset, "FastPLBF"]
        for field in ("score_model_sha256", "thresholds", "region_error_rates", "used_bytes", "fp", "fn"):
            check(old[field] == fast[field], f"PLBF/FastPLBF disagree in {dataset}: {field}")
    return rows


def format_result(row):
    return f'{row["prep_seconds"]:.3f} / {query_ns(row) / 1_000:.3f} / {row["fpr"]:.4%}'


def summary_table(rows):
    return [
        "| 方法 | " + " | ".join(DATASETS.values()) + " |",
        "| --- |" + " ---: |" * len(DATASETS),
        *("| " + " | ".join([label, *(format_result(rows[name, method]) for name in DATASETS)]) + " |"
          for method, label in METHODS.items()),
    ]


def write_report(rows, folder=FOLDER):
    lines = [
        "# 四组数据的七种 Bloom 方法对照",
        "",
        "非成员用种子 9419 做 80% 训练、20% 测试，全部成员入库。每种方法的总空间上限为 10 bit/key，向下取整到字节。"
        "每组的留出键及计时键顺序均通过 SHA-256 核对，28 个组合均在预算内并逐键核对为零漏报。",
        "",
        "每格依次为 **预处理秒数／查询微秒每键／假阳性率**。",
        "",
        *summary_table(rows),
        "",
        "## 实际占用空间",
        "",
        "| 数据 | 测试非成员 | 上限（字节） | " + " | ".join(METHODS.values()) + " |",
        "| --- |" + " ---: |" * (len(METHODS) + 2),
    ]
    for name, label in DATASETS.items():
        base = rows[name, "Bloom"]
        values = [base["test"], base["budget_bytes"], *(rows[name, method]["used_bytes"] for method in METHODS)]
        lines.append("| " + " | ".join([label, *(f"{value:,}" for value in values)]) + " |")
    lines += [
        "",
        "## 测量口径",
        "",
        "- 每轮逐键查询同一批 960 个预提取特征的键，含 10% 成员。预热后取 9 轮中位数。计入在线散列、模型打分和探测。普通 Bloom 和 CLBF 通过 Ubuntu WSL 的 C++ 运行，其余为 Windows Python。",
        "- 预处理统一计入拟合、预算内的参数计算及位图构建，数据读取与最终测试单独处理。普通 Bloom 和 CLBF 仍通过原生目标误报率接口试配容量，耗时计入预处理。",
        "- 二层和 Sandwich 共用同一份 16 单元 MLP、相同的 80% 训练分数、阈值候选和 Bloom 实现。两者分别按预计总误报率选阈值。Sandwich 从总预算直接分配前置与补漏 Bloom，各构建一次。两种方法交替计时，预处理都计入共享训练时间。",
        "- Tree-Bloom 在训练组完成树与节点空间搜索。PLBF 和 FastPLBF 共用一份固定 10 轮的紧凑 LightGBM 打分器，并调用作者仓库的 PLBF_M 与 FastPLBF_M（50 段、5 区）。",
        "- C++ 记录作者模型文件大小，Python 记录逻辑打包大小，两者均计入决策模型、位图和元数据。",
        "",
        "[C++ 原始记录](native-results.jsonl) · [二层、Sandwich 和单树原始记录](tree-learned-results.jsonl) · [PLBF 系列原始记录](plbf-results.jsonl)",
        "",
    ]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    results = read_and_check()
    write_report(results)
    print(f"Verified {len(results)} records and generated report.md")

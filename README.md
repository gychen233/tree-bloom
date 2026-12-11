# Tree-Bloom 实验

完成下方首次准备后，在项目根目录运行。

```powershell
.\.venv\Scripts\python.exe -B benchmark_results/seven-10b-80-20-9419/run_all.py
```

结果和 `report.md` 写入 `benchmark_results/rerun-*`。

## 首次准备

使用 Windows x64、Python 3.13 和名为 `Ubuntu` 的 WSL 发行版，实验环境为 Ubuntu 24.04。首次安装 WSL 可在管理员 PowerShell 运行 `wsl --install -d Ubuntu`，重启后打开 Ubuntu 完成初始化。[WSL 安装文档](https://learn.microsoft.com/zh-cn/windows/wsl/install)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
wsl -d Ubuntu --exec sudo apt-get update
wsl -d Ubuntu --exec sudo apt-get install -y build-essential cmake git libeigen3-dev
wsl -d Ubuntu --exec bash scripts/setup_native.sh
.\.venv\Scripts\python.exe -B datasets/prepare.py
```

构建脚本固定 CLBF、FastPLBF 和 XGBoost 的上游版本，输出到 `.local-clbf/bin`。数据脚本下载三个公开数据集，生成随机整数，并校验五个输入文件的 SHA-256。已有完整数据时可运行 `python -B datasets/prepare.py --check`。

## 实验设置

实验使用四组数据，非成员按 80/20 划分，全部成员入库，总空间上限为 10 bit/key。二层 Learned Bloom 和 Sandwich 共用同一个 MLP，分别在相同训练分数上选择阈值。Sandwich 从总预算直接分配前置和补漏 Bloom 的空间，各构建一次。

[演示文稿 PPTX](learned_bloom_filter.pptx) · [演示文稿 PDF](learned_bloom_filter.pdf) · [原始实验报告](benchmark_results/seven-10b-80-20-9419/report.md) · [数据来源和校验值](datasets/README.md)

[假阳性率](benchmark_results/seven-10b-80-20-9419/charts/six-false-positive-rate.png) · [单键查询时间](benchmark_results/seven-10b-80-20-9419/charts/six-query-time.png) · [预处理时间](benchmark_results/seven-10b-80-20-9419/charts/six-preprocessing.png)

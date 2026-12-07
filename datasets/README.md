# Bloom Filter 基准数据

在项目根目录运行 `python -B datasets/prepare.py` 获取数据。若需使用已下载的 Kaggle ZIP，加上 `--kaggle-zip PATH`。已有完整数据时，可用 `--check` 只校验文件。

| 数据 | 路径 | 来源与说明 |
|---|---|---|
| 随机 64 位整数 | `random_uint64/keys.txt`、`random_uint64/nonkeys.txt` | 本地生成。两组各 1,000,000 个不重复的整数，组间没有交集。每行一个十进制无符号整数。生成方式为 Python `random.Random(42).getrandbits(64)`，先生成成员，再继续生成非成员，跳过已经出现的键。 |
| Ada-BF URL | `ada_bf_urls/URL_data_features_all.csv` | 下载自 [Malchiodi 等人的实验仓库](https://github.com/RaimondiD/LBF_ADABF_experiment/blob/master/Datasets/URL_data_features_all.csv?plain=1)。`data` 是 URL，`label` 的 `1` 表示恶意，`-1` 表示良性。原始 CSV 有 485,741 条记录，其中 80,002 条恶意、405,739 条良性，一条恶意 URL 重复且标签一致。 |
| EMBER 2017 | `ember2017/ember_dataset.tar.bz2` | [Elastic EMBER 2017](https://github.com/elastic/ember#download) 的第一版特征归档，已通过官方 SHA-256 校验。包内是 `ember/` 下的 JSONL 静态特征文件。`sha256` 可用于成员查询，`label` 的 `1` 表示恶意，`0` 表示良性，`-1` 表示未标注。 |
| Fast PLBF URL | `fast_plbf_urls/malicious_phish.csv` | [Fast PLBF 论文](https://papers.neurips.cc/paper_files/paper/2023/file/7b2e844c52349134268e819a9b56b9e8-Paper-Conference.pdf#page=7) 引用的 [Kaggle Malicious URLs Dataset](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset)。字段为 `url` 和 `type`。下载版有 651,191 条记录，含 428,103 条 `benign` 和 223,088 条恶意记录，后者分为 `defacement`、`malware` 和 `phishing`。良性记录比论文报告少 15 条。实测有 641,119 个不同的 URL，其中 6 个 URL 对应多个原始标签。 |

## SHA-256

| 文件 | SHA-256 |
|---|---|
| `random_uint64/keys.txt` | `5d4abfcc48ef53217f3341f3f51ce2279b330511437806444e51ed306907f4ce` |
| `random_uint64/nonkeys.txt` | `a1b271ac4bc1e08d9dba5e7ed1b73048015f62e24c0bc4be5282d292a9299ce3` |
| `ada_bf_urls/URL_data_features_all.csv` | `50f253fdfabaa8f4cbe97327e6406b625380a348b7386b1e79ced0cb71a7b57a` |
| `ember2017/ember_dataset.tar.bz2` | `a5603de2f34f02ab6e21df7a0f97ec4ac84ddc65caee33fb610093dd6f9e1df9`（上游公布值） |
| `fast_plbf_urls/malicious_phish.csv` | `d83ce942075dd63ed4d11560cfdcd9d512caa3d680e292f22cab484e8f074d01` |

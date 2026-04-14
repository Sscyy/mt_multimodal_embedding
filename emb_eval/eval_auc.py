import json
import os
import re
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

_SEQ_PATTERN = re.compile(r'^([A-Z_]+)-(-?)(\d+)$')


# ============================================================
# 配置区：所有参数在此处修改
# ============================================================
class Args:
    emb_path   = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/retrieval_data/hitrate/click_emb/*.parquet"  # embedding parquet glob 路径
    data_path  = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/retrieval_data/hitrate/click_raw_data/part*"  # data parquet 目录路径
    seq_col    = "click_seq"                       # 历史序列字段名，click 用 click_seq，order 用 order_seq
    batch_size = 1000                              # 每批处理的样本数
# ============================================================


def parse_args():
    return Args()


def parse_seq(seq_str):
    """
    解析 'DTYPE-iid,DTYPE-iid,...' 格式的序列字符串。
    正则与 PySpark 采集脚本保持一致: ^([A-Z_]+)-(-?)(\d+)$
    支持 POI_WAIMAI-123456 和 POI_WAIMAI--123456 两种格式。
    返回 [(dtype, iid), ...] 列表。
    """
    if not seq_str or not isinstance(seq_str, str):
        return []
    result = []
    for item in seq_str.split(","):
        item = item.strip()
        if not item:
            continue
        m = _SEQ_PATTERN.match(item)
        if m:
            result.append((m.group(1), m.group(3)))  # (dtype, iid数字)
    return result


def load_emb_dict(emb_glob):
    """
    读取推理输出的所有分片 parquet，构建
    {(feed_dtype, item_id): np.ndarray(float32, L2归一化)} 字典。
    """
    files = sorted(glob.glob(emb_glob))
    assert files, f"未找到 embedding 文件: {emb_glob}"
    print(f"[INFO] 共找到 {len(files)} 个 embedding 分片文件")

    emb_dict = {}
    for f in tqdm(files, desc="加载 embedding"):
        df = pd.read_parquet(f, columns=["item_id", "feed_dtype", "text_embedding"])
        for _, row in df.iterrows():
            key = (row["feed_dtype"], str(row["item_id"]))
            emb = np.array(row["text_embedding"], dtype=np.float32)
            # L2 归一化
            norm = np.linalg.norm(emb)
            if norm > 1e-9:
                emb = emb / norm
            emb_dict[key] = emb

    print(f"[INFO] embedding 字典大小: {len(emb_dict)}")
    return emb_dict


def get_query_embedding(seq_str, emb_dict):
    """
    从序列字符串解析历史 item，查表 mean pooling + L2 归一化。
    返回 np.ndarray 或 None（序列为空/全部缺失时）。
    """
    items = parse_seq(seq_str)
    embs = [emb_dict[k] for k in items if k in emb_dict]
    if not embs:
        return None
    mean_emb = np.mean(embs, axis=0).astype(np.float32)
    norm = np.linalg.norm(mean_emb)
    if norm < 1e-9:
        return None
    return mean_emb / norm


def main():
    args = parse_args()

    # --------------------------------------------------------
    # Step 1: 加载 embedding 字典
    # --------------------------------------------------------
    emb_dict = load_emb_dict(args.emb_path)

    # --------------------------------------------------------
    # Step 2: 读取 data parquet
    # --------------------------------------------------------
    print(f"[INFO] 读取 data: {args.data_path}")
    df = pd.read_parquet(args.data_path)
    print(f"[INFO] 样本总数: {len(df)}")

    required_cols = {"iid", "dtype", "label", args.seq_col}
    missing = required_cols - set(df.columns)
    assert not missing, f"data parquet 缺少字段: {missing}"

    df["iid"]        = df["iid"].astype(str)
    df["dtype"]      = df["dtype"].astype(str)
    df["label"]      = df["label"].astype(int)
    df[args.seq_col] = df[args.seq_col].fillna("").astype(str)

    # --------------------------------------------------------
    # Step 3: 逐批计算 score
    # --------------------------------------------------------
    all_scores = []
    all_labels = []
    skipped    = 0

    for start in tqdm(range(0, len(df), args.batch_size), desc="计算 AUC scores"):
        batch = df.iloc[start: start + args.batch_size]

        for _, row in batch.iterrows():
            iid_key = (row["dtype"], row["iid"])
            iid_emb = emb_dict.get(iid_key)
            if iid_emb is None:
                skipped += 1
                continue

            q_emb = get_query_embedding(row[args.seq_col], emb_dict)
            if q_emb is None:
                skipped += 1
                continue

            # 余弦相似度（均已 L2 归一化，点积 = 余弦）
            score = float(np.dot(q_emb, iid_emb))
            binary_label = 1 if row["label"] > 0 else 0

            all_scores.append(score)
            all_labels.append(binary_label)

    print(f"\n[INFO] 跳过样本数（序列为空或iid/seq无embedding）: {skipped}")
    print(f"[INFO] 有效样本数: {len(all_scores)}")

    if not all_scores:
        print("[ERROR] 没有有效样本，无法计算 AUC")
        return

    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)

    n_pos = int(all_labels.sum())
    n_neg = int((all_labels == 0).sum())
    print(f"[INFO] 正样本数: {n_pos}, 负样本数: {n_neg}")

    if n_pos == 0 or n_neg == 0:
        print("[ERROR] 正样本或负样本为空，无法计算 AUC")
        return

    # --------------------------------------------------------
    # Step 4: 计算整体 AUC
    # --------------------------------------------------------
    auc = roc_auc_score(all_labels, all_scores)

    # --------------------------------------------------------
    # Step 4: 计算整体 AUC & 写入 JSON
    # --------------------------------------------------------
    auc = roc_auc_score(all_labels, all_scores)

    result = {
        "metric": "auc",
        "seq_col": args.seq_col,
        "global": {
            "total": len(all_scores),
            "skipped": skipped,
            "auc": round(auc, 4),
            "pos_count": n_pos,
            "neg_count": n_neg,
        },
    }

    print("\n" + "=" * 40)
    print(f"【整体 AUC】= {auc:.4f}")
    print(f"  正样本数: {n_pos}")
    print(f"  负样本数: {n_neg}")
    print(f"  有效总数: {len(all_scores)}")
    print("=" * 40)

    # 写入 JSON（与脚本同级目录）
    output_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result.json")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] 结果已写入: {output_json}")


if __name__ == "__main__":
    main()

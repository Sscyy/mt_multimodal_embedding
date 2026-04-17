import json
import os
import re
import glob
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from collections import defaultdict
from sklearn.metrics import roc_auc_score

_SEQ_PATTERN = re.compile(r'^([A-Z_]+)-(-?)(\d+)$')


# ============================================================
# 配置区：所有参数在此处修改
# ============================================================
class Args:
    emb_path   = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/retrieval_data/all_items_emb_qwen3embedding"  # embedding parquet glob 路径
    data_path  = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/retrieval_data/auc/order_raw_data"  # data parquet 目录路径
    seq_col    = "order_seq"                       # 历史序列字段名，click 用 click_seq，order 用 order_seq
    batch_size = 1000                              # 每批处理的样本数
    # emb_cache  = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/retrieval_data/all_items_emb_cache" 
    emb_cache  = None                               # embedding 缓存目录（与 hitrate 一致）
    output_path = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/retrieval_data/results/auc_order_qwen3embedding_result.json"  # 结果 JSON 输出路径
# ============================================================


def parse_args():
    return Args()


def parse_seq(seq_str):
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


def load_emb_dict(emb_path, cache_dir=None):
    cache_matrix = None
    cache_keys   = None
    if cache_dir:
        cache_matrix = os.path.join(cache_dir, "emb_matrix.npy")
        cache_keys   = os.path.join(cache_dir, "emb_keys.json")

    # ---- 尝试从缓存加载 ----
    if cache_dir and os.path.exists(cache_matrix) and os.path.exists(cache_keys):
        print(f"[INFO] 从缓存加载 embedding: {cache_dir}")
        matrix = np.load(cache_matrix, mmap_mode='r')   # mmap，节省内存
        with open(cache_keys, "r", encoding="utf-8") as f:
            keys = json.load(f)  # list of [feed_dtype, item_id]
        emb_dict = {(k[0], k[1]): matrix[i] for i, k in enumerate(tqdm(keys, desc="还原字典"))}
        print(f"[INFO] embedding 字典大小: {len(emb_dict)}")
        return emb_dict

    # ---- 从 parquet 构建 ----
    df = pd.read_parquet(emb_path, columns=["item_id", "feed_dtype", "text_embedding"])

    emb_dict = {}
    for _, row in tqdm(df.iterrows(), total=len(df), desc="加载 embedding"):
        key = (row["feed_dtype"], str(row["item_id"]))
        emb = np.array(row["text_embedding"], dtype=np.float32)
        norm = np.linalg.norm(emb)
        if norm > 1e-9:
            emb = emb / norm
        emb_dict[key] = emb

    print(f"[INFO] embedding 字典大小: {len(emb_dict)}")

    # ---- 写缓存 ----
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        keys_list  = [[k[0], k[1]] for k in emb_dict]
        matrix_arr = np.stack([emb_dict[k] for k in emb_dict], axis=0)
        np.save(cache_matrix, matrix_arr)
        with open(cache_keys, "w", encoding="utf-8") as f:
            json.dump(keys_list, f, ensure_ascii=False)
        print(f"[INFO] 缓存已写入: {cache_dir}")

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
    # Step 1: 加载 embedding 字典（支持缓存）
    # --------------------------------------------------------
    emb_dict = load_emb_dict(args.emb_path, cache_dir=args.emb_cache)

    # --------------------------------------------------------
    # Step 2: 读取 data parquet
    # --------------------------------------------------------
    df = pd.read_parquet(args.data_path)

    required_cols = {"iid", "dtype", "label", args.seq_col}
    missing = required_cols - set(df.columns)
    assert not missing, f"data parquet 缺少字段: {missing}"

    df["iid"]        = df["iid"].astype(str)
    df["dtype"]      = df["dtype"].astype(str)
    df["label"]      = df["label"].astype(int)
    df[args.seq_col] = df[args.seq_col].fillna("").astype(str)

    # --------------------------------------------------------
    # Step 3: 逐批计算 score（GPU 加速）
    # --------------------------------------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] 使用设备: {device}")

    all_scores = []
    all_labels = []
    all_dtypes = []   # 用于按 dtype 分组统计
    skipped    = 0

    for start in tqdm(range(0, len(df), args.batch_size), desc="计算 AUC scores"):
        batch = df.iloc[start: start + args.batch_size]

        batch_iid_embs = []
        batch_q_embs   = []
        batch_labels   = []
        batch_dtypes   = []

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

            batch_iid_embs.append(iid_emb)
            batch_q_embs.append(q_emb)
            binary_label = 1 if row["label"] > 0 else 0
            batch_labels.append(binary_label)
            batch_dtypes.append(row["dtype"])

        if not batch_q_embs:
            continue

        # GPU 加速：批量点积计算余弦相似度
        Q_gpu = torch.tensor(np.stack(batch_q_embs, axis=0), dtype=torch.float32, device=device)
        I_gpu = torch.tensor(np.stack(batch_iid_embs, axis=0), dtype=torch.float32, device=device)
        scores_gpu = (Q_gpu * I_gpu).sum(dim=1)  # 逐元素相乘后求和 = 点积（L2归一化后=余弦相似度）
        batch_scores = scores_gpu.cpu().numpy()

        all_scores.extend(batch_scores.tolist())
        all_labels.extend(batch_labels)
        all_dtypes.extend(batch_dtypes)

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
    # Step 5: 按 dtype 分组计算 AUC
    # --------------------------------------------------------
    dtype_scores = defaultdict(list)
    dtype_labels = defaultdict(list)
    for score, label, dt in zip(all_scores, all_labels, all_dtypes):
        dtype_scores[dt].append(score)
        dtype_labels[dt].append(label)

    per_dtype_result = {}
    print("\n【按 dtype 分组 AUC】")
    header = f"{'dtype':<30}{'AUC':>12}{'pos':>10}{'neg':>10}{'count':>10}"
    print(header)
    print("-" * len(header))
    for dt in sorted(dtype_scores.keys()):
        scores_arr = np.array(dtype_scores[dt])
        labels_arr = np.array(dtype_labels[dt])
        pos_cnt = int(labels_arr.sum())
        neg_cnt = int((labels_arr == 0).sum())
        try:
            dt_auc = roc_auc_score(labels_arr, scores_arr)
        except ValueError:
            dt_auc = float('nan')  # 单类别时无法计算
        per_dtype_result[dt] = {
            "auc": round(float(dt_auc), 4) if not np.isnan(dt_auc) else None,
            "pos_count": pos_cnt,
            "neg_count": neg_cnt,
            "total": len(scores_arr),
        }
        auc_str = f"{dt_auc:.4f}" if not np.isnan(dt_auc) else "  N/A  "
        print(f"{dt:<30}{auc_str:>12}{pos_cnt:>10}{neg_cnt:>10}{len(scores_arr):>10}")

    # --------------------------------------------------------
    # Step 6: 输出结果 & 写入 JSON
    # --------------------------------------------------------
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
        "per_dtype": per_dtype_result,
    }

    print("\n" + "=" * 40)
    print(f"【整体 AUC】= {auc:.4f}")
    print(f"  正样本数: {n_pos}")
    print(f"  负样本数: {n_neg}")
    print(f"  有效总数: {len(all_scores)}")
    print("=" * 40)

    # 写入 JSON（使用可配置的 output_path）
    output_json = args.output_path
    os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] 结果已写入: {output_json}")


if __name__ == "__main__":
    main()

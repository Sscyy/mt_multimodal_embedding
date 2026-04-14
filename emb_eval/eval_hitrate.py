import json
import os
import re
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict

_SEQ_PATTERN = re.compile(r'^([A-Z_]+)-(-?)(\d+)$')


# ============================================================
# 配置区：所有参数在此处修改
# ============================================================
class Args:
    emb_path   = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/retrieval_data/hitrate/click_emb/*.parquet"  # embedding parquet glob 路径
    data_path  = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/unified_test_data/retrieval_data/hitrate/click_raw_data/part*"  # data parquet 目录路径
    seq_col    = "click_seq"                       # 历史序列字段名，click 用 click_seq，order 用 order_seq
    topk       = "10,20,50,200"                        # 逗号分隔的 K 值列表
    batch_size = 1000                              # 每批处理的样本数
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


def load_emb_dict(emb_glob):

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
    topk_list = [int(k) for k in args.topk.split(",")]
    print(f"[INFO] 计算 Hitrate@{topk_list}")

    # --------------------------------------------------------
    # Step 1: 加载 embedding 字典
    # --------------------------------------------------------
    emb_dict = load_emb_dict(args.emb_path)

    # --------------------------------------------------------
    # Step 2: 读取 data parquet
    # --------------------------------------------------------

    df = pd.read_parquet(args.data_path)

    required_cols = {"iid", "dtype", args.seq_col}
    missing = required_cols - set(df.columns)
    assert not missing, f"data parquet 缺少字段: {missing}"

    df["iid"]        = df["iid"].astype(str)
    df["dtype"]      = df["dtype"].astype(str)
    df[args.seq_col] = df[args.seq_col].fillna("").astype(str)

    # --------------------------------------------------------
    # Step 3: 构建候选集（data 中所有样本 iid 去重）
    # --------------------------------------------------------
    unique_pairs = df[["dtype", "iid"]].drop_duplicates()
    candidate_keys = [(r["dtype"], r["iid"]) for _, r in unique_pairs.iterrows()]
    # 过滤掉 embedding 缺失的
    candidate_keys = [k for k in candidate_keys if k in emb_dict]
    print(f"[INFO] 候选集大小（有 embedding 的）: {len(candidate_keys)}")
    assert candidate_keys, "候选集为空，请检查 emb_path 和 data_path 的 dtype/iid 是否对齐"

    # 构建候选矩阵（已 L2 归一化）: [num_candidates, hidden_size]
    candidate_matrix = np.stack([emb_dict[k] for k in candidate_keys], axis=0)
    key2idx = {k: i for i, k in enumerate(candidate_keys)}
    max_k = max(topk_list)

    # --------------------------------------------------------
    # Step 4: 逐批计算命中
    # --------------------------------------------------------
    hit_counts   = defaultdict(lambda: defaultdict(int))
    total_counts = defaultdict(int)
    global_hit   = defaultdict(int)
    global_total = 0
    skipped      = 0

    for start in tqdm(range(0, len(df), args.batch_size), desc="计算 Hitrate"):
        batch = df.iloc[start: start + args.batch_size]

        query_embs = []
        valid_rows = []
        for _, row in batch.iterrows():
            iid_key = (row["dtype"], row["iid"])
            if iid_key not in key2idx:
                skipped += 1
                continue
            q_emb = get_query_embedding(row[args.seq_col], emb_dict)
            if q_emb is None:
                skipped += 1
                continue
            query_embs.append(q_emb)
            valid_rows.append(row)

        if not query_embs:
            continue

        # [batch_valid, hidden_size] @ [hidden_size, num_candidates] → [batch_valid, num_candidates]
        Q = np.stack(query_embs, axis=0)
        scores = Q @ candidate_matrix.T  # 余弦相似度（均已 L2 归一化）

        # TopK（argpartition 加速）
        n_cand = candidate_matrix.shape[0]
        if n_cand <= max_k:
            topk_indices_all = np.argsort(-scores, axis=1)
        else:
            part = np.argpartition(-scores, max_k, axis=1)[:, :max_k]
            part_scores = scores[np.arange(len(query_embs))[:, None], part]
            order = np.argsort(-part_scores, axis=1)
            topk_indices_all = part[np.arange(len(query_embs))[:, None], order]

        for i, row in enumerate(valid_rows):
            iid_key   = (row["dtype"], row["iid"])
            iid_idx   = key2idx[iid_key]
            dtype_val = row["dtype"]

            total_counts[dtype_val] += 1
            global_total += 1

            topk_row = topk_indices_all[i]
            for k in topk_list:
                hit = int(iid_idx in topk_row[:k])
                hit_counts[dtype_val][k] += hit
                global_hit[k] += hit

    print(f"\n[INFO] 跳过样本数（序列为空或iid无embedding）: {skipped}")
    print(f"[INFO] 有效样本数: {global_total}\n")

    # --------------------------------------------------------
    # Step 5: 输出结果 & 写入 JSON
    # --------------------------------------------------------
    result = {
        "metric": "hitrate",
        "seq_col": args.seq_col,
        "topk": topk_list,
        "global": {
            "total": int(global_total),
            "skipped": int(skipped),
            "hitrate": {
                f"@{k}": round(global_hit[k] / global_total, 4) if global_total > 0 else 0.0
                for k in topk_list
            },
            "hit_count": {f"@{k}": int(global_hit[k]) for k in topk_list},
        },
        "per_dtype": {},
    }

    print("=" * 60)
    print("【全局 Hitrate】")
    for k in topk_list:
        hr = result["global"]["hitrate"][f"@{k}"]
        print(f"  Hitrate@{k:>3d} = {hr:.4f}  ({global_hit[k]}/{global_total})")

    print("\n【按 dtype 分组 Hitrate】")
    header = f"{'dtype':<30}" + "".join(f"{'HR@'+str(k):>12}" for k in topk_list) + f"{'count':>10}"
    print(header)
    print("-" * len(header))
    for dtype_val in sorted(total_counts.keys()):
        cnt = total_counts[dtype_val]
        dtype_result = {"count": cnt, "hitrate": {}}
        row_str = f"{dtype_val:<30}"
        for k in topk_list:
            hr = hit_counts[dtype_val][k] / cnt if cnt > 0 else 0.0
            dtype_result["hitrate"][f"@{k}"] = round(hr, 4)
            row_str += f"{hr:>12.4f}"
        row_str += f"{cnt:>10}"
        print(row_str)
        result["per_dtype"][dtype_val] = dtype_result
    print("=" * 60)

    # 写入 JSON（与脚本同级目录）
    output_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result.json")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] 结果已写入: {output_json}")


if __name__ == "__main__":
    main()

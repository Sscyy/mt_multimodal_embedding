import numpy as np
import faiss
import os
import glob
import random
import argparse
from tqdm import tqdm
from utils.logger import setup_logger
import json
import torch
import torch.nn.functional as F


def load_embeddings_from_jsonl(cache_dir, max_files=None, mrl_dim=None):

    logger.info(f"加载 embeddings: {cache_dir}")

    # 搜索所有 jsonl 文件
    jsonl_files = sorted(glob.glob(os.path.join(cache_dir, '**', '*.jsonl'), recursive=True))

    if not jsonl_files:
        raise FileNotFoundError(f"未找到任何 jsonl 文件: {cache_dir}")

    if max_files is not None:
        jsonl_files = jsonl_files[:max_files]
        #jsonl_files = random.sample(jsonl_files, min(max_files, len(jsonl_files)))
    else:
        logger.info(f"  共找到 {len(jsonl_files)} 个 jsonl 文件")

    all_samples = []
    all_embeddings = []

    for jsonl_path in tqdm(jsonl_files, desc="读取 jsonl"):
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                emb = record.get('embedding')
                if emb is None:
                    continue

                # MRL 维度切分：embedding = [image_emb | text_emb]，各占一半
                if mrl_dim is not None:
                    total_dim = len(emb)
                    half = total_dim // 2
                    half_mrl = mrl_dim
                    emb = emb[:half_mrl] + emb[half:half + half_mrl]

                # L2 归一化
                emb = F.normalize(torch.tensor(emb, dtype=torch.float32), dim=0).tolist()

                all_embeddings.append(emb)
                all_samples.append({
                    'item_id':    record.get('item_id'),
                    'feed_dtype': record.get('feed_dtype'),
                    'text':       record.get('text', 'N/A'),
                    'image_path': record.get('image_path', 'N/A')
                })

    embeddings = np.array(all_embeddings, dtype='float32')

    logger.info(f"✓ 加载完成:")
    logger.info(f"  样本数: {len(all_samples)}")
    logger.info(f"  Embedding 维度: {embeddings.shape[1]}")

    return embeddings, all_samples


def build_faiss_index(embeddings):
    """构建 FAISS 索引"""
    embedding_dim = embeddings.shape[1] if len(embeddings) > 0 else 0
    index = faiss.IndexFlatIP(embedding_dim)  # 内积，等价于余弦相似度
    index.add(embeddings.astype('float32'))
    return index


def retrieval_and_save(index, embeddings, all_samples, k_values=[5], output_file="retrieval_results.json", num_queries=None):
    logger.info(f"开始检索，保存到: {output_file}")

    # 确定查询样本数
    if num_queries is None:
        num_queries = len(embeddings)
    else:
        num_queries = min(num_queries, len(embeddings))

    # 使用前 N 个样本，保证两次检索结果一致（便于对比）
    query_indices = np.arange(num_queries)
    logger.info(f"使用前 {num_queries} 个样本进行检索")

    results = []

    for query_idx in tqdm(query_indices, desc="检索"):
        query_emb = embeddings[query_idx:query_idx+1].astype('float32')

        # 检索
        distances, indices = index.search(query_emb, k=max(k_values))

        # 获取查询样本信息
        query_sample = all_samples[query_idx] if query_idx < len(all_samples) else None

        retrieval_result = {
            'query_index':      int(query_idx),
            'query_item_id':    query_sample.get('item_id', 'N/A') if query_sample else 'N/A',
            'query_feed_dtype': query_sample.get('feed_dtype', 'N/A') if query_sample else 'N/A',
            'query_text':       query_sample.get('text', 'N/A') if query_sample else 'N/A',
            'query_image_path': query_sample.get('image_path', 'N/A') if query_sample else 'N/A',
        }

        # 保存 Top-K 检索结果
        for k in k_values:
            k_results = []
            for i in range(k):
                retrieved_idx = indices[0][i]
                retrieved_sample = all_samples[retrieved_idx] if retrieved_idx < len(all_samples) else None
                distance = float(distances[0][i])

                k_results.append({
                    'rank':       i + 1,
                    'index':      int(retrieved_idx),
                    'item_id':    retrieved_sample.get('item_id', 'N/A') if retrieved_sample else 'N/A',
                    'feed_dtype': retrieved_sample.get('feed_dtype', 'N/A') if retrieved_sample else 'N/A',
                    'text':       retrieved_sample.get('text', 'N/A') if retrieved_sample else 'N/A',
                    'image_path': retrieved_sample.get('image_path', 'N/A') if retrieved_sample else 'N/A',
                    'distance':   distance
                })

            retrieval_result[f'top_{k}'] = k_results

        results.append(retrieval_result)

    # 保存结果
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"✓ 结果已保存到: {output_file}")
    logger.info(f"  查询数: {len(results)}, Top-K: {k_values}")

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="检索脚本：FAISS 检索")

    parser.add_argument("--cache_dir", type=str, required=True,
                       help="jsonl 文件所在目录（递归搜索 GPU_*/chunk_*.jsonl）")

    parser.add_argument("--max_files", type=int, default=None,
                       help="最多读取的 jsonl 文件数，默认读取全部")

    parser.add_argument("--num_queries", type=int, default=100,
                       help="查询样本数，默认 100")

    parser.add_argument("--k_values", type=int, nargs='+', default=[5],
                       help="Top-K 检索的 K 值，例如 --k_values 5 10 20")

    parser.add_argument("--output_file", type=str, default="./faiss_eval/results/retrieval_results.json",
                       help="结果输出文件")

    parser.add_argument("--mrl_dim", type=int, default=None,
                       help="MRL 维度，从 image 和 text 各取前 mrl_dim//2 维拼接，默认使用完整维度")

    parser.add_argument("--log_dir", type=str, default="./logs/retrieval")

    return parser.parse_args()


def main():
    args = parse_args()

    global logger
    logger = setup_logger(
        log_dir=args.log_dir,
        name='retrieval',
        exp_name='faiss-retrieval'
    )

    logger.info("="*80)
    logger.info("检索任务：FAISS 检索")
    logger.info(f"cache_dir:  {args.cache_dir}")
    logger.info(f"max_files:  {args.max_files}")
    logger.info(f"mrl_dim:    {args.mrl_dim}")
    logger.info(f"num_queries:{args.num_queries}")
    logger.info(f"k_values:   {args.k_values}")
    logger.info("="*80)

    # 1. 从 jsonl 加载 embeddings
    embeddings, all_samples = load_embeddings_from_jsonl(
        cache_dir=args.cache_dir,
        max_files=args.max_files,
        mrl_dim=args.mrl_dim,
    )

    # 2. 构建 FAISS 索引
    logger.info("")
    logger.info("构建 FAISS 索引...")
    index = build_faiss_index(embeddings)
    logger.info(f"✓ 索引构建完成: {index.ntotal} 个向量 (dim={embeddings.shape[1]})")

    # 3. 执行检索
    logger.info("")
    logger.info("="*80)
    logger.info("执行检索")
    logger.info("="*80)

    results = retrieval_and_save(
        index,
        embeddings,
        all_samples,
        k_values=args.k_values,
        output_file=args.output_file,
        num_queries=args.num_queries
    )

    logger.info("="*80)
    logger.info("✓ 检索完成！")
    logger.info(f"结果文件: {args.output_file}")
    logger.info("="*80)


if __name__ == "__main__":
    main()

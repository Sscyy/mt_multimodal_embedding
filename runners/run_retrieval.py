import numpy as np
import faiss
import os
import argparse
from tqdm import tqdm
from utils.logger import setup_logger
import json


def load_embeddings_cache(cache_dir, mrl_dim=None):

    logger.info(f"加载 embeddings 缓存: {cache_dir}")

    if not os.path.exists(cache_dir):
        raise FileNotFoundError(f"缓存目录不存在: {cache_dir}")

    # 根据 mrl_dim 确定文件名
    if mrl_dim:
        emb_path = os.path.join(cache_dir, f'embeddings_mrl_{mrl_dim}.npy')
        print({mrl_dim})
    else:
        emb_path = os.path.join(cache_dir, 'embeddings.npy')

    samples_path = os.path.join(cache_dir, 'all_samples.json')

    if not os.path.exists(emb_path):
        raise FileNotFoundError(f"Embeddings 缓存不存在: {emb_path}")
    if not os.path.exists(samples_path):
        raise FileNotFoundError(f"样本数据缓存不存在: {samples_path}")

    embeddings = np.load(emb_path)

    with open(samples_path, 'r', encoding='utf-8') as f:
        all_samples = json.load(f)

    logger.info(f"✓ 缓存加载完成:")
    logger.info(f"  Embeddings: {len(embeddings)} 个 (dim={embeddings.shape[1]})")
    logger.info(f"  样本数据: {len(all_samples)} 个")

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
            'query_index': int(query_idx),
            'query_text': query_sample.get('text', 'N/A') if query_sample else 'N/A',
            'query_image_path': query_sample.get('image_path', 'N/A') if query_sample else 'N/A',
            'retrieved_items': []
        }

        # 保存 Top-K 检索结果
        for k in k_values:
            k_results = []
            for i in range(k):
                retrieved_idx = indices[0][i]
                retrieved_sample = all_samples[retrieved_idx] if retrieved_idx < len(all_samples) else None
                distance = float(distances[0][i])

                k_results.append({
                    'rank': i + 1,
                    'index': int(retrieved_idx),
                    'text': retrieved_sample.get('text', 'N/A') if retrieved_sample else 'N/A',
                    'image_path': retrieved_sample.get('image_path', 'N/A') if retrieved_sample else 'N/A',
                    'distance': distance
                })

            retrieval_result[f'top_{k}'] = k_results

        results.append(retrieval_result)

    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"✓ 结果已保存到: {output_file}")
    logger.info(f"  查询数: {len(results)}, Top-K: {k_values}")

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="检索脚本：FAISS 检索")

    parser.add_argument("--cache_dir", type=str, required=True,
                       help="Embedding 缓存目录")

    parser.add_argument("--num_queries", type=int, default=100,
                       help="随机抽取的查询样本数")

    parser.add_argument("--k_values", type=int, nargs='+', default=[5],
                       help="Top-K 检索的 K 值")

    parser.add_argument("--output_file", type=str, default="./faiss_eval/results/retrieval_results.json",
                       help="结果输出文件")

    parser.add_argument("--mrl_dim", type=int, default=None,
                       help="MRL 维度")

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
    logger.info("模式：图片+文本 concat 后的向量")
    logger.info("="*80)

    # 1. 加载 embeddings
    embeddings, all_samples = load_embeddings_cache(args.cache_dir, mrl_dim=args.mrl_dim)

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

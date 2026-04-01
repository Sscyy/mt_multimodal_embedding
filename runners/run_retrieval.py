import numpy as np
import faiss
import pandas as pd
import argparse
import random
import json


def main():
    
    parquet = '/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/emb_infer_data/final_emb/4000w_infer_with_picture/00000.parquet'
    num_queries = 10
    k = 10
    output = './retrieval_results.json'

    df = pd.read_parquet(parquet)
    print(f"Gallery 大小: {len(df):,}")

    # 构建 gallery embeddings
    embeddings = np.stack(df['text_embedding'].values).astype('float32')
    # L2 归一化（余弦相似度）
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    # 构建 FAISS 索引
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    # 随机抽取 query
    query_indices = random.sample(range(len(df)), num_queries)

    results = []
    for query_idx in query_indices:
        query_emb = embeddings[query_idx:query_idx + 1]
        distances, indices = index.search(query_emb, k=k + 1)  # +1 排除自身

        query_row = df.iloc[query_idx]

        retrieved = []
        rank = 0
        for dist, idx in zip(distances[0], indices[0]):
            if idx == query_idx:  # 跳过自身
                continue
            row = df.iloc[idx]
            rank += 1
            retrieved.append({
                'rank': rank,
                'score': round(float(dist), 4),
                'item_id': str(row['item_id']),
                'feed_dtype': row['feed_dtype'],
                'name': row['name'],
                'picture': row['picture'],
            })
            if rank >= k:
                break

        results.append({
            'query_item_id': str(query_row['item_id']),
            'query_feed_dtype': query_row['feed_dtype'],
            'query_name': query_row['name'],
            'query_picture': query_row['picture'],
            'retrieved': retrieved,
        })

    with open(output, 'w', encoding='utf-8') as fout:
        json.dump(results, fout, ensure_ascii=False, indent=2)

    print(f"\n结果已写出: {output}")


if __name__ == "__main__":
    main()

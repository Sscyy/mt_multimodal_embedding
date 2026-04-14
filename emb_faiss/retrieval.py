import glob
import json
import os
import numpy as np
import pandas as pd
import faiss
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
import torch


CHECKPOINT_PATH = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/Tokenizer/mt_mllm_pretrain/output/mrl_distributed/checkpoint_0.1b_train_v1_epoch1_step9333"
BASE_MODEL_PATH = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/yinyu14/models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"
GALLERY_PATH    = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/emb_infer_data/faiss/*.parquet"
EMB_COL        = "text_embedding"
ID_COL         = "item_id"
FEED_DTYPE_COL = "feed_dtype"
PICTURE        = "picture"
CONTENT        = "content"


# ─────────────────────────────────────────────
# 加载模型
# ─────────────────────────────────────────────

def load_model(checkpoint_path=CHECKPOINT_PATH, base_model_path=BASE_MODEL_PATH,
               device='cuda', raw_model=False):

    processor = AutoProcessor.from_pretrained(
        base_model_path,
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28,
    )

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
    )

    if raw_model:
        model = base_model
        print("use raw model")
    else:
        print("加载 LoRA 权重...")
        model = PeftModel.from_pretrained(base_model, checkpoint_path, is_trainable=False)
        print("use lora model")

    model = model.to(device).eval()
    return model, processor


# ─────────────────────────────────────────────
# 构建 gallery
# ─────────────────────────────────────────────

def build_gallery(gallery_path: str = GALLERY_PATH) -> tuple:

    files = sorted(glob.glob(gallery_path))
    assert files, f"未找到任何文件: {gallery_path}"

    df = pd.concat(
        (pd.read_parquet(f, columns=[ID_COL, FEED_DTYPE_COL, PICTURE, CONTENT, EMB_COL]) for f in files),
        ignore_index=True,
    )

    embeddings  = np.stack(df[EMB_COL].to_numpy()).astype(np.float32)
    item_ids    = df[ID_COL].to_numpy()
    feed_dtypes = df[FEED_DTYPE_COL].to_numpy()
    pictures    = df[PICTURE].to_numpy()
    contents    = df[CONTENT].to_numpy()

    # L2 归一化，使 IndexFlatIP 等价于余弦相似度
    faiss.normalize_L2(embeddings)

    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    print(f"[build_gallery] 共 {index.ntotal:,} 条，dim={dim}，来自 {len(files)} 个文件")
    return index, item_ids, feed_dtypes, pictures, contents


# ─────────────────────────────────────────────
# prompt → embedding
# ─────────────────────────────────────────────

@torch.no_grad()
def encode_prompt(prompts: str | list[str], model, processor, device='cuda') -> np.ndarray:

    if isinstance(prompts, str):
        prompts = [prompts]

    messages_batch = [
        [{"role": "user", "content": [{"type": "text", "text": p}]}]
        for p in prompts
    ]
    texts = [
        processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
        for msg in messages_batch
    ]
    inputs = processor(text=texts, images=None, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    last_hidden = outputs.hidden_states[-1]          # (Q, L, D)

    mask = inputs.get("attention_mask")
    if mask is not None:
        mask_exp = mask.unsqueeze(-1).expand(last_hidden.size()).to(last_hidden.dtype)
        pooled = (last_hidden * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-9)
    else:
        pooled = last_hidden.mean(dim=1)

    emb = pooled.float().cpu().numpy()               # (Q, dim)
    faiss.normalize_L2(emb)                          # L2 归一化，与 gallery 对齐
    return emb


# ─────────────────────────────────────────────
# 检索
# ─────────────────────────────────────────────

def search(
    index:       faiss.Index,
    item_ids:    np.ndarray,
    feed_dtypes: np.ndarray,
    pictures:    np.ndarray,
    contents:    np.ndarray,
    query_emb:   np.ndarray,
    k:           int = 10,
) -> list[list[dict]]:

    assert query_emb.ndim == 2, "query_emb 必须是 (Q, dim)"
    scores, indices = index.search(query_emb.astype(np.float32), k)  # (Q, k)

    return [
        [
            {
                "item_id":    str(item_ids[idx]),
                "feed_dtype": str(feed_dtypes[idx]),
                "picture":    None if pd.isna(pictures[idx]) else str(pictures[idx]),
                "content":    None if pd.isna(contents[idx]) else str(contents[idx]),
                "score":      float(score),
            }
            for idx, score in zip(idx_row, score_row)
            if idx != -1
        ]
        for idx_row, score_row in zip(indices, scores)
    ]


# ─────────────────────────────────────────────
# 快速验证入口
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output",    type=str, default="results/results.json", help="结果写入的 JSON 文件路径")
    parser.add_argument("--device",    type=str, default="cuda")
    args = parser.parse_args()

    PROMPTS = [
        'POI_WAIMAI',
        'DEAL_GROUP',
        '望京附近的肯德基',
        'POI_GROUP',
        '天安门附近的美食',
        '上海美食',
        'POI_XIUYU',
        '望京店',
        '国贸店',
        '奥特莱斯店',
        '汇金店',
        '南湖三楼店',
        '宝昌路店',
    ]
    K = 10

    # 1. 加载模型
    model, processor = load_model(device=args.device)

    # 2. 构建 gallery
    index, item_ids, feed_dtypes, pictures, contents = build_gallery()

    # 3. 批量编码（内部已做 L2 归一化），一次前向传播处理所有 prompt
    query_emb = encode_prompt(PROMPTS, model, processor, device=args.device)  # (Q, dim)

    # 4. 批量检索（FAISS 内部并行），一次调用返回所有结果
    all_hits = search(index, item_ids, feed_dtypes, pictures, contents, query_emb, k=K)

    # 5. 写入 JSON
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    results = [
        {"prompt": prompt, "hits": hits}
        for prompt, hits in zip(PROMPTS, all_hits)
    ]
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已写入: {args.output}  ({len(PROMPTS)} 条 query)")

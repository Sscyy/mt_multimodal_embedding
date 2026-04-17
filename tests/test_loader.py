"""
Tests for dataset_func/loader.py

运行方式（需要有 torch、PIL、pytest 的环境）：
    pytest tests/test_loader.py -v

测试策略：
- 不依赖真实的 processor、图片文件、HDFS 数据、模型
- 用 mock 替代外部依赖，只测数据处理逻辑
- 覆盖：build_ntp_label_ids、collate_fn label 构造、map_fn、preprocess_fn、filter_fn
"""

import os
import math
import tempfile

import torch
import pytest
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# Mock tokenizer：把每个字符映射到 ord 值，方便断言
# ─────────────────────────────────────────────────────────────────────────────

class MockTokenizer:
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = [ord(c) for c in text]
        if truncation and max_length:
            ids = ids[:max_length]
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(i) for i in ids if i > 0)


# ─────────────────────────────────────────────────────────────────────────────
# 把 collate_fn 内嵌的 build_ntp_label_ids 逻辑单独提取，便于单元测试
# （与 loader.py L47-74 完全一致）
# ─────────────────────────────────────────────────────────────────────────────

def build_ntp_label_ids(ntp_content_str, tokenizer):
    if not ntp_content_str:
        return [], []
    token_ids = []
    label_ids = []
    qa_pairs = ntp_content_str.split("|||")
    for pair in qa_pairs:
        if "\t" not in pair:
            continue
        question, answer = pair.split("\t", 1)
        q_ids = tokenizer(question, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        token_ids.extend(q_ids)
        label_ids.extend([-100] * len(q_ids))
        token_ids.extend(a_ids)
        label_ids.extend(a_ids)
    return token_ids, label_ids


# ─────────────────────────────────────────────────────────────────────────────
# 把 collate_fn 里的 label 拼接逻辑单独提取，便于单元测试
# （与 loader.py L194-222 完全一致）
# ─────────────────────────────────────────────────────────────────────────────

def build_full_labels(ntp_answer_token_ids_list, ntp_answer_label_ids_list, prompt_len, pad_id=0):
    """
    模拟 collate_fn 里的 label 构造：
    - prompt 部分全 -100
    - answer 部分：真实 token id（question 位置仍是 -100）
    - padding 位置 -100
    """
    B = len(ntp_answer_token_ids_list)
    max_ans_len = max((len(ids) for ids in ntp_answer_token_ids_list), default=0)

    # 模拟 processor 返回的 prompt input_ids（全 1 占位）
    prompt_input_ids = torch.ones((B, prompt_len), dtype=torch.long)
    prompt_attention_mask = torch.ones((B, prompt_len), dtype=torch.long)

    if max_ans_len > 0:
        ans_input_ids = torch.full((B, max_ans_len), pad_id, dtype=torch.long)
        ans_labels    = torch.full((B, max_ans_len), -100,   dtype=torch.long)

        for i, (tok_ids, lbl_ids) in enumerate(zip(ntp_answer_token_ids_list, ntp_answer_label_ids_list)):
            length = len(tok_ids)
            if length > 0:
                ans_input_ids[i, :length] = torch.tensor(tok_ids, dtype=torch.long)
                ans_labels[i, :length]    = torch.tensor(lbl_ids, dtype=torch.long)

        full_input_ids      = torch.cat([prompt_input_ids, ans_input_ids], dim=1)
        ans_attention_mask  = (ans_input_ids != pad_id).long()
        full_attention_mask = torch.cat([prompt_attention_mask, ans_attention_mask], dim=1)
        prompt_labels       = torch.full((B, prompt_len), -100, dtype=torch.long)
        full_labels         = torch.cat([prompt_labels, ans_labels], dim=1)
    else:
        full_input_ids      = prompt_input_ids
        full_attention_mask = prompt_attention_mask
        full_labels         = torch.full((B, prompt_len), -100, dtype=torch.long)

    return full_input_ids, full_attention_mask, full_labels


# ─────────────────────────────────────────────────────────────────────────────
# map_fn 逻辑（与 loader.py L239-269 一致，getViewPath 用 fake_path 替代）
# ─────────────────────────────────────────────────────────────────────────────

def run_map_fn(item, fake_path="/fake/path/img.jpg"):
    picture = item.get('picture')
    if not picture:
        item["has_valid_id"] = False
        item["all_pictures"] = []
        item["ntp_content"]  = ""
        return item

    feed_dtype = item['feed_dtype']
    pic_id     = item['pic_id']

    try:
        if pic_id is None or math.isnan(float(pic_id)):
            item["has_valid_id"] = False
            item["all_pictures"] = []
            item["ntp_content"]  = ""
            return item
    except (ValueError, TypeError):
        item["has_valid_id"] = False
        item["all_pictures"] = []
        item["ntp_content"]  = ""
        return item

    item["has_valid_id"]  = True
    item["all_pictures"]  = [fake_path]
    item["ntp_content"]   = item.get("ntp_content", "")
    return item


# ─────────────────────────────────────────────────────────────────────────────
# preprocess_fn 逻辑（与 loader.py L293-302 一致）
# ─────────────────────────────────────────────────────────────────────────────

def run_preprocess_fn(item):
    return {
        "all_pictures": item["all_pictures"],
        "text":         item["content"],           # content → text 重命名
        "item_id":      item.get("item_id"),
        "feed_dtype":   item.get("feed_dtype"),
        "ntp_content":  item.get("ntp_content", ""),
    }


# ─────────────────────────────────────────────────────────────────────────────
# filter_fn 逻辑（与 loader.py L272-290 一致）
# ─────────────────────────────────────────────────────────────────────────────

def run_filter_fn(item):
    if not item.get("has_valid_id", True):
        return False
    pic = item["all_pictures"][0]
    if not pic or not os.path.exists(pic):
        return False
    if os.path.getsize(pic) <= 100:
        return False
    try:
        with Image.open(pic) as img:
            img.verify()
        with Image.open(pic) as img:
            img.convert('RGB')
        return True
    except Exception:
        return False


# =============================================================================
# Tests
# =============================================================================

class TestBuildNtpLabelIds:

    def test_empty_string_returns_empty(self):
        tok, lab = build_ntp_label_ids("", MockTokenizer())
        assert tok == [] and lab == []

    def test_none_returns_empty(self):
        tok, lab = build_ntp_label_ids(None, MockTokenizer())
        assert tok == [] and lab == []

    def test_lengths_always_equal(self):
        for ntp in ["AB\tCD", "AB\tCD|||EF\tGH", "Q\tA1\tA2"]:
            tok, lab = build_ntp_label_ids(ntp, MockTokenizer())
            assert len(tok) == len(lab), f"length mismatch for: {ntp}"

    def test_single_qa_question_labels_minus100(self):
        # Q="AB"(2 chars), A="CD"(2 chars)
        tok, lab = build_ntp_label_ids("AB\tCD", MockTokenizer())
        assert lab[0] == -100 and lab[1] == -100

    def test_single_qa_answer_labels_match_token_ids(self):
        tok, lab = build_ntp_label_ids("AB\tCD", MockTokenizer())
        assert lab[2] == ord('C') and lab[3] == ord('D')

    def test_multiple_pairs_correct_labels(self):
        tok, lab = build_ntp_label_ids("AB\tCD|||EF\tGH", MockTokenizer())
        # Q1=AB(-100,-100), A1=CD(ord,ord), Q2=EF(-100,-100), A2=GH(ord,ord)
        assert lab[:2]  == [-100, -100]
        assert lab[2:4] == [ord('C'), ord('D')]
        assert lab[4:6] == [-100, -100]
        assert lab[6:8] == [ord('G'), ord('H')]

    def test_segment_without_tab_skipped(self):
        tok, lab = build_ntp_label_ids("no_tab|||AB\tCD", MockTokenizer())
        assert len(tok) == 4  # 只有第二个 QA 对被处理

    def test_answer_with_tab_splits_on_first_tab_only(self):
        # Q="Q"(1 char), A="A1\tA2"(5 chars)
        tok, lab = build_ntp_label_ids("Q\tA1\tA2", MockTokenizer())
        assert len(tok) == 6
        assert lab[0] == -100              # Q
        assert all(l != -100 for l in lab[1:])  # A


class TestBuildFullLabels:

    def test_prompt_part_all_minus100(self):
        tok, lab = build_ntp_label_ids("AB\tCD", MockTokenizer())
        prompt_len = 10
        _, _, full_labels = build_full_labels([tok], [lab], prompt_len)
        assert (full_labels[0, :prompt_len] == -100).all()

    def test_answer_labels_correct_after_prompt(self):
        tok, lab = build_ntp_label_ids("AB\tCD", MockTokenizer())
        # lab = [-100, -100, ord('C'), ord('D')]
        prompt_len = 5
        _, _, full_labels = build_full_labels([tok], [lab], prompt_len)
        ans = full_labels[0, prompt_len:]
        assert ans[0].item() == -100
        assert ans[1].item() == -100
        assert ans[2].item() == ord('C')
        assert ans[3].item() == ord('D')

    def test_padding_labels_minus100(self):
        # 两条样本，answer 长度不同：4 vs 2
        tok1, lab1 = build_ntp_label_ids("AB\tCD", MockTokenizer())   # 4 tokens
        tok2, lab2 = build_ntp_label_ids("A\tB",   MockTokenizer())   # 2 tokens
        prompt_len = 3
        _, _, full_labels = build_full_labels([tok1, tok2], [lab1, lab2], prompt_len)
        # 第二条样本 answer 只有 2 tokens，位置 2、3 是 padding → -100
        assert full_labels[1, prompt_len + 2].item() == -100
        assert full_labels[1, prompt_len + 3].item() == -100

    def test_padding_attention_mask_zero(self):
        tok1, lab1 = build_ntp_label_ids("AB\tCD", MockTokenizer())
        tok2, lab2 = build_ntp_label_ids("A\tB",   MockTokenizer())
        prompt_len = 3
        _, full_mask, _ = build_full_labels([tok1, tok2], [lab1, lab2], prompt_len)
        assert full_mask[1, prompt_len + 2].item() == 0
        assert full_mask[1, prompt_len + 3].item() == 0

    def test_empty_ntp_all_minus100(self):
        _, _, full_labels = build_full_labels([[]], [[]], prompt_len=8)
        assert full_labels.shape == (1, 8)
        assert (full_labels == -100).all()

    def test_batch_size_preserved(self):
        pairs = ["AB\tCD", "EF\tGH", "IJ\tKL"]
        tok_list, lab_list = [], []
        for p in pairs:
            t, l = build_ntp_label_ids(p, MockTokenizer())
            tok_list.append(t)
            lab_list.append(l)
        full_ids, full_mask, full_labels = build_full_labels(tok_list, lab_list, prompt_len=6)
        assert full_ids.shape[0] == 3
        assert full_labels.shape[1] == full_ids.shape[1] == full_mask.shape[1]

    def test_input_ids_and_labels_same_length(self):
        tok, lab = build_ntp_label_ids("AB\tCD", MockTokenizer())
        prompt_len = 7
        full_ids, full_mask, full_labels = build_full_labels([tok], [lab], prompt_len)
        assert full_ids.shape == full_labels.shape == full_mask.shape


class TestMapFn:

    def test_no_picture_sets_invalid(self):
        item = {"picture": None, "feed_dtype": "POI_GROUP", "pic_id": "123"}
        result = run_map_fn(item)
        assert result["has_valid_id"] == False
        assert result["all_pictures"] == []
        assert result["ntp_content"] == ""

    def test_empty_picture_sets_invalid(self):
        item = {"picture": "", "feed_dtype": "POI_GROUP", "pic_id": "123"}
        assert run_map_fn(item)["has_valid_id"] == False

    def test_none_pic_id_sets_invalid(self):
        item = {"picture": "http://img.jpg", "feed_dtype": "POI_GROUP", "pic_id": None}
        result = run_map_fn(item)
        assert result["has_valid_id"] == False
        assert result["ntp_content"] == ""

    def test_nan_pic_id_sets_invalid(self):
        item = {"picture": "http://img.jpg", "feed_dtype": "POI_GROUP", "pic_id": float('nan')}
        assert run_map_fn(item)["has_valid_id"] == False

    def test_nonnumeric_pic_id_sets_invalid(self):
        item = {"picture": "http://img.jpg", "feed_dtype": "POI_GROUP", "pic_id": "abc"}
        assert run_map_fn(item)["has_valid_id"] == False

    def test_valid_item_sets_all_pictures_and_preserves_ntp(self):
        item = {
            "picture": "http://img.jpg",
            "feed_dtype": "POI_GROUP",
            "pic_id": "12345",
            "ntp_content": "Q\tA|||Q2\tA2",
        }
        result = run_map_fn(item)
        assert result["has_valid_id"] == True
        assert len(result["all_pictures"]) == 1
        assert result["ntp_content"] == "Q\tA|||Q2\tA2"

    def test_missing_ntp_content_defaults_empty(self):
        item = {"picture": "http://img.jpg", "feed_dtype": "POI_GROUP", "pic_id": "123"}
        assert run_map_fn(item)["ntp_content"] == ""

    def test_float_string_pic_id_accepted(self):
        item = {"picture": "http://img.jpg", "feed_dtype": "SKU_WAIMAI", "pic_id": "99999.0"}
        assert run_map_fn(item)["has_valid_id"] == True


class TestPreprocessFn:

    def test_content_renamed_to_text(self):
        item = {
            "all_pictures": ["/img.jpg"],
            "content": "美味烤鸭",
            "item_id": 1,
            "feed_dtype": "POI_GROUP",
            "ntp_content": "Q\tA",
            "extra_col": "should_be_dropped",
        }
        result = run_preprocess_fn(item)
        assert result["text"] == "美味烤鸭"
        assert "content" not in result
        assert "extra_col" not in result

    def test_all_required_keys_present(self):
        item = {
            "all_pictures": ["/img.jpg"],
            "content": "text",
            "item_id": 42,
            "feed_dtype": "DEAL_GROUP",
            "ntp_content": "Q\tA",
        }
        result = run_preprocess_fn(item)
        for key in ["all_pictures", "text", "item_id", "feed_dtype", "ntp_content"]:
            assert key in result, f"Missing key: {key}"

    def test_missing_ntp_content_defaults_empty(self):
        item = {"all_pictures": ["/img.jpg"], "content": "text", "item_id": 1, "feed_dtype": "POI_GROUP"}
        assert run_preprocess_fn(item)["ntp_content"] == ""

    def test_collate_fn_reads_text_not_content(self):
        # 确认 preprocess_fn 输出的 key 是 "text"，与 collate_fn L77 一致
        item = {"all_pictures": ["/img.jpg"], "content": "hello", "item_id": 1, "feed_dtype": "X", "ntp_content": ""}
        result = run_preprocess_fn(item)
        # collate_fn 里读的是 item["text"]，所以这里必须有 "text" 这个 key
        assert "text" in result
        batch = [result]
        _ = [b["text"] for b in batch]  # 模拟 collate_fn L77，不应该 KeyError


class TestFilterFn:

    def test_invalid_id_filtered(self):
        item = {"has_valid_id": False, "all_pictures": ["/some.jpg"]}
        assert run_filter_fn(item) == False

    def test_nonexistent_file_filtered(self):
        item = {"has_valid_id": True, "all_pictures": ["/nonexistent/path.jpg"]}
        assert run_filter_fn(item) == False

    def test_too_small_file_filtered(self):
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(b"x" * 50)
            path = f.name
        try:
            assert run_filter_fn({"has_valid_id": True, "all_pictures": [path]}) == False
        finally:
            os.unlink(path)

    def test_valid_image_passes(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        try:
            Image.new("RGB", (10, 10), color=(255, 0, 0)).save(path)
            assert run_filter_fn({"has_valid_id": True, "all_pictures": [path]}) == True
        finally:
            os.unlink(path)

    def test_corrupt_image_filtered(self):
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(b"x" * 200)
            path = f.name
        try:
            assert run_filter_fn({"has_valid_id": True, "all_pictures": [path]}) == False
        finally:
            os.unlink(path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

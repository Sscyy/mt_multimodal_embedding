from emb_text_spark import spark_util

spark = spark_util.get_sparkSession()

# ============================================================
# Step 0: 采样正负样本
#   label = 1: 点击（正样本）
#   label = 0: 曝光未点击（负样本）
#   不分 dtype，不控制正负比例，全局随机取 240w 条
# ============================================================

df = spark.sql("""
SELECT gid, uid, iid, label, dtype, click_seq
FROM (
    SELECT
        gid, uid, iid, label, dtype,
        get_json_object(featurejsonstr, '$.CLICK_IIDSEQ_20') AS click_seq,
        ROW_NUMBER() OVER(ORDER BY RAND()) AS rn
    FROM ba_dealrank.guesslike_rerank_xgb_fea_sample_data
    WHERE dt = '20260409'
      AND label IN (0, 1)   -- 仅保留曝光(0)和点击(1)，排除转化(3,5)
)
WHERE rn <= 2400000
""")


# ============================================================
#   - Step 1: 从 iid 列直接取 (dtype, iid)
#   - Step 2: 炸开 click_seq，用正则提取每个历史 item 的 (dtype, iid)
#   - Step 3: 合并 + 去重，过滤空值，得到最终 item 集合
# ============================================================

df.createOrReplaceTempView('df_samples')

df_items = spark.sql("""
SELECT DISTINCT dtype, iid
FROM (
    SELECT dtype, iid
    FROM df_samples

    UNION ALL

    SELECT
        regexp_extract(item_raw, '^([A-Z_]+)-(-?)(\\\\d+)$', 1) AS dtype,
        regexp_extract(item_raw, '^([A-Z_]+)-(-?)(\\\\d+)$', 3) AS iid
    FROM df_samples
    LATERAL VIEW explode(split(click_seq, ',')) tmp AS item_raw
    WHERE click_seq IS NOT NULL AND click_seq != ''
      AND item_raw IS NOT NULL  AND item_raw  != ''
)
WHERE dtype IS NOT NULL AND dtype != ''
  AND iid   IS NOT NULL AND iid   != ''
""")

df_items.createOrReplaceTempView('test_data')

# ============================================================
# Step 4: 读取特征表（与 hitrate 保持一致）
# ============================================================

df111 = spark.read.orc('viewfs://hadoop-meituan/user/hadoop-recsys/huoshijie/ba_dealrank_test.db/dwd_multi_dtype_multimodal_embedding_infer_sample_refresh/20260329/*.orc')
df222 = spark.read.orc('viewfs://hadoop-meituan/zw01nn09/warehouse/ba_dealrank_test.db/dwd_multi_dtype_multimodal_embedding_infer_sample/dt=20260326/part*')
df333 = spark.read.parquet('viewfs://hadoop-meituan/user/hadoop-recsys/huoshijie/ba_dealrank_test.db/dwd_multi_dtype_multimodal_embedding_infer_sample_refresh_explude/20260405/*.parquet')
df111.createOrReplaceTempView('feature_1')
df222.createOrReplaceTempView('feature_2')
df333.createOrReplaceTempView('feature_3')

df_feature = spark.sql("""
SELECT f.*
FROM (
    SELECT * FROM feature_1
    UNION ALL
    SELECT *, '1' AS dt FROM feature_2
    UNION ALL
    SELECT * FROM feature_3
) AS f
JOIN test_data AS t
  ON f.id = t.iid AND f.feed_dtype = t.dtype
""")

# ============================================================
# Step 5: 写出结果
#   - all_items: 所有去重 item 对应的特征（用于 embedding 查询）
#   - data:      带 label 的样本数据（正样本 label=1，负样本 label=0）
# ============================================================

df_feature.repartition(50).write.mode('overwrite').parquet(
    'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/label/auc/click/all_items'
)

df.repartition(10).write.mode('overwrite').parquet(
    'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/label/auc/click/data'
)

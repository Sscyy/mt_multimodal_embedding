import util

spark = util.get_sparkSession()

# ============================================================
# Step 0: 分别取 click 和 order 序列，每个用户取最新一条
# ============================================================

df_click = spark.sql("""
SELECT uid, click_seq
FROM (
    SELECT
        uid,
        get_json_object(featurejsonstr, '$.CLICK_IIDSEQ_20') AS click_seq,
        ROW_NUMBER() OVER(PARTITION BY uid ORDER BY eventtsmill DESC) AS rn
    FROM ba_dealrank.guesslike_rerank_xgb_fea_sample_data
    WHERE dt = '20260419'
      AND get_json_object(featurejsonstr, '$.CLICK_IIDSEQ_20') IS NOT NULL
      AND get_json_object(featurejsonstr, '$.CLICK_IIDSEQ_20') != ''
)
WHERE rn = 1
""")

df_order = spark.sql("""
SELECT uid, order_seq
FROM (
    SELECT
        uid,
        get_json_object(featurejsonstr, '$.ORDER_IIDSEQ_20') AS order_seq,
        ROW_NUMBER() OVER(PARTITION BY uid ORDER BY eventtsmill DESC) AS rn
    FROM ba_dealrank.guesslike_rerank_xgb_fea_sample_data
    WHERE dt = '20260419'
      AND get_json_object(featurejsonstr, '$.ORDER_IIDSEQ_20') IS NOT NULL
      AND get_json_object(featurejsonstr, '$.ORDER_IIDSEQ_20') != ''
)
WHERE rn = 1
""")

df_click.createOrReplaceTempView('user_click_seqs')
df_order.createOrReplaceTempView('user_order_seqs')

# ============================================================
# Step 1: 炸开序列，分别得到 click/order 的 (uid, dtype, iid)
# ============================================================

spark.sql("""
SELECT uid,
    regexp_extract(item_raw, '^([A-Z_]+)-(-?)(\\\\d+)$', 1) AS dtype,
    regexp_extract(item_raw, '^([A-Z_]+)-(-?)(\\\\d+)$', 3) AS iid
FROM user_click_seqs
LATERAL VIEW explode(split(click_seq, ',')) tmp AS item_raw
WHERE item_raw IS NOT NULL AND item_raw != ''
  AND regexp_extract(item_raw, '^([A-Z_]+)-(-?)(\\\\d+)$', 1) != ''
""").createOrReplaceTempView('click_items')

spark.sql("""
SELECT uid,
    regexp_extract(item_raw, '^([A-Z_]+)-(-?)(\\\\d+)$', 1) AS dtype,
    regexp_extract(item_raw, '^([A-Z_]+)-(-?)(\\\\d+)$', 3) AS iid
FROM user_order_seqs
LATERAL VIEW explode(split(order_seq, ',')) tmp AS item_raw
WHERE item_raw IS NOT NULL AND item_raw != ''
  AND regexp_extract(item_raw, '^([A-Z_]+)-(-?)(\\\\d+)$', 1) != ''
""").createOrReplaceTempView('order_items')

# ============================================================
# Step 2: 分别生成无序 pair，click 计1分，order 计3分
# ============================================================

spark.sql("""
SELECT a.dtype AS dtype_a, a.iid AS iid_a, b.dtype AS dtype_b, b.iid AS iid_b, 1 AS weight
FROM click_items a
JOIN click_items b
  ON a.uid = b.uid
 AND (a.dtype < b.dtype OR (a.dtype = b.dtype AND a.iid < b.iid))
""").createOrReplaceTempView('click_pairs')

spark.sql("""
SELECT a.dtype AS dtype_a, a.iid AS iid_a, b.dtype AS dtype_b, b.iid AS iid_b, 3 AS weight
FROM order_items a
JOIN order_items b
  ON a.uid = b.uid
 AND (a.dtype < b.dtype OR (a.dtype = b.dtype AND a.iid < b.iid))
""").createOrReplaceTempView('order_pairs')

# ============================================================
# Step 3: 合并，按 pair 聚合加权分
# ============================================================

df_weighted = spark.sql("""
SELECT dtype_a, iid_a, dtype_b, iid_b, SUM(weight) AS weighted_score
FROM (
    SELECT dtype_a, iid_a, dtype_b, iid_b, weight FROM click_pairs
    UNION ALL
    SELECT dtype_a, iid_a, dtype_b, iid_b, weight FROM order_pairs
)
GROUP BY dtype_a, iid_a, dtype_b, iid_b
""")

df_weighted.createOrReplaceTempView('weighted_cooccur')

# ============================================================
# Step 4: 输出加权分分布
# ============================================================

df_dist = spark.sql("""
SELECT
    COUNT(*)                                                           AS total_pairs,
    percentile_approx(weighted_score, 0.50)                           AS p50,
    percentile_approx(weighted_score, 0.75)                           AS p75,
    percentile_approx(weighted_score, 0.90)                           AS p90,
    percentile_approx(weighted_score, 0.95)                           AS p95,
    percentile_approx(weighted_score, 0.99)                           AS p99,
    percentile_approx(weighted_score, 0.999)                          AS p999,
    MAX(weighted_score)                                               AS max_score,
    SUM(CASE WHEN weighted_score >= 5   THEN 1 ELSE 0 END)            AS cnt_ge_5,
    SUM(CASE WHEN weighted_score >= 10  THEN 1 ELSE 0 END)            AS cnt_ge_10,
    SUM(CASE WHEN weighted_score >= 15  THEN 1 ELSE 0 END)            AS cnt_ge_15,
    SUM(CASE WHEN weighted_score >= 20  THEN 1 ELSE 0 END)            AS cnt_ge_20,
    SUM(CASE WHEN weighted_score >= 30  THEN 1 ELSE 0 END)            AS cnt_ge_30,
    SUM(CASE WHEN weighted_score >= 50  THEN 1 ELSE 0 END)            AS cnt_ge_50
FROM weighted_cooccur
""")

df_dist.show(truncate=False)

# ============================================================
# Step 5: 写出加权共现表
# ============================================================

df_weighted.write.mode('overwrite').parquet(
    'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/i2i/weighted_cooccur_stats'
)

print("[INFO] 加权共现统计表已写出，根据分布确定阈值后再生成最终数据集")

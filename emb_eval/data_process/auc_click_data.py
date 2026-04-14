from pyspark.sql import functions as F
from emb_text_spark import spark_util

spark = spark_util.get_sparkSession()

# ============================================================
# Step 0: 采样正负样本
#   正样本: label = 1 (点击)
#   负样本: label = 0 (曝光未点击)
#   正负比例 = 1:3，按 dtype 分别控制，总量级约 100w
# ============================================================

df = spark.sql("""
WITH
-- 正样本：点击 (label=1)
pos_head AS (
    SELECT uid, iid, label, dtype, gid,
        get_json_object(featurejsonstr, '$.CLICK_IIDSEQ_20') AS click_seq,
        ROW_NUMBER() OVER(PARTITION BY dtype ORDER BY RAND()) AS rn
    FROM ba_dealrank.guesslike_rerank_xgb_fea_sample_data
    WHERE dt = '20260409'
      AND label = 1
      AND dtype IN ('POI_WAIMAI', 'DEAL_GROUP', 'POI_GROUP', 'SKU_SHANGOU', 'POI_HOTEL2', 'SKU_LINGSHOU', 'POI_XIUYU', 'SKU_YIYAO', 'POI_LVYOU')
),
pos_mid AS (
    SELECT uid, iid, label, dtype, gid,
        get_json_object(featurejsonstr, '$.CLICK_IIDSEQ_20') AS click_seq,
        ROW_NUMBER() OVER(PARTITION BY dtype ORDER BY RAND()) AS rn
    FROM ba_dealrank.guesslike_rerank_xgb_fea_sample_data
    WHERE dt = '20260409'
      AND label = 1
      AND dtype IN (
          'PHF_SPU', 'POI_BNB', 'COUPONS_WAIMAI', 'FILM', 'HOTEL_ROOM', 'PREPAY_DAOZONG_YIMEI',
          'PHF_GOODS', 'MPOI_MOVIE', 'PRODUCT', 'SPU_SUPER_DEAL'
      )
),

-- 负样本：曝光未点击 (label=0)，数量为正样本 3 倍
neg_head AS (
    SELECT uid, iid, label, dtype, gid,
        get_json_object(featurejsonstr, '$.CLICK_IIDSEQ_20') AS click_seq,
        ROW_NUMBER() OVER(PARTITION BY dtype ORDER BY RAND()) AS rn
    FROM ba_dealrank.guesslike_rerank_xgb_fea_sample_data
    WHERE dt = '20260409'
      AND label = 0
      AND dtype IN ('POI_WAIMAI', 'DEAL_GROUP', 'POI_GROUP', 'SKU_SHANGOU', 'POI_HOTEL2', 'SKU_LINGSHOU', 'POI_XIUYU', 'SKU_YIYAO', 'POI_LVYOU')
),
neg_mid AS (
    SELECT uid, iid, label, dtype, gid,
        get_json_object(featurejsonstr, '$.CLICK_IIDSEQ_20') AS click_seq,
        ROW_NUMBER() OVER(PARTITION BY dtype ORDER BY RAND()) AS rn
    FROM ba_dealrank.guesslike_rerank_xgb_fea_sample_data
    WHERE dt = '20260409'
      AND label = 0
      AND dtype IN (
          'PHF_SPU', 'POI_BNB', 'COUPONS_WAIMAI', 'FILM', 'HOTEL_ROOM', 'PREPAY_DAOZONG_YIMEI',
          'PHF_GOODS', 'MPOI_MOVIE', 'PRODUCT', 'SPU_SUPER_DEAL'
      )
)

SELECT gid, uid, iid, label, dtype, click_seq
FROM (
    -- head dtype: 正样本 15000，负样本 45000（1:3）
    SELECT gid, uid, iid, label, dtype, click_seq FROM pos_head WHERE rn <= 15000
    UNION ALL
    SELECT gid, uid, iid, label, dtype, click_seq FROM neg_head WHERE rn <= 45000
    UNION ALL
    -- mid dtype: 正样本 10000，负样本 30000（1:3）
    SELECT gid, uid, iid, label, dtype, click_seq FROM pos_mid  WHERE rn <= 10000
    UNION ALL
    SELECT gid, uid, iid, label, dtype, click_seq FROM neg_mid  WHERE rn <= 30000
)
""")


# ============================================================
# Step 1: 从 iid 列提取 (dtype, iid)
# ============================================================

df_iid = df.select(
    F.col("dtype"),
    F.col("iid")
)

# ============================================================
# Step 2: 炸开 click_seq，提取历史序列中的 (dtype, iid)
# ============================================================

df_seq = (
    df.select(F.col("click_seq"))
    .filter(F.col("click_seq").isNotNull() & (F.col("click_seq") != ""))
    .select(
        F.explode(F.split(F.col("click_seq"), ",")).alias("item_raw")
    )
    .filter(F.col("item_raw").isNotNull() & (F.col("item_raw") != ""))
    .select(
        F.regexp_extract(F.col("item_raw"), r"^([A-Z_]+)-(-?)(\d+)$", 1).alias("dtype"),
        F.regexp_extract(F.col("item_raw"), r"^([A-Z_]+)-(-?)(\d+)$", 3).alias("iid")
    )
    .filter(F.col("dtype") != "")  # 过滤正则未匹配的脏数据
)

# ============================================================
# Step 3: 合并 + 去重，得到最终 item 集合
# ============================================================

df_items = (
    df_iid.union(df_seq)
    .distinct()
    .filter(
        F.col("dtype").isNotNull() & (F.col("dtype") != "") &
        F.col("iid").isNotNull()   & (F.col("iid") != "")
    )
)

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

from pyspark.sql import functions as F
from emb_text_spark import spark_util

spark = spark_util.get_sparkSession()

df = spark.sql("""
WITH
click_head AS (
    SELECT uid, iid, label, dtype,gid,
        get_json_object(featurejsonstr, '$.CLICK_IIDSEQ_20')  AS click_seq,
        ROW_NUMBER() OVER(PARTITION BY dtype ORDER BY RAND()) AS rn
    FROM ba_dealrank.guesslike_rerank_xgb_fea_sample_data
    WHERE dt = '20260409'
      AND label = 1
      AND dtype IN ('POI_WAIMAI', 'DEAL_GROUP', 'POI_GROUP','SKU_SHANGOU','POI_HOTEL2','SKU_LINGSHOU','POI_XIUYU','SKU_YIYAO','POI_LVYOU')
),

click_mid AS (
    SELECT uid, iid, label, dtype,gid,
        get_json_object(featurejsonstr, '$.CLICK_IIDSEQ_20')  AS click_seq,
        ROW_NUMBER() OVER(PARTITION BY dtype ORDER BY RAND()) AS rn
    FROM ba_dealrank.guesslike_rerank_xgb_fea_sample_data
    WHERE dt = '20260409'
      AND label = 1
      AND dtype IN (
          'PHF_SPU', 'POI_BNB', 'COUPONS_WAIMAI', 'FILM', 'HOTEL_ROOM', 'PREPAY_DAOZONG_YIMEI',
          'PHF_GOODS', 'MPOI_MOVIE', 'PRODUCT', 'SPU_SUPER_DEAL'
      )
)

SELECT gid,uid, iid, label, dtype, click_seq
FROM (
    SELECT * FROM click_head     WHERE rn <= 50000
    UNION ALL
    SELECT * FROM click_mid      WHERE rn <= 30000
)
""")

from pyspark.sql import functions as F

# ============================================================
# Step 1: 从 iid 列提取 (dtype, iid) 
# ============================================================

df_iid = df.select(
    F.col("dtype"),
    F.col("iid")
)

# ============================================================
# Step 2: 从 click_seq 炸开，解析出 (dtype, iid)
# ============================================================

df_seq = (
    df.select(F.col("click_seq"))
    .filter(F.col("click_seq").isNotNull() & (F.col("click_seq") != ""))
    # 先按逗号切分，得到 ["POI_GROUP-746904929", "DEAL_GROUP-917772056", ...]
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

 
df111 = spark.read.orc('viewfs://hadoop-meituan/user/hadoop-recsys/huoshijie/ba_dealrank_test.db/dwd_multi_dtype_multimodal_embedding_infer_sample_refresh/20260329/*.orc')
df222 = spark.read.orc('viewfs://hadoop-meituan/zw01nn09/warehouse/ba_dealrank_test.db/dwd_multi_dtype_multimodal_embedding_infer_sample/dt=20260326/part*')
df333 = spark.read.parquet('viewfs://hadoop-meituan/user/hadoop-recsys/huoshijie/ba_dealrank_test.db/dwd_multi_dtype_multimodal_embedding_infer_sample_refresh_explude/20260405/*.parquet')
df111.createOrReplaceTempView('feature_1')
df222.createOrReplaceTempView('feature_2')
df333.createOrReplaceTempView('feature_3')

df_feature = spark.sql("""
select f.*
from(
    SELECT * from feature_1
    union all
    select *, '1' as dt from feature_2
    union all
    select * from feature_3) as f
    join
    test_data as t
    on f.id = t.iid and f.feed_dtype = t.dtype
    
""")

df_feature.repartition(50).write.mode('overwrite').parquet('viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/label/hitrate/click/all_items')

df.repartition(10).write.mode('overwrite').parquet('viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/label/hitrate/click/data')
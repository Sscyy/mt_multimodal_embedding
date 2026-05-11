import spark_util

spark = spark_util.get_sparkSession()

FEATURE_DT = '20260505'

# I2I 唯一 item
df_i2i = spark.read.parquet(
    'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/i2i/i2i_dataset'
)
df_items = df_i2i.selectExpr('dtype_a AS dtype', 'iid_a AS iid') \
    .union(df_i2i.selectExpr('dtype_b AS dtype', 'iid_b AS iid')) \
    .distinct()
df_items.createOrReplaceTempView('i2i_items')

df_feature = spark.sql(f"""
    SELECT id, feed_dtype FROM ba_dealrank_test.dwd_multi_dtype_multimodal_embedding_feature_data
    WHERE dt = '{FEATURE_DT}'
""")
df_feature.createOrReplaceTempView('feature')

# 按 dtype 统计：总量、关联到的、未关联到的
spark.sql("""
    SELECT
        t.dtype,
        COUNT(*)                            AS total,
        COUNT(f.id)                         AS matched,
        COUNT(*) - COUNT(f.id)              AS unmatched,
        ROUND(COUNT(f.id) / COUNT(*), 4)    AS match_rate
    FROM i2i_items t
    LEFT JOIN feature f ON t.iid = f.id AND t.dtype = f.feed_dtype
    GROUP BY t.dtype
    ORDER BY total DESC
""").show(50, truncate=False)

# 未关联的 item 样本（每个 dtype 取前5条，便于排查）
spark.sql("""
    SELECT t.dtype, t.iid
    FROM i2i_items t
    LEFT JOIN feature f ON t.iid = f.id AND t.dtype = f.feed_dtype
    WHERE f.id IS NULL
""").groupBy('dtype').agg({'iid': 'count'}).withColumnRenamed('count(iid)', 'unmatched_count') \
    .orderBy('unmatched_count', ascending=False) \
    .show(50, truncate=False)

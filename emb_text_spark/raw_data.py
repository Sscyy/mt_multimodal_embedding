import spark_util

spark = spark_util.get_sparkSession()

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
DT = '20260412'

# ─────────────────────────────────────────────
# Step 1: 读取训练样本表
#   - POI_WAIMAI -> SKU_WAIMAI
#   - 新增 pic_id: 原 POI_WAIMAI 取 poi_id，其他取 item_id
# ─────────────────────────────────────────────
df = spark.sql("""
    SELECT
        *,
        CASE
            WHEN feed_dtype = 'POI_WAIMAI' THEN poi_id
            ELSE item_id
        END AS pic_id,
        CASE
            WHEN feed_dtype = 'POI_WAIMAI' THEN 'SKU_WAIMAI'
            ELSE feed_dtype
        END AS feed_dtype_new
    FROM ba_dealrank.dwd_guess_multimodal_embedding_train_sample_v1
""")
df.createOrReplaceTempView('v_sample')


# ─────────────────────────────────────────────
# Step 2: 读取特征表（取指定 dt 分区）
# ─────────────────────────────────────────────
df1 = spark.sql(f"""
    SELECT *
    FROM ba_dealrank.dwd_multi_dtype_multimodal_embedding_feature_data
    WHERE dt = '20260412'
""")
df1.createOrReplaceTempView('v_feature')

# ─────────────────────────────────────────────
# Step 3: inner join，取特征表所有字段
# ─────────────────────────────────────────────
df = spark.sql("""
    SELECT f.*,s.pic_id
    FROM v_sample s
    INNER JOIN v_feature f
        ON s.item_id  = f.id
       AND s.feed_dtype = f.feed_dtype
""")

out_path = "viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/mllm_data_test/train_sample_v2"

df.write.mode('overwrite').parquet(out_path)
import spark_util

spark = spark_util.get_sparkSession()


DT = '20260412'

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


df1 = spark.sql(f"""
    SELECT *
    FROM ba_dealrank.dwd_multi_dtype_multimodal_embedding_feature_data
    WHERE dt = '20260412'
""")
df1.createOrReplaceTempView('v_feature')



df = spark.sql("""
    SELECT f.*,s.pic_id
    FROM v_sample s
    INNER JOIN v_feature f
        ON s.item_id  = f.id
       AND s.feed_dtype_new = f.feed_dtype
""")

out_path = "viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/mllm_data_test/train_sample_v2"

df.write.mode('overwrite').parquet(out_path)
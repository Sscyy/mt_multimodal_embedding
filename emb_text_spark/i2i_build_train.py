import spark_util

spark = spark_util.get_sparkSession()

I2I_DATASET = 'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/i2i/i2i_dataset'
I2I_CONTENT = 'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/i2i/i2i_content'
# OUTPUT_HDFS = 'file:///mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/mllm_data_test/I2I_data'
OUTPUT_HDFS = 'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/i2i/i2i_data'

spark.read.parquet(I2I_DATASET).createOrReplaceTempView('pairs')
spark.read.parquet(I2I_CONTENT) \
    .dropDuplicates(['item_id', 'feed_dtype']) \
    .createOrReplaceTempView('content')

df = spark.sql("""
    SELECT
        p.weighted_score,
        a.item_id       AS item_id_a,
        a.feed_dtype    AS feed_dtype_a,
        a.content       AS content_a,
        a.picture       AS picture_a,
        b.item_id       AS item_id_b,
        b.feed_dtype    AS feed_dtype_b,
        b.content       AS content_b,
        b.picture       AS picture_b
    FROM pairs p
    JOIN content a ON p.iid_a = a.item_id AND p.dtype_a = a.feed_dtype
    JOIN content b ON p.iid_b = b.item_id AND p.dtype_b = b.feed_dtype
""")

df.write.mode('overwrite').parquet(OUTPUT_HDFS)
print(f"[INFO] 已写出到: {OUTPUT_HDFS}")

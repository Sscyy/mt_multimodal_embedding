import util

spark = util.get_sparkSession()

# ============================================================
# 从加权共现统计表过滤，生成最终 I2I 正样本数据集
#   过滤条件：weighted_score >= 15
#   双向展开：(A, B) 和 (B, A) 都保留
# ============================================================

df_weighted = spark.read.parquet(
    'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/i2i/weighted_cooccur_stats'
)

df_weighted.createOrReplaceTempView('weighted_cooccur')

df_i2i = spark.sql("""
SELECT dtype_a, iid_a, dtype_b, iid_b, weighted_score
FROM weighted_cooccur
WHERE weighted_score >= 15
""")

total = df_i2i.count()
print(f"[INFO] I2I 正样本总数（双向）: {total}")

df_i2i.write.mode('overwrite').parquet(
    'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/i2i/i2i_dataset'
)

print("[INFO] I2I 数据集已写出")

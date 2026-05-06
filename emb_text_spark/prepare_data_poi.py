import spark_util
import prompts
import prompts_ntp
from pyspark.sql.functions import col, struct, when

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
OUTPUT_HDFS = 'file:///mnt/dolphinfs/hdd_pool/docker/user/hadoop-ba-dealrank/suchenyan/emb_infer_data/preprocessed_data/last_poi_waimai'

ACTIVE_DTYPE = 'POI_WAIMAI'  # 直接硬编码，不再作为变量引用

# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

spark = spark_util.get_sparkSession()

# ── 注册三个外部数据源为临时视图 ──
spark.read.orc(
    'viewfs://hadoop-meituan/user/hadoop-recsys/huoshijie/ba_dealrank_test.db/dwd_multi_dtype_multimodal_embedding_infer_sample_refresh/20260329/*.orc'
).createOrReplaceTempView('ext1')

spark.read.orc(
    'viewfs://hadoop-meituan/zw01nn09/warehouse/ba_dealrank_test.db/dwd_multi_dtype_multimodal_embedding_infer_sample/dt=20260326/part*'
).createOrReplaceTempView('ext2')

spark.read.parquet(
    'viewfs://hadoop-meituan/user/hadoop-recsys/huoshijie/ba_dealrank_test.db/dwd_multi_dtype_multimodal_embedding_infer_sample_refresh_explude/20260405/*.parquet'
).createOrReplaceTempView('ext3')

# ── 用 SQL 完成：主表过滤 dtype + LEFT ANTI JOIN 排除已有 id ──
data = spark.sql("""
    SELECT m.*
    FROM ba_dealrank_test.dwd_multi_dtype_multimodal_embedding_feature_data_test AS m
    LEFT ANTI JOIN (
        SELECT id FROM ext1 WHERE feed_dtype = 'POI_WAIMAI'
        UNION ALL
        SELECT id FROM ext2 WHERE feed_dtype = 'POI_WAIMAI'
        UNION ALL
        SELECT id FROM ext3 WHERE feed_dtype = 'POI_WAIMAI'
    ) AS exc
    ON m.feed_item_id = exc.id
""")

# ── 构建 prompt（UDF 必须通过 DataFrame API 调用） ──
row = struct(*[col(c) for c in data.columns])
d = col('feed_dtype')

data = data.withColumn('content',     when(d == 'POI_WAIMAI', prompts.template_poi(row)))
data = data.withColumn('ntp_content', when(d == 'POI_WAIMAI', prompts_ntp.ntp_template_poi(row)))

# ── 过滤空 content / ntp_content ──
data = data.filter(
    col('content').isNotNull()     & (col('content')     != '') &
    col('ntp_content').isNotNull() & (col('ntp_content') != '')
)

# ── 只保留下游推理需要的列 ──
data = data.select(
    col('feed_item_id').alias('item_id'),
    col('feed_dtype'),
    col('content'),
    # col('ntp_content'),
    # col('picture'),
    # col('pic_id')
)

# ── 写回 ──
data.write.mode('overwrite').parquet(OUTPUT_HDFS)

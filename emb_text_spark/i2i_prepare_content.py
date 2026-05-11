import spark_util
import prompts
from pyspark.sql.functions import col, struct, when

spark = spark_util.get_sparkSession()

FEATURE_DT = '20260505'
OUTPUT_HDFS = 'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/i2i/i2i_content'

df_i2i = spark.read.parquet(
    'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/i2i/i2i_dataset'
)

df_items = df_i2i.selectExpr('dtype_a AS dtype', 'iid_a AS iid') \
    .union(df_i2i.selectExpr('dtype_b AS dtype', 'iid_b AS iid')) \
    .distinct()
df_items.createOrReplaceTempView('i2i_items')

spark.sql(f"""
    SELECT * FROM ba_dealrank_test.dwd_multi_dtype_multimodal_embedding_feature_data
    WHERE dt = '{FEATURE_DT}'
""").createOrReplaceTempView('feature')

df_joined = spark.sql("""
    SELECT f.*
    FROM i2i_items t
    JOIN feature f ON t.iid = f.id AND t.dtype = f.feed_dtype
""")

row = struct(*[col(c) for c in df_joined.columns])
d   = col('feed_dtype')

df_joined.withColumn('content',
    when(d.isin('POI_WAIMAI','POI_GROUP', 'POI_HOTEL2', 'POI_XIUYU', 'POI_LVYOU',
                'POI_HOTEL_OVERSEA', 'POI_BNB', 'MPOI_MOVIE'),  prompts.template_poi(row))
    .when(d == 'SKU_WAIMAI',           prompts.template_sku_waimai(row))
    .when(d == 'DEAL_GROUP',           prompts.template_deal(row))
    .when(d == 'FILM',                 prompts.template_film(row))
    .when(d == 'PRODUCT',              prompts.template_product(row))
    .when(d == 'PREPAY_DAOZONG_YIMEI', prompts.template_prepay_daozong_yimei(row))
    .when(d == 'SKU_SHANGOU',          prompts.template_sku_shangou(row))
    .when(d == 'SPU_ZHOUBIANYOU',      prompts.template_spu_zhoubianyou(row))
    .when(d == 'SKU_LINGSHOU',         prompts.template_sku_lingshou(row))
    .when(d == 'SPU_SUPER_DEAL',       prompts.template_spu_super_deal(row))
    .when(d == 'SKU_YIYAO',            prompts.template_sku_yiyao(row))
    .when(d == 'PHF_SPU',              prompts.template_phf_spu(row))
    .when(d == 'COUPONS_WAIMAI',       prompts.template_coupons_waimai(row))
    .when(d == 'HOTEL_ROOM',           prompts.template_hotel_room(row))
).filter(
    col('content').isNotNull() & (col('content') != '')
).select(
    col('id').alias('item_id'),
    col('feed_dtype'),
    col('content'),
    col('picture'),
).write.mode('overwrite').parquet(OUTPUT_HDFS)

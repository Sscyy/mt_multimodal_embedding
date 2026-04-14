import spark_util
import prompts
from pyspark.sql.functions import col, struct, when

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
DT = '20260331'
OUTPUT_HDFS = 'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/label/hitrate/order/all_items_preprocess'

# DATA_SQL = f"""
#     SELECT *
#     from `parquet`.`viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/label/hitrate/click/all_items`
# """

# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

spark = spark_util.get_sparkSession()

# data = spark.sql(DATA_SQL)

data = spark.read.parquet('viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/uni_multi_emb_test_data/label/hitrate/order/all_items/*.parquet')

# 每行作为 struct 传入对应 dtype 的 UDF
row = struct(*[col(c) for c in data.columns])
d = col('feed_dtype')

data = data.withColumn('content',
    when(d.isin('POI_GROUP', 'POI_HOTEL2', 'POI_XIUYU', 'POI_LVYOU',
                'POI_HOTEL_OVERSEA', 'POI_BNB', 'MPOI_MOVIE'),  prompts.template_poi(row))
    .when(d == 'POI_WAIMAI',            prompts.template_poi_waimai(row))
    .when(d == 'SKU_WAIMAI',            prompts.template_sku_waimai(row))
    .when(d == 'DEAL_GROUP',            prompts.template_deal(row))
    .when(d == 'FILM',                  prompts.template_film(row))
    .when(d == 'PRODUCT',               prompts.template_product(row))
    .when(d == 'PREPAY_DAOZONG_YIMEI',  prompts.template_prepay_daozong_yimei(row))
    .when(d == 'SKU_SHANGOU',           prompts.template_sku_shangou(row))
    .when(d == 'SPU_ZHOUBIANYOU',       prompts.template_spu_zhoubianyou(row))
    .when(d == 'SKU_LINGSHOU',          prompts.template_sku_lingshou(row))
    .when(d == 'SPU_SUPER_DEAL',        prompts.template_spu_super_deal(row))
    .when(d == 'SKU_YIYAO',             prompts.template_sku_yiyao(row))
    .when(d == 'PHF_SPU',               prompts.template_phf_spu(row))
    .when(d == 'COUPONS_WAIMAI',        prompts.template_coupons_waimai(row))
    .when(d == 'HOTEL_ROOM',            prompts.template_hotel_room(row))
)

# 过滤空 content（未知 dtype 或模板结果为空）
data = data.filter(col('content').isNotNull() & (col('content') != ''))

# 只保留下游推理需要的列，id 重命名为 item_id
data = data.select(
    col('id').alias('item_id'),
    col('feed_dtype'),
    col('content'),
    col('picture')
)

# 写回 
data.repartition(10).write.mode('overwrite').parquet(OUTPUT_HDFS)


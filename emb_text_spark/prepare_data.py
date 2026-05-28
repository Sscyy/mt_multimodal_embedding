import spark_util
import prompts
import prompts_ntp
from pyspark.sql.functions import col, struct, when

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
OUTPUT_HDFS = 'viewfs://hadoop-meituan/user/hadoop-recsys/suchenyan/emb_infer_data/preprocessed_data/infer_v2'

DATA_SQL = """
select f.*
from 
(SELECT * FROM ba_dealrank_test.dwd_multi_dtype_multimodal_embedding_feature_data where dt = '20260505') as f
join
(    SELECT feed_item_id AS id, feed_dtype
    FROM ba_dealrank.gr_dwb_guess_item_vcop
    WHERE dt in ('20260505', '20251105')
    group by feed_item_id, feed_dtype ) as e
on f.id = e.id and f.feed_dtype = e.feed_dtype
"""

# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

spark = spark_util.get_sparkSession()

data = spark.sql(DATA_SQL)

# 每行作为 struct 传入对应 dtype 的 UDF
row = struct(*[col(c) for c in data.columns])
d = col('feed_dtype')

# 对比学习文本特征
data = data.withColumn('content',
    when(d.isin('POI_WAIMAI','POI_GROUP', 'POI_HOTEL2', 'POI_XIUYU', 'POI_LVYOU',
                'POI_HOTEL_OVERSEA', 'POI_BNB', 'MPOI_MOVIE'),  prompts.template_poi(row))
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

# NTP 文本特征
# data = data.withColumn('ntp_content',
#     when(d.isin('POI_WAIMAI', 'POI_GROUP', 'POI_HOTEL2', 'POI_XIUYU', 'POI_LVYOU',
#                 'POI_HOTEL_OVERSEA', 'POI_BNB', 'MPOI_MOVIE'),  prompts_ntp.ntp_template_poi(row))
#     .when(d == 'SKU_WAIMAI',            prompts_ntp.ntp_template_sku_waimai(row))
#     .when(d == 'DEAL_GROUP',            prompts_ntp.ntp_template_deal(row))
#     .when(d == 'FILM',                  prompts_ntp.ntp_template_film(row))
#     .when(d == 'PRODUCT',               prompts_ntp.ntp_template_product(row))
#     .when(d == 'PREPAY_DAOZONG_YIMEI',  prompts_ntp.ntp_template_prepay_daozong_yimei(row))
#     .when(d == 'SKU_SHANGOU',           prompts_ntp.ntp_template_sku_shangou(row))
#     .when(d == 'SPU_ZHOUBIANYOU',       prompts_ntp.ntp_template_spu_zhoubianyou(row))
#     .when(d == 'SKU_LINGSHOU',          prompts_ntp.ntp_template_sku_lingshou(row))
#     .when(d == 'SPU_SUPER_DEAL',        prompts_ntp.ntp_template_spu_super_deal(row))
#     .when(d == 'SKU_YIYAO',             prompts_ntp.ntp_template_sku_yiyao(row))
#     .when(d == 'PHF_SPU',               prompts_ntp.ntp_template_phf_spu(row))
#     .when(d == 'COUPONS_WAIMAI',        prompts_ntp.ntp_template_coupons_waimai(row))
#     .when(d == 'HOTEL_ROOM',            prompts_ntp.ntp_template_hotel_room(row))
# )

# 过滤空 content / ntp_content（未知 dtype 或模板结果为空）
data = data.filter(
    col('content').isNotNull() & (col('content') != '')
    #col('ntp_content').isNotNull() & (col('ntp_content') != '')
)

# 只保留下游推理需要的列
data = data.select(
    col('id').alias('item_id'),
    col('feed_dtype'),
    col('content'),
    #col('ntp_content'),
    col('picture'),
    # col('pic_id')
)

# 写回
data.repartition(4000).write.mode('overwrite').parquet(OUTPUT_HDFS)

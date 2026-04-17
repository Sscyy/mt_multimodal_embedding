from pyspark.sql.functions import udf
from pyspark.sql.types import StringType


def _s(v):
    """将 None / 空字符串统一替换为空串"""
    if v is None or v == '':
        return ''
    return str(v)


def _loc(first_city, second_city, third_city, address='', barea=''):
    parts = [_s(first_city), _s(second_city), _s(third_city)]
    parts = [p for p in parts if p]
    loc = ''.join(parts)
    if _s(address):
        loc = loc + _s(address) if loc else _s(address)
    if _s(barea):
        loc += f"（{_s(barea)}商圈）" if loc else f"{_s(barea)}商圈"
    return loc


# ─────────────────────────────────────────────────────────────────────────────
# NTP 模板设计原则：
#   只使用「业务属性」+「位置信息」+「实体标识」三类字段
#   刻意不用 introduction / category / title / 统计字段
#
# 输出格式：问答对
#   Q：feed_dtype 含义？A：业务归属 + 业务边界说明
#   Q：商品名是什么？A：xxx
#   Q：品牌是什么？A：xxx（有则加）
#   Q：地理位置在哪里？A：xxx（有位置字段则加）
# ─────────────────────────────────────────────────────────────────────────────


def template_of_ntp(dtype):
    if dtype in ['POI_GROUP', 'POI_HOTEL2', 'POI_XIUYU', 'POI_LVYOU',
                 'POI_HOTEL_OVERSEA', 'POI_BNB', 'MPOI_MOVIE']:
        return ntp_template_poi

    if dtype == 'POI_WAIMAI':
        return ntp_template_poi_waimai

    if dtype == 'SKU_WAIMAI':
        return ntp_template_sku_waimai

    if dtype == 'DEAL_GROUP':
        return ntp_template_deal

    if dtype == 'FILM':
        return ntp_template_film

    if dtype == 'PRODUCT':
        return ntp_template_product

    if dtype == 'PREPAY_DAOZONG_YIMEI':
        return ntp_template_prepay_daozong_yimei

    if dtype == 'SKU_SHANGOU':
        return ntp_template_sku_shangou

    if dtype == 'SPU_ZHOUBIANYOU':
        return ntp_template_spu_zhoubianyou

    if dtype == 'SKU_LINGSHOU':
        return ntp_template_sku_lingshou

    if dtype == 'SPU_SUPER_DEAL':
        return ntp_template_spu_super_deal

    if dtype == 'SKU_YIYAO':
        return ntp_template_sku_yiyao

    if dtype == 'PHF_SPU':
        return ntp_template_phf_spu

    if dtype == 'COUPONS_WAIMAI':
        return ntp_template_coupons_waimai

    if dtype == 'HOTEL_ROOM':
        return ntp_template_hotel_room

    raise ValueError(f"Unknown dtype: {dtype}")


# ─────────────────────────────────────────────────────────────────────────────
# POI 到店类（POI_GROUP / POI_HOTEL2 / POI_XIUYU / POI_LVYOU /
#              POI_HOTEL_OVERSEA / POI_BNB / MPOI_MOVIE）
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_poi(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务。",
        f"这件商品的名字是什么？\t{_s(r.name)}。",
        f"这件商品的品牌是什么？\t{_s(r.brand_name)}。",
    ]
    loc = _loc(r.first_city_name, r.second_city_name, r.third_city_name,
               r.address, r.barea_name)
    if loc:
        qa_pairs.append(f"这个商品的地理位置在哪里？\t当前商品位于{loc}。")
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# POI_WAIMAI 外卖门店
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_poi_waimai(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务。",
        f"这件商品的名字是什么？\t{_s(r.name)}。",
        f"这件商品的品牌是什么？\t{_s(r.brand_name)}。",
    ]
    loc = _loc(r.first_city_name, r.second_city_name, r.third_city_name,
               r.address, r.barea_name)
    if loc:
        qa_pairs.append(f"这个商品的地理位置在哪里？\t当前商品位于{loc}。")
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# SKU_WAIMAI 外卖单品
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_sku_waimai(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务。",
        f"这件商品的名字是什么？\t{_s(r.name)}。",
        f"这件商品的品牌是什么？\t{_s(r.brand_name)}。",
        f"这件商品所属的门店是哪个？\t{_s(r.poi_name)}。",
    ]
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# DEAL_GROUP 团购券
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_deal(r):
    bu = r.bu_name
    if bu == '境内度假事业部':
        qa_pairs = [
            f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是周边游场景下的团购商品。",
            f"这件商品的名字是什么？\t{_s(r.title)}。",
            f"这件商品的品牌是什么？\t{_s(r.brand_name)}。",
        ]
        loc = _loc(r.city_name, '', '')
        if loc:
            qa_pairs.append(f"这个商品的地理位置在哪里？\t当前商品位于{loc}。")
        return "|||".join(qa_pairs)

    if bu == '到餐事业部':
        qa_pairs = [
            f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是到店餐饮场景下的团购商品。",
            f"这件商品的名字是什么？\t{_s(r.title)}。",
            f"这件商品的品牌是什么？\t{_s(r.brand_name)}。",
        ]
        loc = _loc(r.first_city_name, r.second_city_name, r.third_city_name)
        if loc:
            qa_pairs.append(f"这个商品的地理位置在哪里？\t当前商品位于{loc}。")
        return "|||".join(qa_pairs)

    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是本地生活场景下的团购商品。",
        f"这件商品的名字是什么？\t{_s(r.title)}。",
        f"这件商品的品牌是什么？\t{_s(r.brand_name)}。",
    ]
    loc = _loc(r.first_city_name, r.second_city_name, r.third_city_name)
    if loc:
        qa_pairs.append(f"这个商品的地理位置在哪里？\t当前商品位于{loc}。")
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# FILM 电影
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_film(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是娱乐票务场景下的电影商品。",
        f"这件商品的名字是什么？\t{_s(r.name)}。",
    ]
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# PRODUCT 商品
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_product(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bu_name)}业务。",
        f"这件商品的名字是什么？\t{_s(r.product_name)}。",
    ]
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# PREPAY_DAOZONG_YIMEI 预付到综 / 医美
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_prepay_daozong_yimei(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是生活服务或医美场景下的预付商品。",
        f"这件商品的名字是什么？\t{_s(r.product_name)}。",
    ]
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# SKU_SHANGOU 闪购即时零售
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_sku_shangou(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是即时零售场景下的商品。",
        f"这件商品的名字是什么？\t{_s(r.product_name)}。",
        f"这件商品的品牌是什么？\t{_s(r.origin_brand_name)}。",
        f"这件商品所属的门店是哪个？\t{_s(r.poi_name)}（蜂窝：{_s(r.poi_aor_name)}）。",
    ]
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# SPU_ZHOUBIANYOU 周边游
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_spu_zhoubianyou(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是旅游服务场景下的周边游商品。",
        f"这件商品的名字是什么？\t{_s(r.spu_short_title)}，完整标题是：{_s(r.spu_title)}）。",
    ]
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# SKU_LINGSHOU 小象超市零售
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_sku_lingshou(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是线上超市零售场景下的商品。",
        f"这件商品的名字是什么？\t{_s(r.sku_name)}。",
        f"这件商品的品牌是什么？\t{_s(r.brand_name)}。",
    ]
    loc = _loc(r.mt_city_name, '', '')
    if loc:
        qa_pairs.append(f"这个商品的地理位置在哪里？\t当前商品配送城市为{loc}。")
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# SPU_SUPER_DEAL 酒店特价房
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_spu_super_deal(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是酒店特价场景下的特价房商品。",
        f"这件商品的名字是什么？\t{_s(r.spu_title)}。",
    ]
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# SKU_YIYAO 医药
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_sku_yiyao(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是即时医药配送场景下的药品。",
        f"这件商品的名字是什么？\t{_s(r.product_name)}。",
        f"这件商品的品牌是什么？\t{_s(r.brand_name)}。",
        f"这件商品所属的门店是哪个？\t{_s(r.poi_name)}（蜂窝：{_s(r.aor_name)}）。",
    ]
    loc = _loc(r.city_name, '', '')
    if loc:
        qa_pairs.append(f"这个商品的地理位置在哪里？\t当前商品位于{loc}。")
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# PHF_SPU 拼好饭外卖 SPU
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_phf_spu(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是低价外卖拼单场景下的团购SPU。",
        f"这件商品的名字是什么？\t{_s(r.spu_name)}。",
        f"这件商品的提供商家是哪个？\t{_s(r.wm_poi_name)}。",
    ]
    loc = _loc(r.first_city_name, r.second_city_name, r.third_city_name)
    if loc:
        qa_pairs.append(f"这个商品的地理位置在哪里？\t当前商品位于{loc}。")
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# COUPONS_WAIMAI 外卖优惠券
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_coupons_waimai(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是外卖优惠券。",
        f"这件商品的名字是什么？\t{_s(r.item_name)}。",
    ]
    return "|||".join(qa_pairs)


# ─────────────────────────────────────────────────────────────────────────────
# HOTEL_ROOM 酒店房型
# ─────────────────────────────────────────────────────────────────────────────
@udf(returnType=StringType())
def ntp_template_hotel_room(r):
    qa_pairs = [
        f"这个商品的feed_dtype是什么含义？\t当前商品的feed_dtype是{_s(r.feed_dtype)}，它属于{_s(r.bg_name)}部门，属于{_s(r.bu_name)}业务，是酒店住宿场景下的房型商品。",
        f"这件商品的名字是什么？\t{_s(r.name)}。",
        f"这件商品的品牌是什么？\t{_s(r.brand_name)}。",
    ]
    return "|||".join(qa_pairs)

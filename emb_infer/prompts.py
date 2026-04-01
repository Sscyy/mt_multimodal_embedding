def _s(v):
    """将 None / 空字符串统一替换为 '未知'，避免模板中出现 None 字样"""
    if v is None or v == '':
        return '未知'
    return str(v)


def template_of(dtype):
    if dtype in ['POI_GROUP', 'POI_HOTEL2', 'POI_XIUYU', 'POI_LVYOU', 'POI_HOTEL_OVERSEA', 'POI_BNB', 'MPOI_MOVIE']:
        return template_poi

    if dtype in ['POI_WAIMAI']:
        return template_poi_waimai

    if dtype in ['SKU_WAIMAI']:
        return template_sku_waimai

    if dtype in ['DEAL_GROUP']:
        return template_deal

    if dtype in ['FILM']:
        return template_film

    if dtype in ['PRODUCT']:
        return template_product

    if dtype in ['PREPAY_DAOZONG_YIMEI']:
        return template_prepay_daozong_yimei

    if dtype in ['SKU_SHANGOU']:
        return template_sku_shangou

    if dtype in ['SPU_ZHOUBIANYOU']:
        return template_spu_zhoubianyou

    if dtype in ['SKU_LINGSHOU']:
        return template_sku_lingshou

    if dtype in ['SPU_SUPER_DEAL']:
        return template_spu_super_deal

    if dtype in ['SKU_YIYAO']:
        return template_sku_yiyao

    if dtype in ['PHF_SPU']:
        return template_phf_spu

    if dtype in ['COUPONS_WAIMAI']:
        return template_coupons_waimai

    if dtype in ['HOTEL_ROOM']:
        return template_hotel_room

    raise ValueError(f"Unknown dtype: {dtype}")


def template_poi(r):
    return (
        f"为推荐目的描述一个本地服务商家：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商家，名为{_s(r.get('name'))}，位于{_s(r.get('address'))}，属于{_s(r.get('barea_name'))}商圈。"
        f"在{_s(r.get('third_city_name'))}、{_s(r.get('second_city_name'))}、{_s(r.get('first_city_name'))}（坐标：{_s(r.get('latitude'))}，{_s(r.get('longitude'))}，geohash5：{_s(r.get('geohash5'))}，geohash6：{_s(r.get('geohash6'))}）。"
        f"它属于类别：{_s(r.get('unified_first_cate_name'))}、{_s(r.get('unified_second_cate_name'))}、{_s(r.get('unified_third_cate_name'))}、{_s(r.get('unified_fourth_cate_name'))}，"
        f"基本类目为{_s(r.get('unified_cate_name'))}。"
        f"商品的品牌为{_s(r.get('brand_name'))}。"
        f"门店介绍：{_s(r.get('introduction'))}。风格：{_s(r.get('style'))}。人均消费价格：{_s(r.get('avg_price'))}。平均评分：{_s(r.get('avg_score'))}。"
    )


def template_poi_waimai(r):
    return (
        f"为推荐目的描述一个外卖门店：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}门店，名为{_s(r.get('name'))}。"
        f"门店介绍：{_s(r.get('introduction'))}。"
    )


def template_sku_waimai(r):
    return (
        f"为推荐目的描述一个外卖商品：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商品，商品名为{_s(r.get('name'))}（SKU名称），品牌为{_s(r.get('brand_name'))}。"
        f"由商家{_s(r.get('poi_name'))}提供，规格为{_s(r.get('spec'))}。"
        f"它属于类别：{_s(r.get('unified_first_cate_name'))}、{_s(r.get('unified_second_cate_name'))}、{_s(r.get('unified_third_cate_name'))}、{_s(r.get('unified_fourth_cate_name'))}。"
        f"商品介绍：{_s(r.get('introduction'))}。"
    )


def template_deal(r):
    if r.get('bu_name') == '境内度假事业部':
        return template_deal_vacation(r)
    if r.get('bu_name') == '到餐事业部':
        return template_deal_daocan(r)
    return template_deal_daozong(r)


def template_deal_daocan(r):
    return (
        f"为推荐目的描述一个到餐商品：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商品，品牌为{_s(r.get('brand_name'))}，标题为{_s(r.get('title'))}，由商家{_s(r.get('mname'))}提供。"
        f"它属于类别：{_s(r.get('unified_first_cate_name'))}、{_s(r.get('unified_second_cate_name'))}、{_s(r.get('unified_third_cate_name'))}。"
        f"售价/美团价：{_s(r.get('mt_price'))}。"
    )


def template_deal_daozong(r):
    return (
        f"为推荐目的描述一个本地服务商品：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商品，品牌为{_s(r.get('brand_name'))}，标题为{_s(r.get('title'))}。"
        f"商品介绍：{_s(r.get('introduction'))}。"
        f"它属于类别：{_s(r.get('first_category_name'))}、{_s(r.get('second_category_name'))}、{_s(r.get('third_category_name'))}、{_s(r.get('fourth_category_name'))}（叶子节点：{_s(r.get('category_name'))}）。"
        f"售价/美团价：{_s(r.get('mt_price'))}。"
        f"坐标：{_s(r.get('latitude'))}，{_s(r.get('longitude'))}，geohash5：{_s(r.get('geohash5'))}，geohash6：{_s(r.get('geohash6'))}。"
    )


def template_deal_vacation(r):
    return (
        f"为推荐目的描述一个周边游的商品："
        f"供给类型为{_s(r.get('dtype'))}。"
        f"这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商品，品牌为{_s(r.get('brand_name'))}，标题为{_s(r.get('title'))}，由商家{_s(r.get('mname'))}提供。"
        f"商品所在城市为{_s(r.get('city_name'))}。"
        f"类别信息：{_s(r.get('category_name'))}，一级类目为{_s(r.get('first_cate_name'))}，二级类目为{_s(r.get('second_cate_name'))}，三级类目为{_s(r.get('third_cate_name'))}。"
        f"商品副标题为{_s(r.get('sub_title'))}。"
        f"售价/美团价：{_s(r.get('mt_price'))}，原价：{_s(r.get('origin_sell_price'))}。"
        f"近30天销量：{_s(r.get('day30_sale_cnt'))}。"
        f"平均评分：{_s(r.get('rating'))}。"
    )


def template_film(r):
    return (
        f"为推荐目的描述一部电影：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商品，电影名为{_s(r.get('name'))}（别名：{_s(r.get('filmalias'))}），类型为{_s(r.get('ticket_type'))}，标签包括{_s(r.get('cat'))}。"
        f"平均评分：{_s(r.get('avg_score'))}。"
    )


def template_product(r):
    return (
        f"为推荐目的描述一个商品：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bu_name'))}商品，名为{_s(r.get('product_name'))}，"
        f"属于类别：{_s(r.get('first_category_name'))}、{_s(r.get('second_category_name'))}、{_s(r.get('third_category_name'))}、{_s(r.get('fourth_category_name'))}（叶子节点：{_s(r.get('category_name'))}）。"
        f"商品介绍：{_s(r.get('introduction'))}。售卖价格：{_s(r.get('mt_price'))}。"
    )


def template_prepay_daozong_yimei(r):
    return (
        f"为推荐目的描述一个生活服务或医美服务商品：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商品，名为{_s(r.get('product_name'))}。"
        f"属于类别：{_s(r.get('first_category_name'))}、{_s(r.get('second_category_name'))}、{_s(r.get('third_category_name'))}、{_s(r.get('fourth_category_name'))}（叶子节点：{_s(r.get('category_name'))}）。"
        f"商品介绍：{_s(r.get('introduction'))}。美团价格：{_s(r.get('mt_price'))}。"
    )


def template_sku_shangou(r):
    return (
        f"为推荐目的描述一个即时零售商品：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商品，SKU名为{_s(r.get('product_name'))}（SPU名为{_s(r.get('spu_name'))}，商品SPU名为{_s(r.get('product_spu_name'))}）。"
        f"品牌为{_s(r.get('origin_brand_name'))}，规格为{_s(r.get('spec'))}。"
        f"该商品来自商家{_s(r.get('poi_name'))}（蜂窝名称：{_s(r.get('poi_aor_name'))}）。"
        f"属于类别：{_s(r.get('unified_first_cate_name'))}、{_s(r.get('unified_second_cate_name'))}、{_s(r.get('unified_third_cate_name'))}、{_s(r.get('unified_fourth_cate_name'))}。"
        f"价格信息：原价{_s(r.get('mt_price'))}。销售量：7天交易量{_s(r.get('sold_product_num_7d'))}。地理位置：纬度{_s(r.get('latitude'))}，经度{_s(r.get('longitude'))}，geohash5：{_s(r.get('geohash5'))}，geohash6：{_s(r.get('geohash6'))}。"
    )


def template_spu_zhoubianyou(r):
    return (
        f"为推荐目的描述一个旅游服务商品：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商品，短标题是{_s(r.get('spu_short_title'))}，标题为{_s(r.get('spu_title'))}。"
        f"价格：{_s(r.get('mt_price'))}。销量：{_s(r.get('poi_order_cnt'))}。"
    )


def template_sku_lingshou(r):
    return (
        f"为推荐目的描述一个小象超市商品：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商品，SKU名为{_s(r.get('sku_name'))}（SPU名为{_s(r.get('spu_name'))}），品牌为{_s(r.get('brand_name'))}，口味为{_s(r.get('taste'))}，规格为{_s(r.get('spec_actual'))}，副标题为{_s(r.get('sub_title'))}。"
        f"它属于类别：{_s(r.get('unified_first_cate_name'))}、{_s(r.get('unified_second_cate_name'))}、{_s(r.get('unified_third_cate_name'))}、{_s(r.get('unified_fourth_cate_name'))}（叶子节点：{_s(r.get('unified_cate_name'))}）。"
        f"价格信息：原价{_s(r.get('origin_sell_price'))}，近30天平均原价{_s(r.get('product_op_30days_avg'))}，实时售价{_s(r.get('realtime_sell_price'))}。"
        f"销售量：7天交易量{_s(r.get('sold_product_num_7d'))}，30天交易量{_s(r.get('sold_product_num_30d'))}。位于{_s(r.get('mt_city_name'))}（坐标：{_s(r.get('latitude'))}，{_s(r.get('longitude'))}，geohash5：{_s(r.get('geohash5'))}，geohash6：{_s(r.get('geohash6'))}）。"
    )


def template_spu_super_deal(r):
    return (
        f"为推荐目的描述一个酒店特价房：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商品，标题为{_s(r.get('spu_title'))}，美团价为{_s(r.get('mt_price'))}，总销量为{_s(r.get('total_sale_count'))}。"
    )


def template_sku_yiyao(r):
    return (
        f"为推荐目的描述一个药品：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}商品，品牌为{_s(r.get('brand_name'))}，SKU名为{_s(r.get('product_name'))}（SPU名为{_s(r.get('product_spu_name'))}）。"
        f"由商家{_s(r.get('poi_name'))}（蜂窝名称：{_s(r.get('aor_name'))}）提供。"
        f"它属于类别：{_s(r.get('first_category_name'))}、{_s(r.get('second_category_name'))}、{_s(r.get('third_category_name'))}。"
        f"价格：{_s(r.get('mt_price'))}。销售量：周销量{_s(r.get('day7_sale_cnt'))}，月销量{_s(r.get('day30_sale_cnt'))}。"
        f"位于{_s(r.get('city_name'))}（坐标：{_s(r.get('latitude'))}，{_s(r.get('longitude'))}，geohash5：{_s(r.get('geohash5'))}，geohash6：{_s(r.get('geohash6'))}）。"
    )


def template_phf_spu(r):
    return (
        f"为推荐目的描述一个低价外卖SPU：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}团购，名为{_s(r.get('spu_name'))}，由商家{_s(r.get('wm_poi_name'))}提供。"
        f"它属于类别：{_s(r.get('first_cate_name'))}、{_s(r.get('second_cate_name'))}、{_s(r.get('third_cate_name'))}。"
        f"最低价格：{_s(r.get('min_price'))}。位于{_s(r.get('first_city_name'))}、{_s(r.get('second_city_name'))}、{_s(r.get('third_city_name'))}（坐标：{_s(r.get('latitude'))}，{_s(r.get('longitude'))}，geohash5：{_s(r.get('geohash5'))}，geohash6：{_s(r.get('geohash6'))}）。"
    )


def template_coupons_waimai(r):
    return (
        f"为推荐目的描述一个外卖优惠券：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}优惠券，名为{_s(r.get('item_name'))}。"
        f"它属于类别：{_s(r.get('unified_first_cate_name'))}、{_s(r.get('unified_second_cate_name'))}、{_s(r.get('unified_third_cate_name'))}、{_s(r.get('unified_fourth_cate_name'))}。"
    )


def template_hotel_room(r):
    return (
        f"为推荐目的描述一个酒店房型：供给类型为{_s(r.get('dtype'))}。这是一个{_s(r.get('bg_name'))}的{_s(r.get('bu_name'))}房型，房型名称为{_s(r.get('name'))}，品牌为{_s(r.get('brand_name'))}。"
        f"最低价格：{_s(r.get('min_price'))}。平均评分：{_s(r.get('avg_score'))}。评分：{_s(r.get('rating'))}。近30天销量：{_s(r.get('sold_product_num_30d'))}。"
    )

"""
将 retrieval.py 输出的 results.json 渲染为 HTML 可视化页面。

用法：
    python emb_faiss/visualize.py \
        --input  emb_faiss/results/results.json \
        --output emb_faiss/results/results.html
"""

import json
import argparse
import re
from html import escape


# ─────────────────────────────────────────────
# URL 转换（来自 hope_easy_job/image_download/func.py）
# ─────────────────────────────────────────────

def urlReplace(url: str) -> str:
    if not url:
        return url
    if 'w.h/' in url:
        url = url.replace('w.h/', '')
    if 'download-image.sankuai.com' in url:
        return url
    elif not url.startswith('http'):
        return 'http://download-image.sankuai.com/ugcpic/' + url
    elif 'meituan.net' in url:
        url = re.sub(r'^https:', 'http:', url)
        return re.sub(r'[^/]+\.meituan\.net', 'download-image.sankuai.com', url)
    elif 'p.vip.sankuai.com' in url:
        url = re.sub(r'^https:', 'http:', url)
        return url.replace('p.vip.sankuai.com', 'download-image.sankuai.com')
    elif 'mtmos.com' in url:
        return url.replace('mtmos.com', 'mss.vip.sankuai.com')
    elif 'mss.sankuai.com' in url:
        return url.replace('mss.sankuai.com', 'mss.vip.sankuai.com')
    elif 's3plus.sankuai.com' in url:
        return url.replace('s3plus.sankuai.com', 's3plus.vip.sankuai.com')
    elif 'mss-shon.sankuai.com' in url:
        return url.replace('mss-shon.sankuai.com', 'mss-shon.vip.sankuai.com')
    elif 'sankuai.com' in url:
        url = re.sub(r'^https:', 'http:', url)
        return re.sub(r'[^/]+\.sankuai\.com', 'download-image.sankuai.com', url)
    return url


# ─────────────────────────────────────────────
# HTML 模板
# ─────────────────────────────────────────────

PAGE_TEMPLATE = """\
<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<title>Retrieval Visualization</title>
<style>
  body {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    background: #f5f5f5;
    margin: 0;
    padding: 20px;
  }}
  .query-block {{
    background: #fff;
    border-radius: 10px;
    box-shadow: 0 2px 8px rgba(0,0,0,.1);
    margin-bottom: 40px;
    padding: 20px 24px;
  }}
  .query-title {{
    font-size: 20px;
    font-weight: bold;
    color: #222;
    margin-bottom: 16px;
    padding-bottom: 8px;
    border-bottom: 2px solid #4a90e2;
  }}
  .hits-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
  }}
  .hit-card {{
    width: 160px;
    background: #fafafa;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .hit-img-wrap {{
    width: 160px;
    height: 160px;
    background: #ddd;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }}
  .hit-img-wrap img {{
    width: 160px;
    height: 160px;
    object-fit: cover;
  }}
  .no-img {{
    color: #999;
    font-size: 12px;
  }}
  .hit-info {{
    padding: 8px;
    font-size: 11px;
    color: #444;
    flex: 1;
    overflow: hidden;
  }}
  .hit-info .score {{
    font-size: 13px;
    font-weight: bold;
    color: #e05c00;
    margin-bottom: 4px;
  }}
  .hit-info .item-id {{
    color: #888;
    margin-bottom: 2px;
    word-break: break-all;
  }}
  .hit-info .feed-dtype {{
    display: inline-block;
    background: #4a90e2;
    color: #fff;
    border-radius: 4px;
    padding: 1px 6px;
    margin-bottom: 4px;
    font-size: 10px;
  }}
  .hit-info .content {{
    color: #555;
    line-height: 1.4;
    display: -webkit-box;
    -webkit-line-clamp: 4;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }}
  h1 {{
    font-size: 24px;
    margin-bottom: 30px;
    color: #333;
  }}
  /* 悬浮弹层 */
  #tooltip {{
    display: none;
    position: fixed;
    z-index: 9999;
    max-width: 400px;
    background: #333;
    color: #fff;
    font-size: 12px;
    line-height: 1.6;
    padding: 8px 12px;
    border-radius: 6px;
    pointer-events: none;
    white-space: pre-wrap;
    word-break: break-all;
    box-shadow: 0 4px 12px rgba(0,0,0,.3);
  }}
</style>
</head>
<body>
<div id="tooltip"></div>
<h1>🔍 Retrieval Visualization</h1>
{query_blocks}
<script>
  const tip = document.getElementById('tooltip');
  document.querySelectorAll('.content').forEach(el => {{
    el.addEventListener('mouseenter', e => {{
      tip.textContent = el.dataset.full;
      tip.style.display = 'block';
    }});
    el.addEventListener('mousemove', e => {{
      tip.style.left = (e.clientX + 14) + 'px';
      tip.style.top  = (e.clientY + 14) + 'px';
    }});
    el.addEventListener('mouseleave', () => {{
      tip.style.display = 'none';
    }});
  }});
</script>
</body>
</html>
"""

QUERY_BLOCK_TEMPLATE = """\
<div class="query-block">
  <div class="query-title">Query: {prompt}</div>
  <div class="hits-row">
    {hit_cards}
  </div>
</div>
"""

HIT_CARD_TEMPLATE = """\
<div class="hit-card">
  <div class="hit-img-wrap">
    {img_tag}
  </div>
  <div class="hit-info">
    <div class="score">score: {score:.4f}</div>
    <div class="item-id">ID: {item_id}</div>
    <div><span class="feed-dtype">{feed_dtype}</span></div>
    <div class="content" data-full="{content}">{content}</div>
  </div>
</div>
"""


# ─────────────────────────────────────────────
# 渲染
# ─────────────────────────────────────────────

def render(results: list) -> str:
    query_blocks = []

    for entry in results:
        prompt = escape(str(entry.get("prompt", "")))
        hits   = entry.get("hits", [])

        hit_cards = []
        for hit in hits:
            picture   = hit.get("picture")
            item_id   = escape(str(hit.get("item_id",   "")))
            feed_dtype = escape(str(hit.get("feed_dtype", "")))
            content   = escape(str(hit.get("content",   "") or ""))
            score     = float(hit.get("score", 0.0))

            if picture:
                picture = urlReplace(picture)
                img_tag = f'<img src="{escape(picture)}" alt="picture" loading="lazy">'
            else:
                img_tag = '<span class="no-img">无图片</span>'

            hit_cards.append(HIT_CARD_TEMPLATE.format(
                img_tag   = img_tag,
                score     = score,
                item_id   = item_id,
                feed_dtype = feed_dtype,
                content   = content,
            ))

        query_blocks.append(QUERY_BLOCK_TEMPLATE.format(
            prompt    = prompt,
            hit_cards = "\n    ".join(hit_cards),
        ))

    return PAGE_TEMPLATE.format(query_blocks="\n".join(query_blocks))


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  type=str, default="emb_faiss/results/results.json", help="输入 JSON 文件")
    parser.add_argument("--output", type=str, default="emb_faiss/results/results.html",  help="输出 HTML 文件")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        results = json.load(f)

    # 兼容单条（dict）和多条（list）两种格式
    if isinstance(results, dict):
        results = [results]

    html = render(results)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"HTML 已写入: {args.output}  ({len(results)} 条 query)")


if __name__ == "__main__":
    main()

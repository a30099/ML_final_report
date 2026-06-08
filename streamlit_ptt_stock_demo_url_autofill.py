from __future__ import annotations

import io
import re
from datetime import datetime, timedelta, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup

TAIPEI_TZ = ZoneInfo("Asia/Taipei")

MARKET_FEATURES = [
    "taiex_ret_1d_asof", "taiex_ret_5d_asof", "taiex_volatility_20d_asof",
    "sp500_ret_1d_asof", "sp500_ret_5d_asof", "sp500_volatility_20d_asof",
    "nasdaq_ret_1d_asof", "nasdaq_ret_5d_asof", "nasdaq_volatility_20d_asof",
    "sox_ret_1d_asof", "sox_ret_5d_asof", "sox_volatility_20d_asof",
    "tsm_adr_ret_1d_asof", "tsm_adr_ret_5d_asof", "tsm_adr_volatility_20d_asof",
]

SAMPLE_AUTHOR = "tooth9 (牙仙)"
SAMPLE_TITLE = "[請益] 還有人嚴格遵守資產配置嗎？"
SAMPLE_TIME = "Mon Jun  1 09:22:34 2026"
SAMPLE_CONTENT = """這兩個月美股台股漲翻天，而且是一直漲、天天漲，跌了隔天也馬上反彈回來

這二十年來好像沒有漲幅這麼猛跟持續這麼久的多頭

但是這對於有實施資產配置的人出現了一個問題，大家一定聽過「再平衡」

美股跟台股漲成這樣，一定會大幅脫離原本的比例

真的有人在這超級大多頭賣掉漲得過多的台股美股，改持有現金，或是買進非美或其他地
區的股票，甚至買進債券了嗎？

還是大家都在拚今年翻身？資產配置當成只會拖慢成長的速度？"""
SAMPLE_COMMENTS = """推 MorikonHase : 50 正二再平衡很ok啊 06/01 09:23
→ Stellvia    : 沒幾毛錢是要平衡啥 06/01 09:23
→ uv5566      : 窮人要配置什麼? 連億都沒有還要跟人家避險 06/01 09:24
推 YJM1106     : 每月都再平衡啊 薪水進來就換成股票 06/01 09:24
→ jjjj222     : 我感覺沒幾十億不需要搞這麼麻煩... 06/01 09:24
→ ntuegg      : 很嚴格啊 嚴格歐印 06/01 09:24
推 titay333    : 窮人不all in槓桿槓滿 還是去肛肛好吧 06/01 09:24
推 Gipmydanger : 我嚴格遵守分九個帳戶買台積電 06/01 09:24
→ NTUST       : 本來留的生活備用金如果不多那乾脆all in啊 06/01 09:25
→ NTUST       : 反正撐到下個月薪水就進來了 06/01 09:25
推 tf010714    : 我是賣掉拿去買黃金 06/01 09:25
推 fhill12     : 歐硬 06/01 09:26
推 hihi29      : 沒九位數 跟人搞啥再平衡 06/01 09:26
推 e04x8       : 我全身美債 06/01 09:27
→ WenliYang   : 破億前就是歐印正2 06/01 09:28
推 xninjax     : 正2就夠了，不需要其他拖油瓶 06/01 09:28
推 newvote     : 我全身都肥油 救命啊 06/01 09:28
推 kducky      : 我啊 台美各50%但只買不賣 06/01 09:29
推 brian040818 : 歐印 開槓 再歐印 根本不用留現金 06/01 09:29
推 apilove     : All in 只留生活費，不然落後大家太多 06/01 09:30
推 B7405       : 高股息每個月幫你在平衡 06/01 09:31
推 jeff22aa22  : 有喔 推文FOMO味開始出來了 06/01 09:31
→ z6081313    : 不管配置 就是滿倉 每天困霸數錢 06/01 09:32
→ loopdiuretic: 阿貓阿狗太多的沒這個煩惱吧 06/01 09:34
→ StarRoad    : 新資產配置：50%見綠就買，50%追高 06/01 09:34
噓 sanwan      : 我會配一些美債，供你參考 06/01 09:34
推 WhaleYu     : 槓上加槓一波爆富 06/01 09:34
推 dogalan     : 沒賣 但是可用新資金投入做再平衡 06/01 09:35
推 Haruna1998  : 100%平衡一次啊 06/01 09:36
噓 leadershit  : 手上一堆債券快守不住紀律了 06/01 09:37
推 johnnymay   : 我有快一半買債卷...... 06/01 09:37
→ rcf150cc    : 歐硬再歐硬 破產下輩子再來 06/01 09:38
推 jacky507143 : 剛開始買股票的時候看了一堆投資心法乖乖配etf 直 06/01 09:39
→ jacky507143 : 到去年才突然開竅意識到窮逼是不需要配置的 06/01 09:39
→ Kobe5210    : 就算要配置也是配股票 06/01 09:39
→ Kobe5210    : 中華電信都比美債強 06/01 09:39
→ whatyousay  : 有想啊，只是準備要買債的速度追不上大盤噴的速度就 06/01 09:40
→ whatyousay  : 是了 06/01 09:40
→ Kobe5210    : 想配置=不知道什麼股票會漲，多練練吧 06/01 09:40
推 onekoni     : 正二小正二奈米正二微米正二 四檔分散風險 06/01 09:40
推 furnaceh    : 沒有 06/01 09:41
噓 apple840622 : 窮人不信貸質押槓好槓滿來搭上這波熱潮乾脆退出股 06/01 09:43
→ apple840622 : 市算了 06/01 09:43
→ rabbit61677 : 我是不懂沒財富自由配什麼債券啦... 06/01 09:45
推 gabriel     : 嚴格歐印 捏住不准隨便下車 06/01 09:45
→ rabbit61677 : 人家買債是抗資產波動，還要拼資產翻倍的買債意義 06/01 09:46
→ qsc753      : 當然有 所以才會一直噴R 06/01 09:46
→ Kenhon      : 0 輸了睡公園 cc 06/01 09:46
→ fallinlove15: 用台積當避險阿 06/01 09:46
→ brian3639   : 的確 06/01 09:47
→ fallinlove15: 台積那麼死魚 又最有未來性 海外就用輝達避險 06/01 09:47
噓 shintrain   : 以後就不是億萬富翁了 是億兆富翁 06/01 09:47
推 southpeace  : 還好我都沒配置 06/01 09:48
推 tyce8ton    : 有啊不過我覺得交易的頻率不要太高，通常不會那麼 06/01 09:48
→ tyce8ton    : 快做 06/01 09:48
推 light61010  : 沒賣，但保守資產也沒少 06/01 09:50
推 j32072      : 5億以下都是歐印 06/01 09:50
推 air123      : 平衡什麼鬼早就給歐印了 06/01 09:50
推 y932987     : 7成0050 3成美債 質押的部分最近清光 06/01 09:51
→ skizard     : 我從十幾年前 資產配置就是all in 06/01 09:52"""


def parse_ptt_time(raw: str) -> datetime:
    raw = re.sub(r"\s+", " ", raw.strip())
    dt = datetime.strptime(raw, "%a %b %d %H:%M:%S %Y")
    return dt.replace(tzinfo=TAIPEI_TZ)


def parse_author_id(author_raw: str) -> str:
    return str(author_raw).split(" ", 1)[0].strip()


def parse_title(title: str) -> tuple[str, str, int]:
    title = str(title).strip()
    is_reply = int(title.startswith("Re:"))
    cleaned = re.sub(r"^Re:\s*", "", title)
    match = re.match(r"^\[(.+?)\]\s*(.*)$", cleaned)
    if match:
        return match.group(1).strip(), match.group(2).strip(), is_reply
    return "", cleaned, is_reply


def extract_stock_codes(text: str) -> str:
    codes = re.findall(r"(?<![A-Za-z0-9])(?:00\d{2,3}|[1-9]\d{3})(?![A-Za-z0-9])", text)
    return ",".join(sorted(set(codes)))


def session_phase(post_time: datetime) -> str:
    if post_time.weekday() >= 5:
        return "non_trading_day"
    t = post_time.time()
    if t < dtime(9, 0):
        return "pre_open"
    if t <= dtime(13, 30):
        return "market_open"
    if t < dtime(14, 30):
        return "post_close"
    return "evening"


def parse_comment_time(raw_time: str, post_time: datetime) -> datetime | None:
    match = re.search(r"(\d{1,2})/(\d{1,2})\s+(\d{1,2}):(\d{2})", raw_time)
    if not match:
        return None
    month, day, hour, minute = map(int, match.groups())
    comment_time = datetime(post_time.year, month, day, hour, minute, tzinfo=TAIPEI_TZ)
    if comment_time < post_time - timedelta(days=7):
        comment_time = comment_time.replace(year=comment_time.year + 1)
    if comment_time > post_time + timedelta(days=370):
        comment_time = comment_time.replace(year=comment_time.year - 1)
    return comment_time


def parse_early_comments(comment_text: str, post_time: datetime) -> dict[str, int]:
    rows = []
    for line in str(comment_text).splitlines():
        line = line.strip()
        if not line:
            continue
        tag = line[0]
        if tag not in {"推", "噓", "→"}:
            continue
        comment_time = parse_comment_time(line, post_time)
        rows.append({"tag": tag, "time": comment_time})

    def in_minutes(row: dict, minutes: int) -> bool:
        if row["time"] is None:
            return minutes == 30
        return post_time <= row["time"] <= post_time + timedelta(minutes=minutes)

    rows_10m = [r for r in rows if in_minutes(r, 10)]
    rows_30m = [r for r in rows if in_minutes(r, 30)]
    return {
        "early_comment_count_10m": len(rows_10m),
        "early_push_count_10m": sum(r["tag"] == "推" for r in rows_10m),
        "early_boo_count_10m": sum(r["tag"] == "噓" for r in rows_10m),
        "early_comment_count_30m": len(rows_30m),
        "parsed_total_comment_lines": len(rows),
    }


def clean_ptt_body_line(line: str) -> str:
    line = line.rstrip()
    if line.startswith("※ 發信站") or line.startswith("※ 文章網址") or line.startswith("※ 編輯"):
        return ""
    if line.startswith("◆ From:"):
        return ""
    return line


@st.cache_data(show_spinner=False)
def fetch_ptt_stock_article(url: str) -> dict[str, str]:
    url = url.strip()
    if not (url.startswith("https://www.ptt.cc/bbs/Stock/") and url.endswith(".html")):
        raise ValueError("請貼上 PTT Stock 文章網址，例如 https://www.ptt.cc/bbs/Stock/M.xxxxx.A.xxx.html")

    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        cookies={"over18": "1"},
        timeout=10,
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    main = soup.find(id="main-content")
    if main is None:
        raise ValueError("無法解析文章內容，請確認網址是否為 PTT 文章頁。")

    metadata = {}
    for metaline in main.select(".article-metaline, .article-metaline-right"):
        tag = metaline.select_one(".article-meta-tag")
        value = metaline.select_one(".article-meta-value")
        if tag and value:
            metadata[tag.get_text(strip=True)] = value.get_text(" ", strip=True)

    author_raw = metadata.get("作者", "").strip()
    title = metadata.get("標題", "").strip()
    post_time_raw = metadata.get("時間", "").strip()
    if not author_raw or not title or not post_time_raw:
        raise ValueError("文章缺少作者、標題或時間欄位，請改用手動輸入。")

    post_time = parse_ptt_time(post_time_raw)
    push_lines = []
    for push in main.select("div.push"):
        tag_node = push.select_one("span.push-tag")
        user_node = push.select_one("span.push-userid")
        content_node = push.select_one("span.push-content")
        time_node = push.select_one("span.push-ipdatetime")
        if not tag_node or not time_node:
            continue

        tag_text = tag_node.get_text(strip=True)
        if tag_text not in {"推", "噓", "→"}:
            continue

        time_text = time_node.get_text(" ", strip=True)
        comment_time = parse_comment_time(time_text, post_time)
        if comment_time is None or not (post_time <= comment_time <= post_time + timedelta(minutes=30)):
            continue

        user_text = user_node.get_text(strip=True) if user_node else ""
        content_text = content_node.get_text(" ", strip=True).lstrip(":").strip() if content_node else ""
        push_lines.append(f"{tag_text} {user_text:<12}: {content_text} {time_text}".rstrip())

    for node in main.select(".article-metaline, .article-metaline-right, div.push"):
        node.decompose()

    body_lines = []
    for line in main.get_text("\n").splitlines():
        clean_line = clean_ptt_body_line(line)
        if clean_line or (body_lines and body_lines[-1]):
            body_lines.append(clean_line)
    content = "\n".join(body_lines).strip()

    return {
        "author_raw": author_raw,
        "title": title,
        "post_time_raw": post_time_raw,
        "content": content,
        "comments_30m": "\n".join(push_lines),
        "url": url,
    }


def clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def make_title_text(df: pd.DataFrame) -> pd.Series:
    title = clean_text(df["title"])
    title_body = clean_text(df["title_body"])
    title_tag = clean_text(df["title_tag"])
    return title_tag + " " + title + " " + title_body


def make_content_text(df: pd.DataFrame, content_chars: int) -> pd.Series:
    content = clean_text(df["content"])
    if content_chars > 0:
        content = content.str.slice(0, content_chars)
    return content


def build_feature_row(model_bundle: dict, row: pd.DataFrame) -> np.ndarray:
    preprocessors = model_bundle["preprocessors"]
    title_transformer = preprocessors["title_transformer"]
    content_transformer = preprocessors["content_transformer"]
    numeric_imputer = preprocessors["numeric_imputer"]
    numeric_cols = preprocessors["numeric_cols"]
    categorical_cols = preprocessors["categorical_cols"]
    cat_columns = preprocessors["cat_columns"]
    content_chars = preprocessors.get("content_chars", 1200)

    for col in numeric_cols:
        if col not in row.columns:
            row[col] = np.nan
    for col in categorical_cols:
        if col not in row.columns:
            row[col] = "missing"

    title_vec = title_transformer["vectorizer"].transform(make_title_text(row))
    title_features = title_transformer["svd"].transform(title_vec)
    content_vec = content_transformer["vectorizer"].transform(make_content_text(row, content_chars))
    content_features = content_transformer["svd"].transform(content_vec)
    numeric_features = numeric_imputer.transform(row[numeric_cols])
    cat_features = pd.get_dummies(row[categorical_cols].fillna("missing").astype(str), prefix=categorical_cols)
    cat_features = cat_features.reindex(columns=cat_columns, fill_value=0)

    return np.hstack([title_features, content_features, numeric_features, cat_features.to_numpy(dtype=float)]).astype(np.float32)


@st.cache_resource
def load_model_bundle(model_path: str) -> dict:
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_training_context(data_path: str) -> pd.DataFrame | None:
    if not data_path or not Path(data_path).exists():
        return None
    needed = [
        "article_id", "author_id", "post_time", "comment_count_total", "push_count", "boo_count",
        "push_ratio", "title", "content",
    ]
    if data_path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(data_path, usecols=lambda c: c in needed)
    else:
        df = pd.read_csv(data_path, usecols=lambda c: c in needed)
    df["post_time"] = pd.to_datetime(df["post_time"])
    return df


def context_features(context_df: pd.DataFrame | None, author_id: str, post_time: datetime) -> dict[str, float]:
    result = {
        "author_article_count_before": np.nan,
        "author_avg_comments_before": np.nan,
        "author_avg_push_ratio_before": np.nan,
        "board_articles_prev_1h": np.nan,
        "board_articles_prev_24h": np.nan,
    }
    if context_df is None:
        return result
    pt = pd.Timestamp(post_time).tz_localize(None)
    before = context_df[context_df["post_time"] < pt].copy()
    author_before = before[before["author_id"] == author_id]
    result["author_article_count_before"] = len(author_before)
    if len(author_before) > 0:
        result["author_avg_comments_before"] = pd.to_numeric(author_before["comment_count_total"], errors="coerce").mean()
        if "push_ratio" in author_before.columns:
            result["author_avg_push_ratio_before"] = pd.to_numeric(author_before["push_ratio"], errors="coerce").mean()
    result["board_articles_prev_1h"] = int(((before["post_time"] >= pt - pd.Timedelta(hours=1))).sum())
    result["board_articles_prev_24h"] = int(((before["post_time"] >= pt - pd.Timedelta(hours=24))).sum())
    return result


def build_input_row(
    author_raw: str,
    title: str,
    post_time_raw: str,
    content: str,
    comments_30m: str,
    context_df: pd.DataFrame | None,
    manual_counts: dict[str, int] | None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    post_time = parse_ptt_time(post_time_raw)
    author_id = parse_author_id(author_raw)
    title_tag, title_body, is_reply = parse_title(title)
    early = parse_early_comments(comments_30m, post_time)
    if manual_counts:
        early.update(manual_counts)
    stock_codes = extract_stock_codes(f"{title}\n{content[:500]}")
    stock_code_count = len(stock_codes.split(",")) if stock_codes else 0
    sp = session_phase(post_time)
    context = context_features(context_df, author_id, post_time)

    row = {
        "article_id": "demo_article",
        "author_raw": author_raw,
        "author_id": author_id,
        "title": title,
        "title_tag": title_tag,
        "title_body": title_body,
        "content": content,
        "post_time": pd.Timestamp(post_time).tz_localize(None),
        "post_date": post_time.date().isoformat(),
        "post_hour": post_time.hour,
        "post_weekday": post_time.weekday(),
        "is_weekend": int(post_time.weekday() >= 5),
        "session_phase": sp,
        "is_reply": is_reply,
        "title_len_char": len(title),
        "content_len_char": len(content),
        "title_has_question": int("?" in title or "？" in title),
        "title_has_exclamation": int("!" in title or "！" in title),
        "title_has_number": int(bool(re.search(r"\d", title))),
        "stock_codes": stock_codes,
        "stock_code_count": stock_code_count,
        "has_stock_code": int(stock_code_count > 0),
        "is_tw_trading_day": int(post_time.weekday() < 5),
        "is_tw_market_open_at_post_time": int(post_time.weekday() < 5 and dtime(9, 0) <= post_time.time() <= dtime(13, 30)),
        **early,
        **context,
    }
    for col in MARKET_FEATURES:
        row[col] = np.nan
    return pd.DataFrame([row]), early


def prediction_label(prob: float, threshold: float) -> str:
    return "熱門" if prob >= threshold else "非熱門"


st.set_page_config(page_title="PTT Stock 熱門文章預測 Demo", page_icon="📈", layout="wide")
st.title("📈 PTT Stock 文章流量與熱門潛力預測 Demo")
st.caption("建議展示模型：V3 Early 30m。V3 使用標題 NLP、內文 NLP、發文當下特徵、前 10 分鐘互動與前 30 分鐘留言數。")

with st.sidebar:
    st.header("模型設定")
    default_model = "ptt_stock_v1_to_v6_outputs/v3_early_30m/model_bundle.joblib"
    model_path = st.text_input("V3 model_bundle.joblib 路徑", value=default_model)
    context_path = st.text_input("可選：原始訓練資料路徑，用來查作者歷史", value="")
    threshold = st.slider("熱門判斷門檻", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
    st.info("沒有填訓練資料路徑時，作者歷史、看板熱度、市場特徵會交給模型的 median imputer 補值。")

for key, default_value in {
    "author_raw": SAMPLE_AUTHOR,
    "title": SAMPLE_TITLE,
    "post_time_raw": SAMPLE_TIME,
    "content": SAMPLE_CONTENT,
    "comments_30m": SAMPLE_COMMENTS,
}.items():
    st.session_state.setdefault(key, default_value)

st.subheader("網址自動填入（可選）")
url_col, button_col = st.columns([3, 1])
with url_col:
    ptt_url = st.text_input(
        "PTT Stock 文章網址",
        placeholder="https://www.ptt.cc/bbs/Stock/M.1780753532.A.36D.html",
        key="ptt_url",
    )
with button_col:
    st.write("")
    fetch_clicked = st.button("從網址自動填入")

if fetch_clicked:
    try:
        article = fetch_ptt_stock_article(ptt_url)
        st.session_state["author_raw"] = article["author_raw"]
        st.session_state["title"] = article["title"]
        st.session_state["post_time_raw"] = article["post_time_raw"]
        st.session_state["content"] = article["content"]
        st.session_state["comments_30m"] = article["comments_30m"]
        st.success("已從網址自動填入作者、標題、時間、內文與前 30 分鐘留言。下方欄位仍可手動修改。")
    except Exception as exc:
        st.error(f"網址自動填入失敗：{exc}。下方仍可手動輸入。")

col_left, col_right = st.columns([1.1, 0.9])
with col_left:
    author_raw = st.text_input("發文作者", key="author_raw")
    title = st.text_input("發文標題", key="title")
    post_time_raw = st.text_input("發文時間", key="post_time_raw")
    content = st.text_area("內文", height=280, key="content")
with col_right:
    comments_30m = st.text_area("前 30 分鐘留言", height=450, key="comments_30m")

st.subheader("早期互動解析")
try:
    parsed_pt = parse_ptt_time(post_time_raw)
    parsed_counts = parse_early_comments(comments_30m, parsed_pt)
except Exception:
    parsed_counts = {
        "early_comment_count_10m": 0,
        "early_push_count_10m": 0,
        "early_boo_count_10m": 0,
        "early_comment_count_30m": 0,
        "parsed_total_comment_lines": 0,
    }

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    early_comment_count_10m = st.number_input("10 分鐘留言數", min_value=0, value=int(parsed_counts["early_comment_count_10m"]))
with c2:
    early_push_count_10m = st.number_input("10 分鐘推數", min_value=0, value=int(parsed_counts["early_push_count_10m"]))
with c3:
    early_boo_count_10m = st.number_input("10 分鐘噓數", min_value=0, value=int(parsed_counts["early_boo_count_10m"]))
with c4:
    early_comment_count_30m = st.number_input("30 分鐘留言數", min_value=0, value=int(parsed_counts["early_comment_count_30m"]))
with c5:
    st.metric("解析到的留言列數", int(parsed_counts["parsed_total_comment_lines"]))

manual_counts = {
    "early_comment_count_10m": int(early_comment_count_10m),
    "early_push_count_10m": int(early_push_count_10m),
    "early_boo_count_10m": int(early_boo_count_10m),
    "early_comment_count_30m": int(early_comment_count_30m),
}

if st.button("開始預測", type="primary"):
    if not Path(model_path).exists():
        st.error(f"找不到模型檔案：{model_path}\n請先用訓練程式跑 V3，或在左側填正確的 model_bundle.joblib 路徑。")
        st.stop()
    try:
        model_bundle = load_model_bundle(model_path)
        context_df = load_training_context(context_path)
        input_row, early = build_input_row(author_raw, title, post_time_raw, content, comments_30m, context_df, manual_counts)
        X = build_feature_row(model_bundle, input_row)
        pred_log = float(model_bundle["regressor"].predict(X)[0])
        pred_comment_count = int(round(np.expm1(max(0.0, pred_log))))
        hot_prob = float(model_bundle["classifier"].predict_proba(X)[0, 1])
        hot_label = prediction_label(hot_prob, threshold)

        st.subheader("預測結果")
        r1, r2, r3 = st.columns(3)
        r1.metric("預測總留言數", f"{pred_comment_count:,}")
        r2.metric("熱門機率", f"{hot_prob:.1%}")
        r3.metric("是否熱門", hot_label)
        st.progress(min(max(hot_prob, 0.0), 1.0))

        st.subheader("模型實際使用到的主要欄位")
        show_cols = [
            "author_id", "title_tag", "title_body", "post_hour", "post_weekday", "session_phase",
            "title_len_char", "content_len_char", "stock_codes", "has_stock_code",
            "author_article_count_before", "author_avg_comments_before", "board_articles_prev_1h", "board_articles_prev_24h",
            "early_comment_count_10m", "early_push_count_10m", "early_boo_count_10m", "early_comment_count_30m",
        ]
        st.dataframe(input_row[[c for c in show_cols if c in input_row.columns]].T.rename(columns={0: "value"}), use_container_width=True)

        st.caption("提醒：現場 demo 若沒有即時市場資料與完整看板近期資料，這些欄位會由訓練時的中位數補值，因此適合展示模型流程與相對判斷，不應視為正式部署的最終輸出。")
    except Exception as exc:
        st.exception(exc)

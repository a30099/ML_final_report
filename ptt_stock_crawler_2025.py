from __future__ import annotations

import argparse
import re
import time
from datetime import date, datetime, time as dtime, timedelta
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

PTT_BASE_URL = "https://www.ptt.cc"
TAIPEI_TZ = ZoneInfo("Asia/Taipei")
USER_AGENT = "Mozilla/5.0 (compatible; PTTStockMLDataset/2025)"

DEFAULT_START_INDEX = 8151
DEFAULT_END_INDEX = 9599
DEFAULT_START_DATE = "2025-01-01"
DEFAULT_END_DATE = "2025-12-31"
DEFAULT_MAX_RETRIES = 5
DEFAULT_RETRY_BACKOFF_SECONDS = 3.0
EXCEL_ILLEGAL_CHARACTERS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

EXCLUDED_TITLE_KEYWORDS = [
    "上市投信買賣超排行",
    "[公告]",
    "盤中閒聊",
    "盤後閒聊",
    "上市外資買賣超排行",
    "三大法人買賣金額統計表",
]


COMMENT_COLUMNS = [
    "article_id",
    "url",
    "comment_order",
    "push_tag",
    "push_user",
    "push_content",
    "push_time_raw",
    "push_time",
]


def fetch_html(
    url: str,
    session: requests.Session,
    delay_seconds: float,
    max_retries: int,
    retry_backoff_seconds: float,
) -> str:
    last_error: requests.RequestException | None = None

    for attempt in range(1, max_retries + 1):
        time.sleep(delay_seconds)
        try:
            response = session.get(url, timeout=30, headers={"Connection": "close"})
            response.raise_for_status()
            return response.text
        except requests.RequestException as error:
            last_error = error
            if attempt == max_retries:
                break
            sleep_seconds = retry_backoff_seconds * attempt
            print(f"連線失敗，{sleep_seconds:.1f} 秒後重試 {attempt}/{max_retries}：{url}")
            time.sleep(sleep_seconds)

    raise RuntimeError(f"讀取失敗，已重試 {max_retries} 次：{url}") from last_error


def make_ptt_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
        }
    )
    session.cookies.set("over18", "1", domain="www.ptt.cc")
    return session


def parse_date_arg(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def normalize_title_for_filter(title: str) -> str:
    return re.sub(r"\s+", "", title.strip())


def is_excluded_title(title: str) -> bool:
    normalized_title = normalize_title_for_filter(title)
    return any(normalize_title_for_filter(keyword) in normalized_title for keyword in EXCLUDED_TITLE_KEYWORDS)


def parse_nrec(raw: str) -> int:
    raw = raw.strip()
    if raw == "爆":
        return 100
    if raw.startswith("X"):
        return -10
    if raw == "":
        return 0
    return int(raw) if raw.lstrip("-").isdigit() else 0


def parse_list_page(html: str, page_index: int, page_url: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    rows: list[dict] = []

    for item in soup.select("div.r-ent"):
        title_link = item.select_one("div.title a")
        if title_link is None:
            continue

        nrec_node = item.select_one("div.nrec")
        author_node = item.select_one("div.meta div.author")
        date_node = item.select_one("div.meta div.date")

        nrec_raw = nrec_node.get_text(strip=True) if nrec_node else ""
        author = author_node.get_text(strip=True) if author_node else ""
        date_text = date_node.get_text(strip=True) if date_node else ""
        list_title = title_link.get_text(strip=True)

        rows.append(
            {
                "source_index_page": page_index,
                "source_list_url": page_url,
                "list_title": list_title,
                "url": urljoin(PTT_BASE_URL, title_link.get("href")),
                "list_author": author,
                "list_date": date_text,
                "list_nrec_raw": nrec_raw,
                "list_nrec_value": parse_nrec(nrec_raw),
                "is_excluded_by_list_title": int(is_excluded_title(list_title)),
            }
        )

    return rows


def crawl_article_index_range(
    board: str,
    start_index: int,
    end_index: int,
    delay_seconds: float,
    max_retries: int,
    retry_backoff_seconds: float,
) -> list[dict]:
    session = make_ptt_session()
    rows: list[dict] = []

    for page_index in range(start_index, end_index + 1):
        page_url = f"{PTT_BASE_URL}/bbs/{board}/index{page_index}.html"
        html = fetch_html(page_url, session, delay_seconds, max_retries, retry_backoff_seconds)
        rows.extend(parse_list_page(html, page_index, page_url))
        if page_index == start_index or page_index == end_index or page_index % 50 == 0:
            print(f"已讀取列表頁 index{page_index}.html")

    index_df = pd.DataFrame(rows).drop_duplicates(subset=["url"], keep="first")
    return index_df.to_dict("records")


def parse_article_meta(soup: BeautifulSoup) -> dict:
    meta: dict[str, str] = {}
    for metaline in soup.select("div.article-metaline"):
        tag = metaline.select_one("span.article-meta-tag")
        value = metaline.select_one("span.article-meta-value")
        if tag is not None and value is not None:
            meta[tag.get_text(strip=True)] = value.get_text(strip=True)
    return meta


def parse_post_time(time_text: str) -> datetime:
    month_map = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
        "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
    }
    match = re.match(
        r"^\w{3}\s+(\w{3})\s+(\d{1,2})\s+(\d{1,2}):(\d{2}):(\d{2})\s+(\d{4})$",
        time_text.strip(),
    )
    month_text, day, hour, minute, second, year = match.groups()
    return datetime(
        int(year),
        month_map[month_text],
        int(day),
        int(hour),
        int(minute),
        int(second),
        tzinfo=TAIPEI_TZ,
    )


def parse_author_id(author_raw: str) -> str:
    return author_raw.split(" ", 1)[0].strip()


def clean_article_content(soup: BeautifulSoup) -> str:
    main = soup.select_one("#main-content")
    if main is None:
        return ""

    copied = BeautifulSoup(str(main), "html.parser")
    for node in copied.select("div.article-metaline, div.article-metaline-right, div.push, span.f2"):
        node.decompose()

    text = copied.get_text("\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", text)


def parse_push_time(raw_time: str, post_time: datetime) -> datetime | pd.NaT:
    match = re.search(r"(\d{1,2})/(\d{1,2})\s+(\d{1,2}):(\d{2})", raw_time)
    if match is None:
        return pd.NaT

    month, day, hour, minute = map(int, match.groups())
    push_time = datetime(post_time.year, month, day, hour, minute, tzinfo=TAIPEI_TZ)

    if push_time < post_time - timedelta(days=7):
        push_time = push_time.replace(year=push_time.year + 1)
    if push_time > post_time + timedelta(days=370):
        push_time = push_time.replace(year=push_time.year - 1)

    return push_time


def parse_pushes(soup: BeautifulSoup, post_time: datetime, article_id: str, article_url: str) -> list[dict]:
    comments: list[dict] = []

    for order, push in enumerate(soup.select("div.push"), start=1):
        tag_node = push.select_one("span.push-tag")
        user_node = push.select_one("span.push-userid")
        content_node = push.select_one("span.push-content")
        time_node = push.select_one("span.push-ipdatetime")

        push_tag = tag_node.get_text(strip=True) if tag_node else ""
        push_user = user_node.get_text(strip=True) if user_node else ""
        push_content = content_node.get_text(" ", strip=True).lstrip(":").strip() if content_node else ""
        push_time_raw = time_node.get_text(strip=True) if time_node else ""
        push_time = parse_push_time(push_time_raw, post_time)

        comments.append(
            {
                "article_id": article_id,
                "url": article_url,
                "comment_order": order,
                "push_tag": push_tag,
                "push_user": push_user,
                "push_content": push_content,
                "push_time_raw": push_time_raw,
                "push_time": push_time,
            }
        )

    return comments


def parse_title_parts(title: str) -> tuple[str, str, int]:
    is_reply = int(title.strip().startswith("Re:"))
    cleaned_title = re.sub(r"^Re:\s*", "", title.strip())
    match = re.match(r"^\[(.+?)\]\s*(.*)$", cleaned_title)
    if match is None:
        return "", cleaned_title, is_reply
    return match.group(1).strip(), match.group(2).strip(), is_reply


def extract_stock_codes(text: str) -> str:
    codes = re.findall(r"(?<![A-Za-z0-9])(?:00\d{2,3}|[1-9]\d{3})(?![A-Za-z0-9])", text)
    return ",".join(sorted(set(codes)))


def get_session_phase(post_time: datetime) -> str:
    if post_time.weekday() >= 5:
        return "weekend"

    current_time = post_time.time()
    if current_time < dtime(9, 0):
        return "pre_open"
    if current_time <= dtime(13, 30):
        return "market_open"
    if current_time < dtime(14, 30):
        return "post_close"
    return "evening"


def count_comments_within_minutes(comments: list[dict], post_time: datetime, minutes: int, push_tag: str | None = None) -> int:
    end_time = post_time + timedelta(minutes=minutes)
    count = 0
    for comment in comments:
        push_time = comment["push_time"]
        if pd.isna(push_time):
            continue
        if post_time <= push_time <= end_time and (push_tag is None or comment["push_tag"] == push_tag):
            count += 1
    return count


def build_article_row(
    url: str,
    list_row: dict,
    meta: dict,
    post_time: datetime,
    content: str,
    comments: list[dict],
) -> dict:
    article_id = url.rstrip("/").split("/")[-1].removesuffix(".html")
    title = meta.get("標題", list_row["list_title"])
    author_raw = meta.get("作者", list_row["list_author"])
    title_tag, title_body, is_reply = parse_title_parts(title)

    push_count = sum(1 for c in comments if c["push_tag"] == "推")
    boo_count = sum(1 for c in comments if c["push_tag"] == "噓")
    neutral_count = sum(1 for c in comments if c["push_tag"] == "→")
    comment_count_total = len(comments)
    early_10m = count_comments_within_minutes(comments, post_time, 10)
    early_30m = count_comments_within_minutes(comments, post_time, 30)

    text_for_code = f"{title}\n{content[:500]}"
    stock_codes = extract_stock_codes(text_for_code)

    return {
        "article_id": article_id,
        "url": url,
        "board": meta.get("看板", "Stock"),
        "source_index_page": list_row["source_index_page"],
        "source_list_url": list_row["source_list_url"],
        "author_raw": author_raw,
        "author_id": parse_author_id(author_raw),
        "title": title,
        "title_tag": title_tag,
        "title_body": title_body,
        "content": content[:32000],
        "post_time": post_time,
        "post_date": post_time.date().isoformat(),
        "post_hour": post_time.hour,
        "post_weekday": post_time.weekday(),
        "is_weekend": int(post_time.weekday() >= 5),
        "session_phase": get_session_phase(post_time),
        "is_reply": is_reply,
        "title_len_char": len(title),
        "content_len_char": len(content),
        "title_has_question": int("?" in title or "？" in title),
        "title_has_exclamation": int("!" in title or "！" in title),
        "title_has_number": int(bool(re.search(r"\d", title))),
        "stock_codes": stock_codes,
        "stock_code_count": len(stock_codes.split(",")) if stock_codes else 0,
        "has_stock_code": int(bool(stock_codes)),
        "list_author": list_row["list_author"],
        "list_date": list_row["list_date"],
        "list_nrec_raw": list_row["list_nrec_raw"],
        "list_nrec_value": list_row["list_nrec_value"],
        "comment_count_total": comment_count_total,
        "push_count": push_count,
        "boo_count": boo_count,
        "neutral_count": neutral_count,
        "push_ratio": push_count / comment_count_total if comment_count_total else 0.0,
        "boo_ratio": boo_count / comment_count_total if comment_count_total else 0.0,
        "early_comment_count_10m": early_10m,
        "early_comment_count_30m": early_30m,
        "early_push_count_10m": count_comments_within_minutes(comments, post_time, 10, "推"),
        "early_boo_count_10m": count_comments_within_minutes(comments, post_time, 10, "噓"),
    }


def crawl_articles(
    board: str,
    start_index: int,
    end_index: int,
    start_date: date,
    end_date: date,
    delay_seconds: float,
    include_comments_raw: bool,
    max_retries: int,
    retry_backoff_seconds: float,
) -> tuple[pd.DataFrame, pd.DataFrame, list[datetime], pd.DataFrame]:
    session = make_ptt_session()
    index_rows = crawl_article_index_range(
        board,
        start_index,
        end_index,
        delay_seconds,
        max_retries,
        retry_backoff_seconds,
    )
    article_rows: list[dict] = []
    comment_rows: list[dict] = []
    all_article_post_times: list[datetime] = []
    skipped_rows: list[dict] = []

    for order, list_row in enumerate(index_rows, start=1):
        if order == 1 or order == len(index_rows) or order % 500 == 0:
            print(f"已處理文章連結 {order}/{len(index_rows)}")

        try:
            html = fetch_html(list_row["url"], session, delay_seconds, max_retries, retry_backoff_seconds)
            soup = BeautifulSoup(html, "html.parser")
            meta = parse_article_meta(soup)
        except RuntimeError as error:
            skipped_rows.append({**list_row, "skip_reason": "request_failed", "error": str(error)})
            continue

        if "時間" not in meta:
            skipped_rows.append({**list_row, "skip_reason": "missing_post_time"})
            continue

        post_time = parse_post_time(meta["時間"])
        if post_time.date() < start_date or post_time.date() > end_date:
            skipped_rows.append({**list_row, "skip_reason": "outside_date_range", "post_time": post_time})
            continue

        title = meta.get("標題", list_row["list_title"])
        all_article_post_times.append(post_time)

        if is_excluded_title(title):
            skipped_rows.append({**list_row, "skip_reason": "excluded_title", "post_time": post_time, "title": title})
            continue

        article_id = list_row["url"].rstrip("/").split("/")[-1].removesuffix(".html")
        content = clean_article_content(soup)
        comments = parse_pushes(soup, post_time, article_id, list_row["url"])
        article_rows.append(build_article_row(list_row["url"], list_row, meta, post_time, content, comments))
        if include_comments_raw:
            comment_rows.extend(comments)

    articles_df = pd.DataFrame(article_rows)
    comments_df = pd.DataFrame(comment_rows, columns=COMMENT_COLUMNS)
    skipped_df = pd.DataFrame(skipped_rows)
    return articles_df, comments_df, all_article_post_times, skipped_df


def add_author_history_features(articles_df: pd.DataFrame) -> pd.DataFrame:
    df = articles_df.sort_values("post_time").copy()
    df["author_article_count_before"] = df.groupby("author_id").cumcount()
    df["author_avg_comments_before"] = df.groupby("author_id")["comment_count_total"].transform(
        lambda values: values.shift().expanding().mean()
    )
    df["author_avg_push_ratio_before"] = df.groupby("author_id")["push_ratio"].transform(
        lambda values: values.shift().expanding().mean()
    )
    return df.sort_values("post_time", ascending=False).reset_index(drop=True)


def add_board_heat_features(articles_df: pd.DataFrame, all_article_post_times: list[datetime]) -> pd.DataFrame:
    df = articles_df.copy()
    all_times_ns = pd.to_datetime(pd.Series(all_article_post_times), utc=True).sort_values().astype("int64").to_numpy()
    post_times_ns = pd.to_datetime(df["post_time"], utc=True).astype("int64").to_numpy()

    one_hour_ns = pd.Timedelta(hours=1).value
    one_day_ns = pd.Timedelta(hours=24).value

    df["board_articles_prev_1h"] = np.searchsorted(all_times_ns, post_times_ns, side="left") - np.searchsorted(
        all_times_ns, post_times_ns - one_hour_ns, side="left"
    )
    df["board_articles_prev_24h"] = np.searchsorted(all_times_ns, post_times_ns, side="left") - np.searchsorted(
        all_times_ns, post_times_ns - one_day_ns, side="left"
    )
    return df.sort_values("post_time", ascending=False).reset_index(drop=True)


def download_market_features(
    ticker: str,
    prefix: str,
    start_date: str,
    end_date: str,
    market_timezone: str,
    close_time: dtime,
) -> pd.DataFrame:
    data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, progress=False, threads=False)
    data = data.reset_index()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    close = data["Close"].astype(float)
    trade_dates = pd.to_datetime(data["Date"]).dt.date
    available_times = [
        datetime.combine(trade_date, close_time).replace(tzinfo=ZoneInfo(market_timezone)).astimezone(TAIPEI_TZ)
        for trade_date in trade_dates
    ]

    market_df = pd.DataFrame(
        {
            "trade_date": trade_dates,
            "available_time_utc": pd.to_datetime(available_times, utc=True),
            f"{prefix}_ret_1d_asof": close.pct_change(),
            f"{prefix}_ret_5d_asof": close.pct_change(5),
            f"{prefix}_volatility_20d_asof": close.pct_change().rolling(20).std(),
        }
    )
    return market_df.dropna(subset=["available_time_utc"]).sort_values("available_time_utc")


def add_taiwan_trading_day_features(df: pd.DataFrame, taiex_market_df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    tw_trading_dates = set(pd.to_datetime(taiex_market_df["trade_date"]).dt.date)
    post_time_taipei = pd.to_datetime(output["post_time"], utc=True).dt.tz_convert("Asia/Taipei")
    post_dates = post_time_taipei.dt.date
    post_minutes = post_time_taipei.dt.hour * 60 + post_time_taipei.dt.minute

    market_start = 9 * 60
    market_end = 13 * 60 + 30
    post_close_end = 14 * 60 + 30

    output["is_tw_trading_day"] = post_dates.isin(tw_trading_dates).astype(int)
    output["is_tw_market_open_at_post_time"] = (
        (output["is_tw_trading_day"] == 1)
        & (post_minutes >= market_start)
        & (post_minutes <= market_end)
    ).astype(int)

    output["session_phase"] = np.select(
        [
            output["is_tw_trading_day"] == 0,
            post_minutes < market_start,
            post_minutes <= market_end,
            post_minutes < post_close_end,
        ],
        ["non_trading_day", "pre_open", "market_open", "post_close"],
        default="evening",
    )
    return output


def add_market_features(articles_df: pd.DataFrame) -> pd.DataFrame:
    df = articles_df.copy()
    df["_post_time_utc"] = pd.to_datetime(df["post_time"], utc=True)
    start_date = (df["_post_time_utc"].min() - pd.Timedelta(days=90)).date().isoformat()
    end_date = (df["_post_time_utc"].max() + pd.Timedelta(days=10)).date().isoformat()

    market_configs = [
        ("taiex", "^TWII", "Asia/Taipei", dtime(14, 0)),
        ("sp500", "^GSPC", "America/New_York", dtime(16, 0)),
        ("nasdaq", "^IXIC", "America/New_York", dtime(16, 0)),
        ("sox", "^SOX", "America/New_York", dtime(16, 0)),
        ("tsm_adr", "TSM", "America/New_York", dtime(16, 0)),
    ]

    df = df.sort_values("_post_time_utc")
    for prefix, ticker, market_timezone, close_time in market_configs:
        print(f"下載並合併市場特徵：{prefix} ({ticker})")
        market_df = download_market_features(ticker, prefix, start_date, end_date, market_timezone, close_time)
        if prefix == "taiex":
            df = add_taiwan_trading_day_features(df, market_df)

        df = pd.merge_asof(
            df.sort_values("_post_time_utc"),
            market_df.drop(columns=["trade_date"]),
            left_on="_post_time_utc",
            right_on="available_time_utc",
            direction="backward",
        )
        df = df.drop(columns=["available_time_utc"])

    return df.drop(columns=["_post_time_utc"]).sort_values("post_time", ascending=False).reset_index(drop=True)


def add_target_columns(articles_df: pd.DataFrame) -> pd.DataFrame:
    df = articles_df.copy()
    df["y_log1p_comment_count"] = np.log1p(df["comment_count_total"])
    df["is_boom"] = ((df["list_nrec_raw"] == "爆") | (df["comment_count_total"] >= 100)).astype(int)
    hot_threshold = df["comment_count_total"].quantile(0.90)
    df["is_hot_top10_in_sample"] = (df["comment_count_total"] >= hot_threshold).astype(int)
    df["hot_top10_threshold_in_sample"] = hot_threshold
    return df


def clean_text_for_excel(value):
    if isinstance(value, str):
        value = ANSI_ESCAPE_RE.sub("", value)
        return EXCEL_ILLEGAL_CHARACTERS_RE.sub("", value)
    return value


def clean_dataframe_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    object_columns = output.select_dtypes(include=["object"]).columns

    for column in object_columns:
        output[column] = output[column].map(clean_text_for_excel)

    return output


def convert_datetimes_for_excel(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    output = df.copy()
    for column in columns:
        if column in output.columns:
            output[column] = pd.to_datetime(output[column], utc=True).dt.tz_convert("Asia/Taipei").dt.tz_localize(None)
    return clean_dataframe_for_excel(output)


def build_settings_df(args: argparse.Namespace) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"setting": "board", "value": args.board},
            {"setting": "start_index", "value": args.start_index},
            {"setting": "end_index", "value": args.end_index},
            {"setting": "start_date", "value": args.start_date},
            {"setting": "end_date", "value": args.end_date},
            {"setting": "excluded_title_keywords", "value": ", ".join(EXCLUDED_TITLE_KEYWORDS)},
            {"setting": "delay_seconds", "value": args.delay},
            {"setting": "max_retries", "value": args.max_retries},
            {"setting": "retry_backoff_seconds", "value": args.retry_backoff},
            {"setting": "include_comments_raw", "value": args.include_comments_raw},
            {"setting": "tw_trading_day_source", "value": "yfinance ^TWII trading dates"},
            {"setting": "tw_regular_trading_hours", "value": "09:00-13:30 Asia/Taipei"},
        ]
    )


def save_dataset_to_excel(
    articles_df: pd.DataFrame,
    comments_df: pd.DataFrame,
    skipped_df: pd.DataFrame,
    settings_df: pd.DataFrame,
    output_path: str,
    include_comments_raw: bool,
) -> None:
    articles_output = convert_datetimes_for_excel(articles_df, ["post_time"])
    comments_output = convert_datetimes_for_excel(comments_df, ["push_time"])
    skipped_output = convert_datetimes_for_excel(skipped_df, ["post_time"])

    settings_output = clean_dataframe_for_excel(settings_df)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        settings_output.to_excel(writer, index=False, sheet_name="crawl_settings")
        articles_output.to_excel(writer, index=False, sheet_name="articles_ml")
        skipped_output.to_excel(writer, index=False, sheet_name="skipped_articles")
        if include_comments_raw:
            comments_output.to_excel(writer, index=False, sheet_name="comments_raw")


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl PTT Stock 2025 articles and export a machine-learning dataset to Excel.")
    parser.add_argument("--board", default="Stock")
    parser.add_argument("--start-index", type=int, default=DEFAULT_START_INDEX)
    parser.add_argument("--end-index", type=int, default=DEFAULT_END_INDEX)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    parser.add_argument("--delay", type=float, default=1.5)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--retry-backoff", type=float, default=DEFAULT_RETRY_BACKOFF_SECONDS)
    parser.add_argument("--output", default="ptt_stock_2025_ml_dataset.xlsx")
    parser.add_argument("--include-comments-raw", action="store_true")
    args = parser.parse_args()

    start_date = parse_date_arg(args.start_date)
    end_date = parse_date_arg(args.end_date)

    articles_df, comments_df, all_article_post_times, skipped_df = crawl_articles(
        board=args.board,
        start_index=args.start_index,
        end_index=args.end_index,
        start_date=start_date,
        end_date=end_date,
        delay_seconds=args.delay,
        include_comments_raw=args.include_comments_raw,
        max_retries=args.max_retries,
        retry_backoff_seconds=args.retry_backoff,
    )

    articles_df = add_author_history_features(articles_df)
    articles_df = add_board_heat_features(articles_df, all_article_post_times)
    articles_df = add_market_features(articles_df)
    articles_df = add_target_columns(articles_df)

    settings_df = build_settings_df(args)
    save_dataset_to_excel(
        articles_df=articles_df,
        comments_df=comments_df,
        skipped_df=skipped_df,
        settings_df=settings_df,
        output_path=args.output,
        include_comments_raw=args.include_comments_raw,
    )

    print(f"已輸出：{args.output}")
    print(f"文章筆數：{len(articles_df)}")
    print(f"留言原始資料筆數：{len(comments_df)}")
    print(f"略過文章筆數：{len(skipped_df)}")


if __name__ == "__main__":
    main()

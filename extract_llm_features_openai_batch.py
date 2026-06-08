import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI


LLM_FEATURE_SCHEMA = {
    "type": "object",
    "properties": {
        "llm_primary_topic": {
            "type": "string",
            "enum": [
                "個股標的",
                "大盤總經",
                "產業族群",
                "AI半導體",
                "ETF股利",
                "財報營收",
                "政策法規",
                "國際市場",
                "技術分析",
                "交易紀錄",
                "請益問題",
                "新聞事件",
                "心得閒聊",
                "其他",
            ],
        },
        "llm_sentiment_direction": {
            "type": "string",
            "enum": ["偏多", "偏空", "中性", "多空混合", "不明"],
        },
        "llm_main_intent": {
            "type": "string",
            "enum": ["分享資訊", "請益討論", "表達看法", "交易紀錄", "新聞轉貼", "抱怨嘲諷", "預測行情", "其他"],
        },
        "llm_sentiment_score": {
            "type": "integer",
            "minimum": -2,
            "maximum": 2,
            "description": "-2 非常偏空，-1 偏空，0 中性，1 偏多，2 非常偏多",
        },
        "llm_arousal_score": {
            "type": "integer",
            "minimum": 0,
            "maximum": 5,
            "description": "情緒喚起程度，例如恐慌、興奮、憤怒、驚訝、FOMO",
        },
        "llm_controversy_score": {
            "type": "integer",
            "minimum": 0,
            "maximum": 5,
            "description": "容易引戰、被噓、造成多空爭論的程度",
        },
        "llm_clickbait_score": {
            "type": "integer",
            "minimum": 0,
            "maximum": 5,
            "description": "標題聳動、吸睛、誇張、釣魚程度",
        },
        "llm_specificity_score": {
            "type": "integer",
            "minimum": 0,
            "maximum": 5,
            "description": "是否具體提到標的、價格、財報、事件、數據",
        },
        "llm_fomo_panic_score": {
            "type": "integer",
            "minimum": 0,
            "maximum": 5,
            "description": "恐慌、FOMO、崩盤、嘎空、韭菜感程度",
        },
        "llm_meme_slang_score": {
            "type": "integer",
            "minimum": 0,
            "maximum": 5,
            "description": "PTT 梗、嘲諷、反串、鄉民語氣濃度",
        },
        "llm_has_clear_opinion": {"type": "integer", "enum": [0, 1]},
        "llm_has_prediction": {"type": "integer", "enum": [0, 1]},
        "llm_has_question_or_advice": {"type": "integer", "enum": [0, 1]},
        "llm_mentions_macro_policy": {"type": "integer", "enum": [0, 1]},
        "llm_mentions_ai_semiconductor": {"type": "integer", "enum": [0, 1]},
        "llm_mentions_specific_price_or_return": {"type": "integer", "enum": [0, 1]},
    },
    "required": [
        "llm_primary_topic",
        "llm_sentiment_direction",
        "llm_main_intent",
        "llm_sentiment_score",
        "llm_arousal_score",
        "llm_controversy_score",
        "llm_clickbait_score",
        "llm_specificity_score",
        "llm_fomo_panic_score",
        "llm_meme_slang_score",
        "llm_has_clear_opinion",
        "llm_has_prediction",
        "llm_has_question_or_advice",
        "llm_mentions_macro_policy",
        "llm_mentions_ai_semiconductor",
        "llm_mentions_specific_price_or_return",
    ],
    "additionalProperties": False,
}


SYSTEM_PROMPT = """
你是台灣 PTT Stock 股票文章的結構化特徵標註器。
你的任務是只根據文章標題與內文，萃取固定欄位，供機器學習模型使用。
不要使用或推測留言數、推文數、噓文數、是否爆文等發文後才知道的資訊。
請穩定、保守、可重現地標註。
""".strip()


def make_user_prompt(row: pd.Series, content_chars: int) -> str:
    title = str(row.get("title", ""))
    title_tag = str(row.get("title_tag", ""))
    title_body = str(row.get("title_body", ""))
    content = str(row.get("content", ""))[:content_chars]
    return f"""
請根據以下 PTT Stock 文章萃取 LLM 特徵。

文章分類：{title_tag}
完整標題：{title}
去分類後標題：{title_body}
內文前 {content_chars} 字：
{content}
""".strip()


def make_request(row: pd.Series, model: str, content_chars: int, max_output_tokens: int) -> dict[str, Any]:
    return {
        "custom_id": str(row["article_id"]),
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model,
            "input": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": make_user_prompt(row, content_chars)},
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "ptt_stock_llm_features",
                    "schema": LLM_FEATURE_SCHEMA,
                    "strict": True,
                }
            },
            "max_output_tokens": max_output_tokens,
        },
    }


def make_jsonl(args: argparse.Namespace) -> None:
    usecols = ["article_id", "title", "title_tag", "title_body", "content"]
    df = pd.read_excel(args.input, usecols=usecols)
    df = df.drop_duplicates(subset=["article_id"]).reset_index(drop=True)

    if args.max_rows > 0:
        df = df.iloc[args.start_row : args.start_row + args.max_rows].copy()
    else:
        df = df.iloc[args.start_row :].copy()

    output_path = Path(args.output_jsonl)
    with output_path.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            request = make_request(
                row=row,
                model=args.model,
                content_chars=args.content_chars,
                max_output_tokens=args.max_output_tokens,
            )
            f.write(json.dumps(request, ensure_ascii=False) + "\n")

    print(f"rows: {len(df)}")
    print(f"saved request jsonl: {output_path}")


def submit_batch(args: argparse.Namespace) -> None:
    client = OpenAI()
    with open(args.jsonl, "rb") as f:
        uploaded_file = client.files.create(file=f, purpose="batch")

    batch = client.batches.create(
        input_file_id=uploaded_file.id,
        endpoint="/v1/responses",
        completion_window=args.completion_window,
    )
    print(f"input_file_id: {uploaded_file.id}")
    print(f"batch_id: {batch.id}")
    print(f"status: {batch.status}")


def show_status(args: argparse.Namespace) -> None:
    client = OpenAI()
    batch = client.batches.retrieve(args.batch_id)
    print(f"batch_id: {batch.id}")
    print(f"status: {batch.status}")
    print(f"request_counts: {batch.request_counts}")
    print(f"output_file_id: {batch.output_file_id}")
    print(f"error_file_id: {batch.error_file_id}")


def write_file_content(client: OpenAI, file_id: str, output_path: Path) -> None:
    file_response = client.files.content(file_id)
    content = getattr(file_response, "content", None)
    if content is None:
        content = file_response.read()
    output_path.write_bytes(content)


def extract_text_from_response_body(body: dict[str, Any]) -> str:
    if "output_text" in body:
        return body["output_text"]

    output = body.get("output", [])
    for item in output:
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"}:
                return content.get("text", "")
    return ""


def parse_output_jsonl_to_csv(output_jsonl: str, output_csv: str, error_csv: str) -> None:
    rows = []
    error_rows = []
    with open(output_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            result = json.loads(line)
            article_id = result.get("custom_id", "")
            error = result.get("error")
            if error:
                error_rows.append({"article_id": article_id, "error": json.dumps(error, ensure_ascii=False)})
                continue

            response = result.get("response", {})
            body = response.get("body", {})
            text = extract_text_from_response_body(body)
            try:
                features = json.loads(text)
                features["article_id"] = article_id
                rows.append(features)
            except json.JSONDecodeError:
                error_rows.append({"article_id": article_id, "error": text})

    pd.DataFrame(rows).to_csv(output_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(error_rows).to_csv(error_csv, index=False, encoding="utf-8-sig")
    print(f"features saved: {output_csv} rows={len(rows)}")
    print(f"errors saved: {error_csv} rows={len(error_rows)}")


def download_batch(args: argparse.Namespace) -> None:
    client = OpenAI()
    batch = client.batches.retrieve(args.batch_id)
    if not batch.output_file_id:
        print(f"batch status: {batch.status}")
        print("尚未有 output_file_id，請等 batch completed 後再下載。")
        return

    output_jsonl_path = Path(args.output_jsonl)
    write_file_content(client, batch.output_file_id, output_jsonl_path)
    print(f"downloaded output jsonl: {output_jsonl_path}")

    if batch.error_file_id:
        error_jsonl_path = Path(args.error_jsonl)
        write_file_content(client, batch.error_file_id, error_jsonl_path)
        print(f"downloaded error jsonl: {error_jsonl_path}")

    parse_output_jsonl_to_csv(
        output_jsonl=args.output_jsonl,
        output_csv=args.output_csv,
        error_csv=args.error_csv,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract PTT Stock LLM features with OpenAI Batch API.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    make_parser = subparsers.add_parser("make-jsonl")
    make_parser.add_argument("--input", default="ptt_stock_2025_ml_dataset_merged.xlsx")
    make_parser.add_argument("--output-jsonl", default="ptt_stock_llm_batch_requests.jsonl")
    make_parser.add_argument("--model", default="gpt-5.4-mini")
    make_parser.add_argument("--content-chars", type=int, default=800)
    make_parser.add_argument("--start-row", type=int, default=0)
    make_parser.add_argument("--max-rows", type=int, default=0)
    make_parser.add_argument("--max-output-tokens", type=int, default=300)
    make_parser.set_defaults(func=make_jsonl)

    submit_parser = subparsers.add_parser("submit")
    submit_parser.add_argument("--jsonl", default="ptt_stock_llm_batch_requests.jsonl")
    submit_parser.add_argument("--completion-window", default="24h")
    submit_parser.set_defaults(func=submit_batch)

    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--batch-id", required=True)
    status_parser.set_defaults(func=show_status)

    download_parser = subparsers.add_parser("download")
    download_parser.add_argument("--batch-id", required=True)
    download_parser.add_argument("--output-jsonl", default="ptt_stock_llm_batch_results.jsonl")
    download_parser.add_argument("--error-jsonl", default="ptt_stock_llm_batch_errors.jsonl")
    download_parser.add_argument("--output-csv", default="ptt_stock_llm_features.csv")
    download_parser.add_argument("--error-csv", default="ptt_stock_llm_feature_errors.csv")
    download_parser.set_defaults(func=download_batch)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

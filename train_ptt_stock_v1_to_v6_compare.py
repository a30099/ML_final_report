import argparse
from math import ceil
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


BASE_NUMERIC_COLS = [
    "post_hour",
    "post_weekday",
    "is_weekend",
    "is_reply",
    "title_len_char",
    "content_len_char",
    "title_has_question",
    "title_has_exclamation",
    "title_has_number",
    "stock_code_count",
    "has_stock_code",
    "author_article_count_before",
    "author_avg_comments_before",
    "author_avg_push_ratio_before",
    "board_articles_prev_1h",
    "board_articles_prev_24h",
    "is_tw_trading_day",
    "is_tw_market_open_at_post_time",
    "taiex_ret_1d_asof",
    "taiex_ret_5d_asof",
    "taiex_volatility_20d_asof",
    "sp500_ret_1d_asof",
    "sp500_ret_5d_asof",
    "sp500_volatility_20d_asof",
    "nasdaq_ret_1d_asof",
    "nasdaq_ret_5d_asof",
    "nasdaq_volatility_20d_asof",
    "sox_ret_1d_asof",
    "sox_ret_5d_asof",
    "sox_volatility_20d_asof",
    "tsm_adr_ret_1d_asof",
    "tsm_adr_ret_5d_asof",
    "tsm_adr_volatility_20d_asof",
]

BASE_CATEGORICAL_COLS = ["title_tag", "session_phase"]
EARLY_10M_COLS = ["early_comment_count_10m", "early_push_count_10m", "early_boo_count_10m"]
EARLY_30M_COLS = ["early_comment_count_30m"]

LLM_NUMERIC_COLS = [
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
]

LLM_CATEGORICAL_COLS = [
    "llm_primary_topic",
    "llm_sentiment_direction",
    "llm_main_intent",
]

VERSION_SPECS = {
    1: {
        "name": "v1_cold_start",
        "model_type": "lightgbm",
        "short_name": "V1 Cold-start",
        "description": "Cold-start：標題 NLP + 內文 NLP + 發文當下已知特徵",
        "extra_numeric_cols": [],
        "use_llm_features": False,
    },
    2: {
        "name": "v2_early_10m",
        "model_type": "lightgbm",
        "short_name": "V2 Early 10m",
        "description": "V1 + 發文後 10 分鐘總留言數、推文數、噓文數",
        "extra_numeric_cols": EARLY_10M_COLS,
        "use_llm_features": False,
    },
    3: {
        "name": "v3_early_30m",
        "model_type": "lightgbm",
        "short_name": "V3 Early 30m",
        "description": "V2 + 發文後 30 分鐘總留言數",
        "extra_numeric_cols": EARLY_10M_COLS + EARLY_30M_COLS,
        "use_llm_features": False,
    },
    4: {
        "name": "v4_lightgbm_early_30m_llm",
        "model_type": "lightgbm",
        "short_name": "V4 LightGBM",
        "description": "V3 + LLM 語意特徵；模型為 LightGBM",
        "extra_numeric_cols": EARLY_10M_COLS + EARLY_30M_COLS,
        "use_llm_features": True,
    },
    5: {
        "name": "v5_xgboost_early_30m_llm",
        "model_type": "xgboost",
        "short_name": "V5 XGBoost",
        "description": "與 V4 完全相同特徵；模型改為 XGBoost",
        "extra_numeric_cols": EARLY_10M_COLS + EARLY_30M_COLS,
        "use_llm_features": True,
    },
    6: {
        "name": "v6_catboost_early_30m_llm",
        "model_type": "catboost",
        "short_name": "V6 CatBoost",
        "description": "與 V4 完全相同特徵；模型改為 CatBoost",
        "extra_numeric_cols": EARLY_10M_COLS + EARLY_30M_COLS,
        "use_llm_features": True,
    },
}


def read_input_table(input_path: str) -> pd.DataFrame:
    path = Path(input_path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def ptt_score_label_from_net_score(net_score: float) -> str:
    if net_score >= 100:
        return "爆"
    if net_score <= -100:
        return "XX"
    if -19 <= net_score <= -11:
        return "X1"
    if -99 <= net_score <= -20:
        return f"X{int(abs(net_score) // 10)}"
    return "normal"


def add_net_score_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["push_count"] = pd.to_numeric(df["push_count"], errors="coerce").fillna(0)
    df["boo_count"] = pd.to_numeric(df["boo_count"], errors="coerce").fillna(0)
    df["comment_count_total"] = pd.to_numeric(df["comment_count_total"], errors="coerce").fillna(0)
    df["net_score"] = df["push_count"] - df["boo_count"]
    df["ptt_score_label_by_net_score"] = df["net_score"].apply(ptt_score_label_from_net_score)
    df["is_hot_net_score"] = ((df["net_score"] >= 100) | (df["net_score"] <= -11)).astype(int)
    return df


def load_dataset(input_path: str, llm_features_csv: str | None) -> pd.DataFrame:
    df = read_input_table(input_path)
    if "content" not in df.columns:
        raise ValueError("這版程式需要 content 欄位，因為 NLP 會同時使用標題與內文。")

    if llm_features_csv:
        llm_df = pd.read_csv(llm_features_csv)
        df = df.merge(llm_df, on="article_id", how="left")

    df["post_time"] = pd.to_datetime(df["post_time"])
    df["post_date"] = pd.to_datetime(df["post_date"])
    df = add_net_score_targets(df)
    return df.sort_values("post_time").reset_index(drop=True)


def make_time_split(df: pd.DataFrame, train_end: str, valid_end: str) -> pd.Series:
    train_end_ts = pd.Timestamp(train_end)
    valid_end_ts = pd.Timestamp(valid_end)
    split = pd.Series("test", index=df.index)
    split[df["post_date"] < train_end_ts] = "train"
    split[(df["post_date"] >= train_end_ts) & (df["post_date"] < valid_end_ts)] = "valid"
    return split


def clean_text(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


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


def check_required_columns(df: pd.DataFrame, required_cols: list[str]) -> None:
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"資料缺少欄位：{missing_cols}")


def fit_tfidf_svd(
    train_text: pd.Series,
    valid_text: pd.Series,
    test_text: pd.Series,
    max_features: int,
    svd_components: int,
    prefix: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict]:
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=5,
        max_features=max_features,
        sublinear_tf=True,
    )
    train_tfidf = vectorizer.fit_transform(train_text)
    valid_tfidf = vectorizer.transform(valid_text)
    test_tfidf = vectorizer.transform(test_text)

    n_components = min(svd_components, max(1, train_tfidf.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=42, n_iter=3)
    train_features = svd.fit_transform(train_tfidf)
    valid_features = svd.transform(valid_tfidf)
    test_features = svd.transform(test_tfidf)
    feature_names = [f"{prefix}_svd_{i + 1:03d}" for i in range(n_components)]
    transformer = {"vectorizer": vectorizer, "svd": svd, "feature_names": feature_names}
    return train_features, valid_features, test_features, feature_names, transformer


def build_feature_matrix(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    content_chars: int,
    title_max_features: int,
    content_max_features: int,
    title_svd_components: int,
    content_svd_components: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], dict]:
    train_title, valid_title, test_title, title_names, title_transformer = fit_tfidf_svd(
        make_title_text(train_df),
        make_title_text(valid_df),
        make_title_text(test_df),
        title_max_features,
        title_svd_components,
        "title_nlp",
    )
    train_content, valid_content, test_content, content_names, content_transformer = fit_tfidf_svd(
        make_content_text(train_df, content_chars),
        make_content_text(valid_df, content_chars),
        make_content_text(test_df, content_chars),
        content_max_features,
        content_svd_components,
        "content_nlp",
    )

    numeric_imputer = SimpleImputer(strategy="median")
    train_numeric = numeric_imputer.fit_transform(train_df[numeric_cols])
    valid_numeric = numeric_imputer.transform(valid_df[numeric_cols])
    test_numeric = numeric_imputer.transform(test_df[numeric_cols])

    train_cat = pd.get_dummies(
        train_df[categorical_cols].fillna("missing").astype(str),
        prefix=categorical_cols,
    )
    cat_columns = train_cat.columns.tolist()
    valid_cat = pd.get_dummies(
        valid_df[categorical_cols].fillna("missing").astype(str),
        prefix=categorical_cols,
    ).reindex(columns=cat_columns, fill_value=0)
    test_cat = pd.get_dummies(
        test_df[categorical_cols].fillna("missing").astype(str),
        prefix=categorical_cols,
    ).reindex(columns=cat_columns, fill_value=0)

    feature_names = title_names + content_names + numeric_cols + cat_columns
    train_X = pd.DataFrame(
        np.hstack([train_title, train_content, train_numeric, train_cat.to_numpy(dtype=float)]),
        columns=feature_names,
    )
    valid_X = pd.DataFrame(
        np.hstack([valid_title, valid_content, valid_numeric, valid_cat.to_numpy(dtype=float)]),
        columns=feature_names,
    )
    test_X = pd.DataFrame(
        np.hstack([test_title, test_content, test_numeric, test_cat.to_numpy(dtype=float)]),
        columns=feature_names,
    )

    preprocessors = {
        "title_transformer": title_transformer,
        "content_transformer": content_transformer,
        "numeric_imputer": numeric_imputer,
        "cat_columns": cat_columns,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "feature_names": feature_names,
        "content_chars": content_chars,
    }
    return train_X, valid_X, test_X, feature_names, preprocessors


def top_fraction_pred_label(y_score: np.ndarray, top_fraction: float) -> np.ndarray:
    pred_label = np.zeros(len(y_score), dtype=int)
    k = max(1, int(len(y_score) * top_fraction))
    top_idx = np.argsort(y_score)[-k:]
    pred_label[top_idx] = 1
    return pred_label


def evaluate_regression(y_true_count: np.ndarray, pred_log: np.ndarray) -> dict[str, float]:
    true_log = np.log1p(y_true_count)
    pred_log_clipped = np.maximum(pred_log, 0)
    pred_count = np.expm1(pred_log_clipped)
    return {
        "mae_log": mean_absolute_error(true_log, pred_log_clipped),
        "rmse_log": float(np.sqrt(mean_squared_error(true_log, pred_log_clipped))),
        "rmsle": float(np.sqrt(mean_squared_error(true_log, pred_log_clipped))),
        "r2_log": r2_score(true_log, pred_log_clipped),
        "mae_comment_count": mean_absolute_error(y_true_count, pred_count),
        "rmse_comment_count": float(np.sqrt(mean_squared_error(y_true_count, pred_count))),
        "median_ae_comment_count": median_absolute_error(y_true_count, pred_count),
        "spearman_comment_count": pd.Series(y_true_count).corr(pd.Series(pred_count), method="spearman"),
    }


def evaluate_classifier(y_true: np.ndarray, pred_prob: np.ndarray) -> dict[str, float]:
    pred_label_05 = (pred_prob >= 0.5).astype(int)
    pred_label_top_5pct = top_fraction_pred_label(pred_prob, 0.05)
    pred_label_top_10pct = top_fraction_pred_label(pred_prob, 0.10)
    tn, fp, fn, tp = confusion_matrix(y_true, pred_label_05, labels=[0, 1]).ravel()
    positive_rate = float(np.mean(y_true))
    precision_top_5pct = precision_score(y_true, pred_label_top_5pct, zero_division=0)
    precision_top_10pct = precision_score(y_true, pred_label_top_10pct, zero_division=0)
    recall_top_5pct = recall_score(y_true, pred_label_top_5pct, zero_division=0)
    recall_top_10pct = recall_score(y_true, pred_label_top_10pct, zero_division=0)
    return {
        "positive_rate": positive_rate,
        "roc_auc": roc_auc_score(y_true, pred_prob),
        "pr_auc": average_precision_score(y_true, pred_prob),
        "log_loss": log_loss(y_true, pred_prob, labels=[0, 1]),
        "brier_score": brier_score_loss(y_true, pred_prob),
        "accuracy_0_5": accuracy_score(y_true, pred_label_05),
        "balanced_accuracy_0_5": balanced_accuracy_score(y_true, pred_label_05),
        "precision_0_5": precision_score(y_true, pred_label_05, zero_division=0),
        "recall_0_5": recall_score(y_true, pred_label_05, zero_division=0),
        "specificity_0_5": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1_0_5": f1_score(y_true, pred_label_05, zero_division=0),
        "f2_0_5": fbeta_score(y_true, pred_label_05, beta=2, zero_division=0),
        "mcc_0_5": matthews_corrcoef(y_true, pred_label_05),
        "tn_0_5": int(tn),
        "fp_0_5": int(fp),
        "fn_0_5": int(fn),
        "tp_0_5": int(tp),
        "precision_at_top_5pct": precision_top_5pct,
        "recall_at_top_5pct": recall_top_5pct,
        "lift_at_top_5pct": precision_top_5pct / positive_rate if positive_rate else 0.0,
        "precision_at_top_10pct": precision_top_10pct,
        "recall_at_top_10pct": recall_top_10pct,
        "lift_at_top_10pct": precision_top_10pct / positive_rate if positive_rate else 0.0,
    }


def blue_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("sample_blue", ["#f7fbff", "#86bee0"])


def save_single_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    row_sum = cm.sum(axis=1, keepdims=True)
    row_pct = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0) * 100

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(row_pct, cmap=blue_cmap(), vmin=0, vmax=100)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1], labels=["Not hot", "Hot"])
    ax.set_yticks([0, 1], labels=["Not hot", "Hot"])
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(2):
        for j in range(2):
            text_color = "white" if row_pct[i, j] >= 50 else "#222222"
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({row_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=text_color,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row percentage (%)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrices_grid(records: list[dict], output_path: Path, title: str, threshold_mode: str) -> None:
    n = len(records)
    ncols = 2 if n <= 4 else 3
    nrows = ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.4 * nrows))
    axes_arr = np.array(axes).reshape(-1)
    ims = []

    for ax, record in zip(axes_arr, records):
        y_true = record["y_true"]
        pred_prob = record["pred_prob"]
        if threshold_mode == "top10pct":
            y_pred = top_fraction_pred_label(pred_prob, 0.10)
        else:
            y_pred = (pred_prob >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        row_sum = cm.sum(axis=1, keepdims=True)
        row_pct = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0) * 100
        im = ax.imshow(row_pct, cmap=blue_cmap(), vmin=0, vmax=100)
        ims.append(im)
        ax.set_title(record["short_name"], fontsize=13)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks([0, 1], labels=["Not hot", "Hot"])
        ax.set_yticks([0, 1], labels=["Not hot", "Hot"])
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)

        for i in range(2):
            for j in range(2):
                text_color = "white" if row_pct[i, j] >= 50 else "#222222"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({row_pct[i, j]:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color=text_color,
                )

    for ax in axes_arr[n:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=17)
    cbar = fig.colorbar(ims[0], ax=axes_arr.tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("Row percentage (%)")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(metrics_df: pd.DataFrame, output_path: Path, split: str) -> None:
    plot_df = metrics_df[metrics_df["split"] == split].copy().sort_values("version")
    metrics = ["hot_roc_auc", "hot_pr_auc", "hot_f1_0_5", "hot_recall_0_5", "hot_precision_at_top_10pct"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(plot_df))
    width = 0.14
    for idx, metric in enumerate(metrics):
        ax.bar(x + (idx - 2) * width, plot_df[metric], width=width, label=metric)
    ax.set_title(f"Classification metric comparison ({split})")
    ax.set_xticks(x, labels=plot_df["version_short_name"], rotation=15, ha="right")
    ax.set_ylabel("Metric value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_regression_metric_comparison(metrics_df: pd.DataFrame, output_path: Path, split: str) -> None:
    plot_df = metrics_df[metrics_df["split"] == split].copy().sort_values("version")
    metrics = ["reg_mae_log", "reg_rmse_log", "reg_r2_log", "reg_spearman_comment_count"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(plot_df))
    width = 0.18
    for idx, metric in enumerate(metrics):
        ax.bar(x + (idx - 1.5) * width, plot_df[metric], width=width, label=metric)
    ax.set_title(f"Regression metric comparison ({split})")
    ax.set_xticks(x, labels=plot_df["version_short_name"], rotation=15, ha="right")
    ax.set_ylabel("Metric value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(records: list[dict], output_roc: Path, output_pr: Path) -> None:
    fig_roc, ax_roc = plt.subplots(figsize=(6.5, 5.5))
    fig_pr, ax_pr = plt.subplots(figsize=(6.5, 5.5))
    for record in records:
        y_true = record["y_true"]
        pred_prob = record["pred_prob"]
        fpr, tpr, _ = roc_curve(y_true, pred_prob)
        precision, recall, _ = precision_recall_curve(y_true, pred_prob)
        ax_roc.plot(fpr, tpr, label=f'{record["short_name"]} AUC={roc_auc_score(y_true, pred_prob):.3f}')
        ax_pr.plot(recall, precision, label=f'{record["short_name"]} AP={average_precision_score(y_true, pred_prob):.3f}')
    ax_roc.plot([0, 1], [0, 1], linestyle="--")
    ax_roc.set_title("ROC curves (test)")
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.legend()
    fig_roc.tight_layout()
    fig_roc.savefig(output_roc, dpi=180, bbox_inches="tight")
    plt.close(fig_roc)

    base_rate = float(np.mean(records[0]["y_true"]))
    ax_pr.axhline(base_rate, linestyle="--", label=f"Base rate={base_rate:.3f}")
    ax_pr.set_title("Precision-Recall curves (test)")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend()
    fig_pr.tight_layout()
    fig_pr.savefig(output_pr, dpi=180, bbox_inches="tight")
    plt.close(fig_pr)


def plot_feature_importance(importance_df: pd.DataFrame, output_path: Path, title: str, top_n: int) -> None:
    top_df = importance_df.head(top_n).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(5, 0.28 * top_n)))
    ax.barh(top_df["feature"], top_df["importance"])
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def positive_class_weight(y_train: pd.Series | np.ndarray) -> float:
    y = np.asarray(y_train).astype(int)
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    if positives == 0:
        return 1.0
    return max(1.0, negatives / positives)


def make_regressor(model_type: str):
    if model_type == "lightgbm":
        return LGBMRegressor(
            objective="regression",
            n_estimators=200,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
    if model_type == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=200,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=1,
            tree_method="hist",
        )
    if model_type == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(
            loss_function="RMSE",
            iterations=200,
            learning_rate=0.04,
            depth=6,
            random_seed=42,
            thread_count=1,
            verbose=False,
        )
    raise ValueError(f"未知 model_type：{model_type}")


def make_classifier(model_type: str, y_train: pd.Series | np.ndarray):
    class_weight = positive_class_weight(y_train)
    if model_type == "lightgbm":
        return LGBMClassifier(
            objective="binary",
            n_estimators=200,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
    if model_type == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=200,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=class_weight,
            random_state=42,
            n_jobs=1,
            tree_method="hist",
        )
    if model_type == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            loss_function="Logloss",
            iterations=200,
            learning_rate=0.04,
            depth=6,
            class_weights=[1.0, class_weight],
            random_seed=42,
            thread_count=1,
            verbose=False,
        )
    raise ValueError(f"未知 model_type：{model_type}")


def get_model_importance(model, model_type: str) -> np.ndarray:
    if model_type == "catboost":
        return np.asarray(model.get_feature_importance())
    return np.asarray(model.feature_importances_)


def train_one_version(
    df: pd.DataFrame,
    version: int,
    output_root: Path,
    content_chars: int,
    title_max_features: int,
    content_max_features: int,
    title_svd_components: int,
    content_svd_components: int,
    top_importance_n: int,
) -> tuple[pd.DataFrame, dict]:
    spec = VERSION_SPECS[version]
    version_dir = output_root / spec["name"]
    version_dir.mkdir(parents=True, exist_ok=True)

    numeric_cols = BASE_NUMERIC_COLS + spec["extra_numeric_cols"]
    categorical_cols = BASE_CATEGORICAL_COLS.copy()
    if spec["use_llm_features"]:
        numeric_cols += LLM_NUMERIC_COLS
        categorical_cols += LLM_CATEGORICAL_COLS

    check_required_columns(df, numeric_cols + categorical_cols + ["content"])

    train_df = df[df["split"] == "train"].copy()
    valid_df = df[df["split"] == "valid"].copy()
    test_df = df[df["split"] == "test"].copy()

    train_hot = train_df["is_hot_net_score"].astype(int)
    valid_hot = valid_df["is_hot_net_score"].astype(int)
    test_hot = test_df["is_hot_net_score"].astype(int)

    train_X, valid_X, test_X, feature_names, preprocessors = build_feature_matrix(
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        content_chars=content_chars,
        title_max_features=title_max_features,
        content_max_features=content_max_features,
        title_svd_components=title_svd_components,
        content_svd_components=content_svd_components,
    )

    model_type = spec["model_type"]
    train_X_np = train_X.to_numpy(dtype=np.float32)
    valid_X_np = valid_X.to_numpy(dtype=np.float32)
    test_X_np = test_X.to_numpy(dtype=np.float32)

    regressor = make_regressor(model_type)
    classifier = make_classifier(model_type, train_hot)
    regressor.fit(train_X_np, np.log1p(train_df["comment_count_total"]))
    classifier.fit(train_X_np, train_hot)

    metrics_rows = []
    split_predictions = {}
    for split_name, split_df, split_X, split_hot in [
        ("valid", valid_df, valid_X, valid_hot),
        ("test", test_df, test_X, test_hot),
    ]:
        split_X_np = valid_X_np if split_name == "valid" else test_X_np
        reg_pred_log = regressor.predict(split_X_np)
        clf_pred_prob = classifier.predict_proba(split_X_np)[:, 1]
        reg_metrics = evaluate_regression(split_df["comment_count_total"].to_numpy(), reg_pred_log)
        clf_metrics = evaluate_classifier(split_hot.to_numpy(), clf_pred_prob)
        metrics_rows.append(
            {
                "version": version,
                "version_name": spec["name"],
                "version_short_name": spec["short_name"],
                "version_description": spec["description"],
                "model_type": model_type,
                "split": split_name,
                "rows": len(split_df),
                "feature_count": len(feature_names),
                "title_svd_components": title_svd_components,
                "content_svd_components": content_svd_components,
                "content_chars": content_chars,
                "hot_definition": "net_score>=100 or net_score<=-11",
                **{f"reg_{k}": v for k, v in reg_metrics.items()},
                **{f"hot_{k}": v for k, v in clf_metrics.items()},
            }
        )

        pred_log_clipped = np.maximum(reg_pred_log, 0)
        predictions = split_df[
            [
                "article_id",
                "post_time",
                "title",
                "title_tag",
                "comment_count_total",
                "push_count",
                "boo_count",
                "net_score",
                "ptt_score_label_by_net_score",
                "is_hot_net_score",
                "list_nrec_raw",
            ]
        ].copy()
        predictions["version"] = version
        predictions["version_name"] = spec["name"]
        predictions["version_short_name"] = spec["short_name"]
        predictions["pred_log_comment_count"] = pred_log_clipped
        predictions["pred_comment_count"] = np.expm1(pred_log_clipped)
        predictions["pred_hot_probability"] = clf_pred_prob
        predictions["pred_hot_label_0_5"] = (clf_pred_prob >= 0.5).astype(int)
        predictions["pred_hot_label_top_10pct"] = top_fraction_pred_label(clf_pred_prob, 0.10)
        predictions = predictions.sort_values("pred_hot_probability", ascending=False)
        predictions.to_csv(version_dir / f"{split_name}_predictions.csv", index=False, encoding="utf-8-sig")
        split_predictions[split_name] = predictions

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(version_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")

    hot_importance = pd.DataFrame({"feature": feature_names, "importance": get_model_importance(classifier, model_type)}).sort_values("importance", ascending=False)
    reg_importance = pd.DataFrame({"feature": feature_names, "importance": get_model_importance(regressor, model_type)}).sort_values("importance", ascending=False)
    hot_importance.to_csv(version_dir / "feature_importance_hot_classifier.csv", index=False, encoding="utf-8-sig")
    reg_importance.to_csv(version_dir / "feature_importance_regression.csv", index=False, encoding="utf-8-sig")
    plot_feature_importance(hot_importance, version_dir / "feature_importance_hot_classifier.png", f"Hot classifier feature importance - {spec['short_name']}", top_importance_n)
    plot_feature_importance(reg_importance, version_dir / "feature_importance_regression.png", f"Regression feature importance - {spec['short_name']}", top_importance_n)

    test_predictions = split_predictions["test"]
    save_single_confusion_matrix(
        test_predictions["is_hot_net_score"].to_numpy(),
        test_predictions["pred_hot_label_0_5"].to_numpy(),
        version_dir / "confusion_matrix_test_threshold_0_50.png",
        f"Confusion Matrix - {spec['short_name']} - threshold 0.50",
    )
    save_single_confusion_matrix(
        test_predictions["is_hot_net_score"].to_numpy(),
        test_predictions["pred_hot_label_top_10pct"].to_numpy(),
        version_dir / "confusion_matrix_test_top10pct.png",
        f"Confusion Matrix - {spec['short_name']} - top 10%",
    )

    joblib.dump(
        {
            "version": version,
            "version_name": spec["name"],
            "version_short_name": spec["short_name"],
            "model_type": model_type,
            "regressor": regressor,
            "classifier": classifier,
            "preprocessors": preprocessors,
            "hot_definition": "net_score>=100 or net_score<=-11",
        },
        version_dir / "model_bundle.joblib",
    )

    plot_record = {
        "version": version,
        "short_name": spec["short_name"],
        "y_true": test_predictions["is_hot_net_score"].to_numpy(),
        "pred_prob": test_predictions["pred_hot_probability"].to_numpy(),
    }
    print(metrics_df.to_string(index=False))
    return metrics_df, plot_record


def train_versions(
    input_path: str,
    output_dir: str,
    versions: list[int],
    llm_features_csv: str | None,
    content_chars: int,
    train_end: str,
    valid_end: str,
    title_max_features: int,
    content_max_features: int,
    title_svd_components: int,
    content_svd_components: int,
    top_importance_n: int,
) -> None:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    if any(VERSION_SPECS[v]["use_llm_features"] for v in versions) and not llm_features_csv:
        raise ValueError("要訓練 V4/V5/V6，請用 --llm-features 指定 LLM 特徵 CSV。")

    df = load_dataset(input_path, llm_features_csv)
    df["split"] = make_time_split(df, train_end, valid_end)

    label_distribution = df.groupby(["split", "ptt_score_label_by_net_score"]).size().unstack(fill_value=0).reset_index()
    label_distribution.to_csv(output_root / "net_score_label_distribution.csv", index=False, encoding="utf-8-sig")

    all_metrics = []
    plot_records = []
    for version in versions:
        metrics_df, plot_record = train_one_version(
            df=df,
            version=version,
            output_root=output_root,
            content_chars=content_chars,
            title_max_features=title_max_features,
            content_max_features=content_max_features,
            title_svd_components=title_svd_components,
            content_svd_components=content_svd_components,
            top_importance_n=top_importance_n,
        )
        all_metrics.append(metrics_df)
        plot_records.append(plot_record)

    metrics_summary = pd.concat(all_metrics, ignore_index=True)
    metrics_summary.to_csv(output_root / "all_versions_metrics_summary.csv", index=False, encoding="utf-8-sig")
    plot_metric_comparison(metrics_summary, output_root / "classification_metrics_test.png", "test")
    plot_regression_metric_comparison(metrics_summary, output_root / "regression_metrics_test.png", "test")
    plot_roc_pr_curves(plot_records, output_root / "roc_curves_test.png", output_root / "precision_recall_curves_test.png")
    save_confusion_matrices_grid(plot_records, output_root / "confusion_matrices_test_threshold_0_50.png", "Confusion Matrices (count and row percentage) - threshold 0.50", "0.50")
    save_confusion_matrices_grid(plot_records, output_root / "confusion_matrices_test_top10pct.png", "Confusion Matrices (count and row percentage) - predicted top 10%", "top10pct")

    if all(v in versions for v in [1, 2, 3, 4]):
        v1234_metrics = metrics_summary[metrics_summary["version"].isin([1, 2, 3, 4])].copy()
        v1234_metrics.to_csv(output_root / "v1_v2_v3_v4_timing_comparison_metrics.csv", index=False, encoding="utf-8-sig")
        v1234_records = [record for record in plot_records if record["version"] in [1, 2, 3, 4]]
        plot_metric_comparison(v1234_metrics, output_root / "v1_v2_v3_v4_classification_metrics_test.png", "test")
        plot_regression_metric_comparison(v1234_metrics, output_root / "v1_v2_v3_v4_regression_metrics_test.png", "test")
        plot_roc_pr_curves(v1234_records, output_root / "v1_v2_v3_v4_roc_curves_test.png", output_root / "v1_v2_v3_v4_precision_recall_curves_test.png")
        save_confusion_matrices_grid(v1234_records, output_root / "v1_v2_v3_v4_confusion_matrices_test_threshold_0_50.png", "V1-V4 Confusion Matrices - threshold 0.50", "0.50")
        save_confusion_matrices_grid(v1234_records, output_root / "v1_v2_v3_v4_confusion_matrices_test_top10pct.png", "V1-V4 Confusion Matrices - predicted top 10%", "top10pct")

    if all(v in versions for v in [4, 5, 6]):
        v456_metrics = metrics_summary[metrics_summary["version"].isin([4, 5, 6])].copy()
        v456_metrics.to_csv(output_root / "v4_v5_v6_model_comparison_metrics.csv", index=False, encoding="utf-8-sig")
        v456_records = [record for record in plot_records if record["version"] in [4, 5, 6]]
        plot_metric_comparison(v456_metrics, output_root / "v4_v5_v6_classification_metrics_test.png", "test")
        plot_regression_metric_comparison(v456_metrics, output_root / "v4_v5_v6_regression_metrics_test.png", "test")
        plot_roc_pr_curves(v456_records, output_root / "v4_v5_v6_roc_curves_test.png", output_root / "v4_v5_v6_precision_recall_curves_test.png")
        save_confusion_matrices_grid(v456_records, output_root / "v4_v5_v6_confusion_matrices_test_threshold_0_50.png", "V4-V6 Confusion Matrices - threshold 0.50", "0.50")
        save_confusion_matrices_grid(v456_records, output_root / "v4_v5_v6_confusion_matrices_test_top10pct.png", "V4-V6 Confusion Matrices - predicted top 10%", "top10pct")
    print("\nall version metrics saved to:", output_root / "all_versions_metrics_summary.csv")
    print("visualizations saved to:", output_root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="ptt_stock_2025_ml_dataset_merged.xlsx")
    parser.add_argument("--output-dir", default="ptt_stock_v1_to_v6_outputs")
    parser.add_argument("--versions", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--llm-features", default=None)
    parser.add_argument("--content-chars", type=int, default=1200)
    parser.add_argument("--train-end", default="2025-10-01")
    parser.add_argument("--valid-end", default="2025-12-01")
    parser.add_argument("--title-max-features", type=int, default=5000)
    parser.add_argument("--content-max-features", type=int, default=12000)
    parser.add_argument("--title-svd-components", type=int, default=20)
    parser.add_argument("--content-svd-components", type=int, default=50)
    parser.add_argument("--top-importance-n", type=int, default=30)
    args = parser.parse_args()

    train_versions(
        input_path=args.input,
        output_dir=args.output_dir,
        versions=args.versions,
        llm_features_csv=args.llm_features,
        content_chars=args.content_chars,
        train_end=args.train_end,
        valid_end=args.valid_end,
        title_max_features=args.title_max_features,
        content_max_features=args.content_max_features,
        title_svd_components=args.title_svd_components,
        content_svd_components=args.content_svd_components,
        top_importance_n=args.top_importance_n,
    )


if __name__ == "__main__":
    main()

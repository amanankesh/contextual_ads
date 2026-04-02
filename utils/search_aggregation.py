"""Rolling-window aggregation and clip-overlap helpers for search UIs."""

import ast
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import torch


def get_end_timestamp(x, wsize):
    try:
        hh_mm_ss, ff = x.rsplit(":", 1)
        timecode = datetime.strptime(hh_mm_ss, "%H:%M:%S") + timedelta(seconds=wsize)
        return timecode.strftime("%H:%M:%S") + f":{ff}"
    except Exception:
        return "unknown"


def ensure_row_dimension(tensor):
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    return tensor


def get_seconds(row, chunk_duration=5):
    try:
        return row["chunk_num"] * chunk_duration + int(row["frame_num"])
    except Exception:
        return row["chunk_num"] * chunk_duration + 5


day_night_dict = {
    1: "day",
    0: "night",
    -1: "unknown",
    "1": "day",
    "0": "night",
    "-1": "unknown",
    1.0: "day",
    0.0: "night",
    -1.0: "unknown",
    -100: "NA",
}


def custom_count(series, wsize=10):
    count_dict = {}
    for value in series:
        try:
            value = ast.literal_eval(value)
        except Exception:
            pass

        if isinstance(value, list):
            for item in set(value):
                count_dict[item] = count_dict.get(item, 0) + 1
        else:
            day_value = day_night_dict.get(value)
            value = day_value if day_value is not None else value
            count_dict[value] = count_dict.get(value, 0) + 1

    return {key: (count / wsize) * 100 for key, count in count_dict.items()}


def get_feature_availability(array, threshold=0.1):
    count_above_threshold = np.sum(array > threshold)
    return count_above_threshold / len(array) * 100


def assign_similarity(row, query_val):
    return query_val[1] if (row["movie"], row["video"], str(row["frame_num"])) in query_val[0] else 0


def sentiment_percentage(series, wsize=10):
    return 100 * series[series.isin(["positive", "neutral"])].count() / wsize


def get_overall_sentiment(series):
    mode = series.mode()
    return mode.iloc[0] if not mode.empty else None


def aggregate_results(df, wsize, metadata_columns, columns_to_aggregate):
    mask = df["second"].add(wsize - 1).isin(df["second"]).reset_index(drop=True)
    df.rename(columns={"second": "start_second", "timestamp": "start_timestamp"}, inplace=True)
    df["end_second"] = df["start_second"] + wsize - 1
    df["end_timestamp"] = df["start_timestamp"].apply(lambda x: get_end_timestamp(x, wsize - 1))
    rolling_agg = df[columns_to_aggregate].apply(
        lambda x: [custom_count(x.iloc[start : start + wsize], wsize) for start in range(0, len(x) - wsize + 1)],
        axis=0,
    )
    desc_agg = (
        df[["description"]]
        .apply(lambda x: [" ".join(x.iloc[start : start + wsize]) for start in range(0, len(x) - wsize + 1)], axis=0)
        .reset_index(drop=True)
    )
    sentiment_agg = (
        df[["sentiment"]]
        .apply(
            lambda x: [sentiment_percentage(x.iloc[start : start + wsize], wsize) for start in range(0, len(x) - wsize + 1)],
            axis=0,
        )
        .copy()
        .reset_index(drop=True)
    )
    sentiment_agg.columns = ["non-negative_sentiment%"]
    overall_sentiment_agg = (
        df[["sentiment"]]
        .apply(
            lambda x: [get_overall_sentiment(x.iloc[start : start + wsize]) for start in range(0, len(x) - wsize + 1)],
            axis=0,
        )
        .copy()
        .reset_index(drop=True)
    )
    overall_sentiment_agg.columns = ["overall_sentiment"]
    agg_df = pd.concat(
        [
            df[metadata_columns].reset_index(drop=True),
            sentiment_agg,
            overall_sentiment_agg,
            rolling_agg,
            desc_agg,
            df[["start_timestamp", "end_timestamp"]].reset_index(drop=True),
        ],
        axis=1,
    )
    return agg_df[mask].dropna()


def find_overlapping_clips(df, wsize, slack=0, similarity_column="similarity_future_moving_avg"):
    start = df["start_second"].to_numpy()[:, None]
    end = df["end_second"].to_numpy()[:, None] + 1

    overlap_label = [False]
    selected_indices = [0]
    for i in range(1, len(df)):
        previous_end = end[selected_indices[-1]]
        current_start = start[i]

        if current_start <= previous_end - slack:
            if df.iloc[i][similarity_column] > df.iloc[selected_indices[-1]][similarity_column]:
                overlap_label[selected_indices[-1]] = True
                selected_indices[-1] = i
                overlap_label.append(False)
            else:
                overlap_label.append(True)
        else:
            selected_indices.append(i)
            overlap_label.append(False)
    df["overlap"] = overlap_label
    return df

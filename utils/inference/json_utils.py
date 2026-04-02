"""JSON normalization helpers for Gemini frame outputs."""

import ast
import re

import pandas as pd


def json_to_dict(x):
    if isinstance(x, dict):
        return x
    try:
        return ast.literal_eval(x)
    except Exception:
        return x


def check_json(x):
    return isinstance(x, dict)


def check_for_dict(x):
    if isinstance(x, dict):
        return x
    if isinstance(x, list):
        return {"objects_top": x, "objects_bottom": []}
    if isinstance(x, str):
        return {"objects_top": [x], "objects_bottom": []}
    return {"objects_top": [], "objects_bottom": []}


def frames_dict_removal(x):
    result_dict = dict()
    if len(x.keys()) == 1 and x.get("frames"):
        for list_item in x["frames"]:
            for key, value in list_item.items():
                result_dict[key] = value
        return result_dict
    if len(x.keys()) > 1 and x.get("frames"):
        print("frames found! but not removed")
        return x
    return x


def get_seconds(x, chunk_size):
    try:
        return int(re.split(r"[_\.]", x.video)[1]) * chunk_size + int(x.frame_num)
    except Exception:
        return int(re.split(r"[_\.]", x.video)[1]) * chunk_size


def expand_frames_output(df):
    df["output"] = df["output"].apply(frames_dict_removal)
    expanded_df = df["output"].apply(lambda x: pd.Series(x))
    expanded_df["video"] = df["video"]
    df = df.drop(["output"], axis=1)
    melted_df = pd.melt(expanded_df, id_vars=["video"], var_name="frame_num", value_name="output")
    melted_df = melted_df.dropna(subset=["output"])
    melted_df = melted_df.reset_index(drop=True)
    final_df = df.merge(melted_df, on=["video"])
    return final_df

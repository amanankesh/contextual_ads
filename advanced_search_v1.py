from basic_search_v1 import raw_basic_search, raw_feature_search

import sys
from utils.search_aggregation import *  # noqa: F403
import pickle
import os
import time
import torch
import pandas as pd
from functools import reduce
import psycopg2
import ast
from dotenv import load_dotenv
# pd.set_option('display.max_columns', None)
# pd.set_option('display.width', None)
# pd.set_option('display.max_colwidth', None)

load_dotenv()
_DB_CONN = None


def get_db_conn():
    global _DB_CONN
    if _DB_CONN is None:
        _DB_CONN = psycopg2.connect(
            dbname=os.environ["DB_NAME"],
            user=os.environ["DB_USER"],
            password=os.environ["PASSWORD"],
            host=os.environ["HOST"],
            port=os.environ["PORT"],
        )
    return _DB_CONN

columns_to_aggregate = ['objects', 'gender', 'scene_emotion', 'person_emotion', 'setting', 'weather', 'day_night', 'clarity_of_image', 'age_group', 'actions', 'scene_tags']
metadata_columns = ['query', 'start_second', 'end_second']

weights = {'similarity_future_moving_avg': 0.6, 'objects_future_moving_avg': 0.4, 
            'scene_emotion_future_moving_avg': 0.4, 'person_emotion_future_moving_avg': 0.4,
            'actions_future_moving_avg': 0.4, 'setting_future_moving_avg': 0.4
            }

feature_thresholds = {
        'similarity_future_moving_avg': 0.4, 'objects_future_moving_avg': 0.7, 
        'scene_emotion_future_moving_avg': 0.7, 'person_emotion_future_moving_avg': 0.7,
        'actions_future_moving_avg': 0.7, 'setting_future_moving_avg': 0.7
        }

def get_overall_threshold(df):
    valid_columns = [col for col in weights.keys() if col in df.columns]
    filtered_weights = pd.Series({col: weights[col] for col in valid_columns})

    filtered_thresholds = pd.Series({col: feature_thresholds[col] for col in valid_columns})

    overall_threshold = (filtered_weights*filtered_thresholds).sum()/(filtered_weights.sum())
    return overall_threshold


def get_weighted_mean(df):
    valid_columns = [col for col in weights.keys() if col in df.columns]
    filtered_weights = pd.Series({col: weights[col] for col in valid_columns})

    # Multiply each column by its weight and sum across columns
    weighted_sum = (df[valid_columns] * filtered_weights).sum(axis=1)

    # Compute the sum of weights
    sum_weights = filtered_weights.sum()

    # Compute weighted mean across columns
    weighted_mean = weighted_sum / sum_weights
    return weighted_mean

def get_score_by_condition(x, condition, query_len):
    y = [ast.literal_eval(s) for s in ast.literal_eval(x)]
    # print(y)
    df = pd.DataFrame(y, columns=['query', 'feature', 'score'])
    grouped = df.groupby('query', as_index=False)['score'].agg('max')
    # print(grouped)
    return grouped['score'].max() if 'OR' in condition else grouped['score'].sum()/query_len


def feature_search(query, feature, movies, pg_table, wsize=10):
    condition = ' OR '
    query_list = query
    if isinstance(query, str):
        if ',' in query:
            query_list = list(map(lambda x: x.strip(), query.split(',')))
            condition = ' OR '
        elif '+' in query:
            query_list = list(map(lambda x: x.strip(), query.split('+')))
            condition = ' AND '
        else:
            query_list = [query]
            condition = ' OR '
    elif not isinstance(query, list):
        print("Incompatible query")
        return None, 0

    query_len = len(query_list)

    feature_df_list = raw_feature_search(query_list, feature=feature, min_sim=0.8)
    feature_score_list = map(str, pd.concat(feature_df_list).itertuples(index=False, name=None))
    cursor = get_db_conn().cursor()

    #expr = condition.join(f"{feature} && ARRAY{l[feature].tolist()}::VARCHAR[]" for l in feature_df_list)
    
    expr = condition.join(f"{feature} && ARRAY{l[feature].tolist()}::text[]" for l in feature_df_list)

    movies_regex = [f'%{m}%' for m in movies]
    movies_expr = f"movie ILIKE ANY( ARRAY{movies_regex})" if movies !=[] else 'TRUE'

    
    pg_query1 = f"""
    WITH score_map(query, {feature}, {feature}_similarity) AS (
        VALUES
        {','.join(feature_score_list)}
    )
    SELECT DISTINCT pgt.* , ARRAY(
            SELECT (quote_literal(sm.query), quote_literal(sm.{feature}), sm.{feature}_similarity)
            FROM unnest(pgt.{feature}) AS uid
            JOIN score_map sm ON sm.{feature} = uid
        ) AS {feature}_similarity
    FROM {pg_table} pgt
    WHERE ({expr}) AND {movies_expr}
    LIMIT 10000
    """
    # print(pg_query)

    cursor.execute(pg_query1)
    columns = [desc[0] for desc in cursor.description]
    # cursor.fetchall()
    metadata_results = cursor.fetchall()
    meta_df1 = pd.DataFrame(metadata_results, columns=columns)

    # Compute nearby IDs (+/- 5)
    filtered_ids = set()
    for rid in meta_df1['id'].tolist():
        movie, second = rid.split('-')
        second = int(second)
        filtered_ids.update(map(lambda x: f'{movie}-{x}', range(second, second + wsize)))
        filtered_ids.discard(rid)

    if filtered_ids:
        pg_query2 = f"""
        SELECT DISTINCT pgt.*, ARRAY[(quote_literal('empty'), quote_literal('empty'), 0.0)] AS {feature}_similarity
        FROM {pg_table} pgt
        WHERE pgt.id IN ({','.join(map(lambda x: f"'{x}'", filtered_ids))})
        """

        cursor.execute(pg_query2)
        columns = [desc[0] for desc in cursor.description]
        # cursor.fetchall()
        metadata_results = cursor.fetchall()
        meta_df2 = pd.DataFrame(metadata_results, columns=columns)

        meta_df = pd.concat([meta_df1, meta_df2])
    else:
        meta_df = meta_df1

    cursor.close()
    meta_df = meta_df.sort_values(by=['movie', 'second']).reset_index(drop=True)
    # print(meta_df)
    # print(type(meta_df[f'{feature}_similarity'].iloc[0]))
    # exit()

    meta_df[f'{feature}_similarity'] = meta_df[f'{feature}_similarity'].apply(lambda x: get_score_by_condition(x, condition, query_len))
    # print(meta_df)
    meta_df[f'{feature}_future_moving_avg'] = meta_df[f'{feature}_similarity'].rolling(window=wsize, min_periods=1).mean().shift(-wsize+1)
    meta_df[f'{feature}_future_moving_avg'] = meta_df[f'{feature}_future_moving_avg'].fillna(0)
    meta_df[f'{feature}_availability%'] = meta_df[f'{feature}_similarity'].rolling(window=wsize, min_periods=1).apply(get_feature_availability).shift(-wsize+1)
    
    return meta_df, 0

def advanced_search(movies, desc_query='', sim_threshold=0.4, feature_query=None, wsize=10, network='viacom18', media_type='movies', language='hindi', channel=None):
    COLLECTION_NAME = f"{network}_{media_type}_{language}" + f"{'_' + channel if channel is not None else ''}"
    similarity_columns = []
    similarity_column = 'similarity_future_moving_avg'

    basic_df_list = []
    if desc_query:
        print(desc_query)
        desc_query_list = desc_query.split(";")
        for desc_query_i in desc_query_list:
            basic_df, desc_read_time = raw_basic_search(
                movies, desc_query_i.strip(), COLLECTION_NAME, threshold=sim_threshold, wsize=wsize
            )
            similarity_columns = ["similarity_future_moving_avg", "description_availability%"]
            basic_df["query"] = desc_query_i
            basic_df_list.append(basic_df)

    df_list = []
    feat_data_load_time = []
    if feature_query and isinstance(feature_query, dict):
        for feature, query in feature_query.items():
            feat_df, feat_read_time = feature_search(query, feature, movies, COLLECTION_NAME, wsize=wsize)
            feat_data_load_time.append(feat_read_time)
            if feat_df is not None:
                df_list.append(feat_df)
                similarity_columns += [f"{feature}_future_moving_avg", f"{feature}_availability%"]

    result_df_list = []
    merge_on = ["id", "movie", "second", "model", "temperature"]
    merge_frames = lambda left, right: pd.merge(left, right, on=merge_on, suffixes=("", "_1"))

    for basic_df in basic_df_list:
        if df_list and desc_query:
            result = reduce(merge_frames, [basic_df] + df_list)
        elif df_list:
            result = reduce(merge_frames, df_list)
            similarity_column = f"{next(iter(feature_query))}_future_moving_avg"
        elif desc_query:
            result = basic_df
        else:
            return None, 0
        result_df_list.append(result)

    if not result_df_list and df_list:
        result = reduce(merge_frames, df_list)
        similarity_column = f"{next(iter(feature_query))}_future_moving_avg"
        result_df_list.append(result)

    if not result_df_list:
        return None, 0

    result = pd.concat(result_df_list).reset_index(drop=True)

    if result.empty:
        result['overlap'] = True
        return result, 0
    
    result = result.sort_values(by=['movie', 'second']).reset_index(drop=True)
    agg_df = result.groupby('movie', group_keys=True).apply(lambda x: aggregate_results(x, wsize, metadata_columns + similarity_columns, columns_to_aggregate), include_groups=False).reset_index().drop(columns='level_1')
    
    agg_df['overall_weighted_score'] = get_weighted_mean(agg_df)
    overall_threshold = get_overall_threshold(agg_df)
    
    agg_df = agg_df.groupby('movie', group_keys=True).apply(lambda x: find_overlapping_clips(x, wsize, similarity_column='overall_weighted_score'), include_groups=False).reset_index().drop(columns='level_1')

    agg_df.sort_values(by='overall_weighted_score', ascending=False, inplace=True)
    agg_df = agg_df.reset_index(drop=True)

    time_30min = 30 * (agg_df['start_second'] // 1800)
    agg_df['30min_segment'] = 'seg_' + time_30min.astype(str) + 'mins-' + (time_30min + 30).astype(str) + 'mins'
    agg_df['ideal_match'] = agg_df['overall_weighted_score'] > overall_threshold
    if similarity_columns[1::2] != []:
        agg_df['relevant_feature_availability%'] = agg_df[similarity_columns[1::2]].mean(axis=1)
        agg_df['feature_availability_dict'] = agg_df[similarity_columns[1::2]].apply(lambda row: row.to_dict(), axis=1)

    agg_df = agg_df.round(2)
    return agg_df, overall_threshold

if __name__ == '__main__':
    from utils.query_config import load_search_queries

    queries = load_search_queries()
    adv = queries["advanced_search"]
    movie = adv["movies"]
    desc_query = adv.get("desc_query") or ""
    raw_fq = adv.get("feature_query") or {}
    feature_query = {k: v for k, v in raw_fq.items() if v is not None}
    feature_query = feature_query if feature_query else None
    language = adv.get("language", "hindi")
    network = adv.get("network", "viacom18")
    media_type = adv.get("media_type", "movies")
    channel = adv.get("channel")
    sim_threshold = float(adv.get("sim_threshold", 0.4))
    wsize = int(adv.get("wsize", 10))

    result, overall_threshold = advanced_search(
        movie,
        desc_query=desc_query,
        sim_threshold=sim_threshold,
        feature_query=feature_query,
        wsize=wsize,
        network=network,
        media_type=media_type,
        language=language,
        channel=channel,
    )
    if result is not None and not result.empty:
        cols = ["movie", "start_second", "relevant_feature_availability%", "feature_availability_dict"]
        cols = [c for c in cols if c in result.columns]
        if cols:
            print(result[result["overlap"] == False].head(15)[cols])
        else:
            print(result.head(15))
    else:
        print(result, overall_threshold)
    # feature_search('car+bike', 'objects', ['MANN'], 'viacom18_movies_hindi')

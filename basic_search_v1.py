import sys
import re
import numpy as np
from pymilvus import connections, Collection
from sentence_transformers import SentenceTransformer
from time import time
import psycopg2

import yaml
import pandas as pd
from utils.search_aggregation import aggregate_results, find_overlapping_clips

import os
from dotenv import load_dotenv

from utils.query_config import load_search_queries, repo_root

load_dotenv()

def read_yaml(config_path):
    with open(config_path) as stream:
        try:
            config = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            print(exc)
            exit()
    return config

_MILVUS_CONNECTED = False
_DB_CONN = None
_MODEL = None

# columns_to_aggregate = ['objects', 'gender', 'scene_emotion', 'person_emotion', 'setting', 'weather', 'day_night', 'clarity_of_image', 'age_group', 'actions', 'scene_tag']
metadata_columns = ['start_second', 'end_second', 'frame_similarity', 'similarity_future_moving_avg', 'description_availability%']

columns_to_aggregate_audio = [
    'overall_sentiment', 'overall_audio_emotion', 'audio_events', 
    'background_instruments', 'background_emotion', 'brand_utterances'
]

def ensure_milvus_connection():
    global _MILVUS_CONNECTED
    if _MILVUS_CONNECTED:
        return
    connections.connect(
        host=os.environ["MILVUS_HOST"],
        port=os.environ["MILVUS_PORT"],
    )
    _MILVUS_CONNECTED = True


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


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-mpnet-base-v2")
    return _MODEL

def raw_feature_search(query_list, feature, min_sim=0.8):
    """Retrieve nearest neighbors and filter results by nearby IDs."""
    ensure_milvus_connection()
    # Encode query text
    COLLECTION_NAME = feature
    collection = Collection(COLLECTION_NAME)
    collection.load()
    query_embedding = get_model().encode(query_list).tolist()
    
    # Search in Milvus using HNSW index and cosine metric
    search_params = {"metric_type": "COSINE", "params": {"efSearch": 2000, "radius": min_sim, "range_filter": 1.1}}

    # print(expr)
    results = collection.search(
        data=query_embedding,
        anns_field="embedding",
        param=search_params,
        output_fields=["id"],
        limit=16384
    )
    # Extract retrieved IDs
    scores_df_list = [pd.DataFrame([(query_list[i], hit.id, hit.distance) for hit in res], columns=['query', feature, f'{feature}_similarity']) for i, res in enumerate(results)]
    return scores_df_list


def search_and_filter(query_list, collection_name, movies=[], min_sim=0.8, wsize=1):
    """Retrieve nearest neighbors and filter results by nearby IDs."""
    ensure_milvus_connection()
    # Encode query text
    collection = Collection(collection_name)
    collection.load()
    query_embedding = get_model().encode(query_list).tolist()
    # Search in Milvus using HNSW index and cosine metric
    search_params = {"metric_type": "COSINE", "params": {"efSearch": 2000, "radius": min_sim, "range_filter": 1.0}}
    expr = f"""{' OR '.join([f'movie LIKE "%{m.upper()}%"' for m in movies])}""" if movies else None
    # print(expr)
    results = collection.search(
        data=query_embedding,
        anns_field="embedding",
        param=search_params,
        expr=expr if movies !=[] else None,
        output_fields=["id"],
        limit=16384
    )
    # Extract retrieved IDs
    retrieved_ids = [hit.id for hit in results[0]]
    # print("Len retrieved_ids", len(retrieved_ids))
    # Compute nearby IDs (+/- 5)
    filtered_ids = set()
    # for rid in retrieved_ids:        
    #     # Commented because of too many values to unpack error when more than 2 parts
    #     # movie, second = rid.split('-')
    #     *movie_parts, second = rid.split('-')
    #     print(movie_parts, second)
    #     movie = '-'.join(movie_parts)
    #     second = int(second)
    #     filtered_ids.update(map(lambda x: f'{movie}-{x}', range(second, second + wsize)))
    # print("retrieved_ids sample:", len(retrieved_ids) , retrieved_ids[:5])
    for rid in retrieved_ids:
        # Split by '_chunk_' instead of '-'
        if '_chunk_' not in rid:
            continue

        movie, chunk_part = rid.rsplit('_chunk_', 1)  # movie name, chunk index + .wav
        match = re.search(r'(\d+)', chunk_part)
        if not match:
            continue

        chunk_index = int(match.group(1))

        # Generate neighboring chunks (±wsize range)
        for offset in range(-wsize, wsize + 1):
            new_index = chunk_index + offset
            if new_index >= 0:
                filtered_ids.add(f"{movie}_chunk_{new_index:04d}.wav")
    # print("Number of filtered IDs:", len(filtered_ids), "sample:", list(filtered_ids)[:5])


    search_params = {"metric_type": "COSINE", "params": {"efSearch": 2000}}
    # Query again with filtering on new IDs
    expr = f"id in {list(filtered_ids)}"
    filtered_results = collection.search(
        data=query_embedding,
        anns_field="embedding",
        param=search_params,
        expr=expr,
        output_fields=["id"],
        limit=16384
    )
    return [(hit.id, hit.distance) for hit in filtered_results[0]]



def raw_basic_search(movies, semantic_query, collection_name, threshold=0.4, wsize=1):
    if not semantic_query:
        return None, 0
    if isinstance(semantic_query, str):
        semantic_query = [semantic_query]

    filtered_ids = search_and_filter(semantic_query, collection_name, min_sim=threshold, movies=movies, wsize=wsize)
    filtered_ids.sort(key=lambda x: x[0])

    # print("Number of filtered IDs after search and filter:", len(filtered_ids))
    scores_df = pd.DataFrame(filtered_ids, columns=['id', 'frame_similarity'])
    print("Scores df head:", scores_df.head())
    top_k_ids = [hit[0] for hit in filtered_ids]
    print("Number of retrieved IDs:", len(top_k_ids))
    if len(top_k_ids) < wsize:
        return pd.DataFrame(), 0
    
    cursor = get_db_conn().cursor()

    # Fetch metadata for retrieved IDs
    table = collection_name
    # print("Fetching metadata from table:", table, "for", {','.join(map(lambda x: f"'{x}'", top_k_ids))}, "IDs")
    # query = f"""SELECT * FROM {table} WHERE id IN ({','.join(map(lambda x: f"'{x}'", top_k_ids))})"""
   # Convert Milvus IDs to DB IDs
    
    query = f"SELECT * FROM {table} WHERE id ILIKE ANY(%s)"
    cursor.execute(query, (top_k_ids,))


    # Convert results to DataFrame
    columns = [desc[0] for desc in cursor.description]  # Extract column names
    metadata_results = cursor.fetchall()
    print("Number of metadata results:", len(metadata_results))
    meta_df = pd.DataFrame(metadata_results, columns=columns)
    meta_df = meta_df.sort_values(by=['movie', 'audio_chunk']).reset_index(drop=True)

    print("meta_df : ", meta_df.head())

    # Close connection
    cursor.close()

    scores_df['id_norm'] = scores_df['id'].str.lower()
    meta_df['id_norm'] = meta_df['id'].str.lower()

    df = meta_df.merge(scores_df, left_on='id_norm', right_on='id_norm')

    # df = meta_df.merge(scores_df)
    df['similarity_future_moving_avg'] = df['frame_similarity'].rolling(window=wsize, min_periods=1).mean().shift(-wsize+1)
    df['similarity_future_moving_avg'] = df['similarity_future_moving_avg'].fillna(0)
    df['description_availability%'] = df['frame_similarity'].rolling(window=wsize, min_periods=1).apply(lambda x: 100*(x > threshold).sum()/len(x)).shift(-wsize+1)
    df['description_availability%'] = df['description_availability%'].fillna(0)
    print("Final df head:", df.head())
    return df, 0



def basic_search(movies, query, threshold=0.4, wsize=1, network='viacom18', media_type='movies', language='hindi', channel=None):
    COLLECTION_NAME = f"{network}_{media_type}_{language}" + f"{'_' + channel if channel is not None else ''}" + "_audio"
    df, _ = raw_basic_search(movies, query, COLLECTION_NAME, threshold=threshold, wsize=wsize)
    if df.empty:
        return df, 0
    print("Number of initial results:", len(df))
    final_df = df.groupby('movie', group_keys=True).apply(lambda x: aggregate_results(x, wsize, metadata_columns, columns_to_aggregate_audio), include_groups=False).reset_index().drop(columns='level_1')
    final_df = final_df.groupby('movie', group_keys=True).apply(lambda x: find_overlapping_clips(x, wsize), include_groups=False).reset_index().drop(columns='level_1')
    final_df = final_df.sort_values(by=['similarity_future_moving_avg'], ascending=False)

    time_30min = 30 * (final_df['start_second'] // 1800)
    final_df['30min_segment'] = 'seg_' + time_30min.astype(str) + 'mins-' + (time_30min + 30).astype(str) + 'mins'
    return final_df, 0


if __name__ == '__main__':
    queries = load_search_queries()
    cfg_path = repo_root() / queries["pipeline_config"]
    config = read_yaml(str(cfg_path))
    language = config["language"]
    network = config["network"]
    media_type = config["media_type"]

    bs = queries["basic_search"]
    movie = bs["movies"]
    query = bs["semantic_queries"]
    threshold = float(bs.get("threshold", 0.5))
    wsize = int(bs.get("wsize", 1))
    out_xlsx = bs.get("output_excel", "sample_basic_search.xlsx")

    start = time()
    result = basic_search(
        movie,
        query,
        network=network,
        media_type=media_type,
        threshold=threshold,
        language=language,
        wsize=wsize,
    )
    print("Time taken:", time() - start)
    if any(result[0]):
        print(result)
        result[0].to_excel(out_xlsx, index=False)
    else:
        print(result)
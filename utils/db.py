from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility, MilvusClient

import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2.extras import execute_values

from dotenv import find_dotenv, load_dotenv
import os
import pandas as pd
import ast
import json

load_dotenv(find_dotenv())

def get_pg_conn():
    return psycopg2.connect(
        dbname=os.environ['DB_NAME'],
        user=os.environ['DB_USER'],
        password=os.environ['PASSWORD'],
        host=os.environ['HOST'],
        port=os.environ['PORT'],
        cursor_factory=RealDictCursor
    )

def get_milvus_conn():
    # Milvus connection details
    MILVUS_HOST = os.environ['MILVUS_HOST'] # "localhost"
    MILVUS_PORT = os.environ['MILVUS_PORT']
    # Connect to Milvus
    connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
    return True

def get_collection(COLLECTION_NAME, drop=False, feature_embed=False):
    # Check if collection exists and drop it
    if drop and utility.has_collection(COLLECTION_NAME):
        utility.drop_collection(COLLECTION_NAME)
        print(f"Dropped existing collection: {COLLECTION_NAME}")

    # exit()

    if not feature_embed:
        # Define schema
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=500, is_primary=True, auto_id=False),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=768),
            FieldSchema(name="movie", dtype=DataType.VARCHAR, max_length=500, enable_analyzer=True, enable_match=True)
        ]
        schema = CollectionSchema(fields, description="Text embeddings collection")
    else:
        feature_fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=500, is_primary=True, auto_id=False),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=768)
        ]
        schema = CollectionSchema(feature_fields, description="Feature embeddings collection")

    # Create collection
    collection = Collection(name=COLLECTION_NAME, schema=schema)  # Get or create
    total_entities = collection.num_entities
    if total_entities == 0:
        collection.create_index(field_name="embedding", index_params={"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 64, "efConstruction": 1000}})

    collection.load()
    print(COLLECTION_NAME, ":", total_entities)
    return collection

def create_table(conn, table):
    cursor = conn.cursor()
    # SQL to create a table
    create_table_query = f"""
    CREATE TABLE IF NOT EXISTS  {table} (
        id TEXT PRIMARY KEY,
        movie TEXT,
        second INT,
        model TEXT,
        temperature DECIMAL(3, 2),
        objects TEXT[],
        object_count JSONB,
        gender TEXT[],
        ocr_text TEXT[],
        noticeable_objects_top TEXT[],
        noticeable_objects_bottom TEXT[],
        unnoticeable_objects_top TEXT[],
        unnoticeable_objects_bottom TEXT[],
        scene_emotion TEXT[],
        age_group TEXT[],
        scene_tags TEXT[],
        scene_label TEXT,
        weather TEXT,
        day_night INT,
        person_emotion TEXT[],
        clarity_of_image TEXT,
        actions TEXT[],
        celebrity TEXT[],
        timestamp TEXT,
        brand_based_on_logos TEXT[],
        location TEXT[],
        setting TEXT[],
        description TEXT,
        sentiment TEXT
    );
    """

    # Execute the query
    cursor.execute(create_table_query)

    # Commit changes and close connection
    conn.commit()
    cursor.close()
    print("Successfully created DB")
    return True

def insert_to_db(conn, table, df, selected_columns):
    cursor = conn.cursor()
    df['movie'] = df['movie'].str.upper()
    df['id'] = df[['movie', 'second']].apply(lambda x: x.movie + '-' + str(x.second), axis=1)
    df = df.map(safe_eval)
    df = df.where(pd.notna(df), None)

    df.loc[df['day_night'].isna(), 'day_night'] = -100
    df['day_night'] = df['day_night'].apply(lambda x: sum(x)/len(x) if isinstance(x, list) else x)
    df['ocr_text'] = df['ocr_text'].apply(lambda x: x if isinstance(x, list) else [str(x)])

    data = list(df[selected_columns].itertuples(index=False, name=None))

    execute_values(cursor, f"INSERT INTO {table} \
                         (id, movie, second, model, temperature, \
                         objects, object_count, gender, ocr_text, \
                         noticeable_objects_top, noticeable_objects_bottom, \
                         unnoticeable_objects_top, unnoticeable_objects_bottom, \
                         scene_emotion, age_group, scene_tags, scene_label, \
                         weather, day_night, person_emotion, clarity_of_image, \
                         actions, celebrity, timestamp, brand_based_on_logos, \
                         location, setting, description, sentiment) VALUES %s \
             ON CONFLICT (id) DO NOTHING;", data)

    print("*"*10, "Commiting!", "*"*10)
    conn.commit()
    cursor.close()
    return True

def insert_to_collection(collection, df, model, feature='description'):
    df['movie'] = df['movie'].str.upper()
    df['ids'] = df[['movie', 'second']].apply(lambda x: f"{x['movie']}-{x['second']}", axis=1)
    id_list = df["ids"].tolist()

    existing = collection.query(f"id in {id_list}", output_fields=["id"])
    if len(id_list) == len(existing):
        print("Skipping: ", df['movie'].unique())
        return

    embeddings = model.encode(df[feature].tolist(), show_progress_bar=True).tolist()
    
    # Insert data
    if feature == 'description':
        data = [id_list, embeddings, df['movie'].tolist()]
    else:
        data = [id_list, embeddings]
    collection.insert(data)
    collection.flush()
    return True

def insert_features_to_collection(conn, table, model, feature_columns, drop=False, drop_index=False):
    cursor = conn.cursor()
    for feature in feature_columns:
        collection = get_collection(feature, drop=drop, feature_embed=True)

        selection_query = f"""
        SELECT DISTINCT unnest({feature}) AS {feature}
        FROM {table};
        """

        cursor.execute(selection_query)
        columns = [desc[0] for desc in cursor.description]
        metadata_results = cursor.fetchall()
        meta_df = pd.DataFrame(metadata_results, columns=columns)
        id_list = meta_df[feature].tolist()
        
        existing = collection.query(f"id in {id_list}", output_fields=["id"])
        existing_ids = [e['id'] for e in existing]
        complement_ids = [idx for idx in id_list if idx not in existing_ids]
        embeddings = model.encode(complement_ids, show_progress_bar=True).tolist()
        data = [complement_ids, embeddings]

        if data[0]:
            collection.insert(data)
            collection.flush()

        total_entities = collection.num_entities
        if drop_index:
            collection.release()
            collection.drop_index()
            collection.create_index(field_name="embedding", index_params={"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 64, "efConstruction": 1000}})
        print(f"{feature} collection:", total_entities)

    cursor.close()
    return True

# def safe_eval(x):
#     try:
#         if isinstance(x, str) and '[' in x:
#             return ast.literal_eval(x)
#         elif isinstance(x, str) and '{' in x:
#             return json.dumps(x)
#         else:
#             return x
#     except Exception as e:
#         print(e)
#         return x


def safe_eval(x):
    """Safely evaluate stringified lists/dicts, else return as-is."""
    try:
        if isinstance(x, str):
            x = x.strip()
            if x.startswith('[') or x.startswith('{'):
                return ast.literal_eval(x)
        return x
    except Exception:
        return x


def to_pg_array(value):
    """Convert Python list or stringified list to PostgreSQL array literal."""
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        if isinstance(value, str):
            value = value.strip()
            if value.startswith('[') and value.endswith(']'):
                value = ast.literal_eval(value)
            elif value.startswith('{') and value.endswith('}'):
                # JSON dict, not a list — don't convert to array
                return None
        if isinstance(value, list):
            return '{' + ','.join(f'"{str(v)}"' for v in value) + '}'
        return None
    except Exception:
        return None


def create_audio_features_table(conn, table):
    """
    Create a PostgreSQL table for structured audio and transcript feature outputs.
    """
    cursor = conn.cursor()

    create_table_query = f"""
    CREATE TABLE IF NOT EXISTS {table} (
        id TEXT PRIMARY KEY,
        movie TEXT,
        audio_chunk TEXT,
        model TEXT,
        temperature DECIMAL(4, 2),

        -- Transcript-level fields
        content_summary TEXT,
        speakers JSONB,
        transcript_full_text TEXT,
        translation_approximate TEXT,

        -- Audio-level fields
        audio_events JSONB,
        overall_tone TEXT,
        overall_sentiment TEXT[],
        overall_audio_emotion TEXT[],
        tone_timestamp_start TEXT,
        tone_timestamp_end TEXT,

        -- Background features
        background_type TEXT,
        background_description TEXT,
        background_instruments TEXT[],
        background_emotion TEXT[],

        -- Song / music features
        song_transcript TEXT,
        song_timestamp_start TEXT,
        song_timestamp_end TEXT,
        song_event TEXT,
        song_placement_flag TEXT,

        -- Brand utterances
        brand_utterances TEXT[],

        created_at TIMESTAMP DEFAULT NOW()
    );
    """

    cursor.execute(create_table_query)
    conn.commit()
    cursor.close()
    print(f"✅ Successfully created audio features table: {table}")
    return True


def insert_to_audio_db(conn, table, df):
    """
    Insert structured audio + transcript feature data into PostgreSQL table.
    """
    cursor = conn.cursor()

    # Ensure 'id' column
    # if 'id' not in df.columns:
    #     df['id'] = df['movie'].astype(str)
    
    if 'id' not in df.columns:
        df['id'] = df.apply(lambda x: f"{x['movie']}_{x['audio_chunk']}", axis=1)


    # Safe eval & NaN cleanup
    df = df.applymap(lambda x: safe_eval(x))
    df = df.where(pd.notna(df), None)

    # Columns aligned with DB schema
    selected_columns = [
        "id",
        "movie",
        "audio_chunk",
        "model",
        "temperature",
        "content_summary",
        "speakers",
        "transcript_full_text",
        "translation_approximate",
        "audio_events",
        "overall_tone",
        "overall_sentiment",
        "overall_audio_emotion",
        "tone_timestamp_start",
        "tone_timestamp_end",
        "background_type",
        "background_description",
        "background_instruments",
        "background_emotion",
        "song_transcript",
        "song_timestamp_start",
        "song_timestamp_end",
        "song_event",
        "song_placement_flag",
        "brand_utterances"
    ]

    # Check for missing columns
    missing_cols = [c for c in selected_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in DataFrame: {missing_cols}")

    # Handle JSONB and array conversions
    jsonb_cols = ["speakers", "audio_events"]
    array_cols = [
        "overall_sentiment",
        "overall_audio_emotion",
        "background_instruments",
        "background_emotion",
        "brand_utterances"
    ]

    for col in jsonb_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: json.dumps(x) if isinstance(x, (dict, list)) else x)

    for col in array_cols:
        if col in df.columns:
            df[col] = df[col].apply(to_pg_array)

    # Convert to list of tuples
    data = list(df[selected_columns].itertuples(index=False, name=None))

    insert_query = f"""
        INSERT INTO {table} (
            id, movie, audio_chunk, model, temperature,
            content_summary, speakers, transcript_full_text, translation_approximate,
            audio_events, overall_tone, overall_sentiment, overall_audio_emotion,
            tone_timestamp_start, tone_timestamp_end,
            background_type, background_description, background_instruments, background_emotion,
            song_transcript, song_timestamp_start, song_timestamp_end, song_event, song_placement_flag,
            brand_utterances
        ) VALUES %s
        ON CONFLICT (id) DO NOTHING;
    """
    print(df[["movie", "overall_sentiment", "overall_audio_emotion"]].head(10))
    execute_values(cursor, insert_query, data)
    conn.commit()
    cursor.close()

    print(f"✅ Successfully inserted {len(data)} audio feature rows into {table}")
    return True


def insert_to_audio_collection(collection, df, model, feature='content_summary'):
    df['movie'] = df['movie'].str.upper()
    df['ids'] = df[['movie', 'audio_chunk']].apply(lambda x: f"{x['movie']}_{x['audio_chunk']}", axis=1)
    id_list = df["ids"].tolist()

    existing = collection.query(f"id in {id_list}", output_fields=["id"])
    if len(id_list) == len(existing):
        print("Skipping: ", df['movie'].unique())
        return

    embeddings = model.encode(df[feature].tolist(), show_progress_bar=True).tolist()
    
    # Insert data
    if feature == 'content_summary':
        data = [id_list, embeddings, df['movie'].tolist()]
    else:
        data = [id_list, embeddings]
   
    print("Inserting to collection:", collection.name, data[0][:5], data[1][1][:5], data[2][:5] if len(data) >2 else "")
    collection.insert(data)
    collection.flush()
    return True


def insert_features_to_audio_collection(conn, table, model, feature_columns, drop=False, drop_index=False):
    cursor = conn.cursor()
    for feature in feature_columns:
        collection = get_collection(feature, drop=drop, feature_embed=True)

        selection_query = f"""
        SELECT DISTINCT unnest({feature}) AS {feature}
        FROM {table};
        """

        cursor.execute(selection_query)
        columns = [desc[0] for desc in cursor.description]
        metadata_results = cursor.fetchall()
        meta_df = pd.DataFrame(metadata_results, columns=columns)
        id_list = meta_df[feature].tolist()
        
        existing = collection.query(f"id in {id_list}", output_fields=["id"])
        existing_ids = [e['id'] for e in existing]
        complement_ids = [idx for idx in id_list if idx not in existing_ids]
        embeddings = model.encode(complement_ids, show_progress_bar=True).tolist()
        data = [complement_ids, embeddings]

        if data[0]:
            collection.insert(data)
            collection.flush()

        total_entities = collection.num_entities
        if drop_index:
            collection.release()
            collection.drop_index()
            collection.create_index(field_name="embedding", index_params={"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 64, "efConstruction": 1000}})
        print(f"{feature} collection:", total_entities)

    cursor.close()
    return True

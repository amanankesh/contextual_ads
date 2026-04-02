from pymilvus import connections, Collection
from sentence_transformers import SentenceTransformer
import pandas as pd

# Connect to Milvus
connections.connect("default", host="172.31.0.36", port="19530")
model = SentenceTransformer("all-mpnet-base-v2")

query_list = ['serious']
query_embedding = model.encode(query_list).tolist()

df_list = []
feature_columns = ['person_emotion', 'scene_emotion']
for feature in feature_columns:
    # Load collection
    collection = Collection(feature)
    collection.load()  # Load into memory

    # Get primary key field
    primary_field = collection.schema.primary_field

    # Query in batches (recommended for large datasets)
    limit = 10
    offset = 0
    all_ids = []

    # while True:
    #     results = collection.query(
    #         expr='',
    #         offset=offset,
    #         limit=limit,
    #         output_fields=[primary_field.name]
    #         )
    
    #     if not results:
    #         break

    #     all_ids.extend([r[primary_field.name] for r in results])
    #     offset += limit

    results = collection.search(
        data=query_embedding,
        anns_field='embedding',
        param={"metric_type": "COSINE", "params": {"efSearch": 2000, "radius": 0.8, "range_filter": 1.1}},
        offset=offset,
        limit=limit,
        output_fields=[primary_field.name]
    )
    all_ids.extend([(r.id, r.distance) for r in results[0]])

    print(f"Total IDs retrieved: {len(all_ids)}")
    df = pd.DataFrame(all_ids, columns=['feature', 'score'])
    # df = pd.DataFrame(all_ids, columns=['feature'])
    df_list.append(df)

with pd.ExcelWriter('~/Downloads/all_features.xlsx') as writer:
    for feature, df in zip(feature_columns, df_list):
        df.to_excel(writer, sheet_name=feature, index=False)
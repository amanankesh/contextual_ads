from utils.inference import GeminiInfer
from utils.db import get_pg_conn
import json
import pandas as pd
import os
import numpy as np
import ast

from psycopg2.extras import execute_values

conn = get_pg_conn()

df = pd.read_excel('~/Downloads/consolidated_metadata_to_pg.xlsx')

data = list(df.itertuples(index=False, name=None))

query = f"""
INSERT INTO pipeline_jobs
(s3_key, filename, config, local_path, metadata, inference_time, infer_logs, processed_output, priority, stage, status) 
VALUES %s
ON CONFLICT (s3_key) DO UPDATE
SET s3_key = excluded.s3_key, filename = excluded.filename, config = excluded.config, local_path = excluded.local_path, 
	metadata = excluded.metadata, inference_time = excluded.inference_time, infer_logs = excluded.infer_logs, processed_output = excluded.processed_output
"""

cursor = conn.cursor()
execute_values(cursor, query, data)
conn.commit()
cursor.close()
conn.close()

# video_file = 'media_files/viacom18/movies/hindi/PHIR HERA PHERI PART 02_GM004720_SD_0.mp4'
# num_frames = 5
# temperature = 0.5
# max_workers = 20
# output_dir = 'raw_json_outputs/viacom18/movies/hindi/PHIR HERA PHERI PART 02_GM004720_SD_0/'

# with open('raw_json_outputs/viacom18/movies/hindi/PHIR HERA PHERI PART 02_GM004720_SD_0/5_frames/log.json', 'r') as f:
#   log_data = json.load(f)


# inference_time = sum([l['Overall excution time'] for l in log_data]) + 10

# infer = GeminiInfer(video_file, output_dir, chunk_size=num_frames, temperature=temperature, max_workers=max_workers)

# metadata, meta_flag = infer.check_video()
# processed_output = infer.process_to_excel()

# query = f"""
# UPDATE pipeline_jobs
# SET status = 'pending' , stage = 'db_insertion', 
#   infer_logs = '{json.dumps(log_data)}'::jsonb, 
#   processed_output = '{processed_output}', 
#   metadata = '{json.dumps(metadata)}'::jsonb, 
#   inference_time = {inference_time:0.2f}
# WHERE filename = 'PHIR HERA PHERI PART 02_GM004720_SD_0.mp4'
# """

# query = f"""
# UPDATE pipeline_jobs
# SET processed_output = NULL
# WHERE stage = 'inference' and status = 'pending'
# """

# print(query)

# cursor = conn.cursor()
# cursor.execute(query)
# conn.commit()
# cursor.close()

# df = pd.read_excel('all_jobs.xlsx')

# df = df[df['status']=='failed']
# for idx, row in df.iterrows():
#     # config = row['config']
#     s3_key = row['s3_key']
#     filename = row['filename']
#     date = '2025-04-23' # row['updated_at'].strftime("%Y-%m-%d")
#     config = ast.literal_eval(row['config'])
    
#     # continue
#     network, media_type, language, channel, movie = config['network'], config['media_type'], config['language'], config['channel'], row['filename'].split('.')[0]
    
#     try:
#         processed_output = os.path.join('processed_outputs', network, media_type, language, channel, movie, f'gemini-1.5-flash-002_5_frames_{date}.xlsx')
#         output_dir = os.path.join('raw_json_outputs', network, media_type, language, channel, movie)
#     except:
#         processed_output = os.path.join('processed_outputs', network, media_type, language, movie, f'gemini-1.5-flash-002_5_frames_{date}.xlsx')
#         output_dir = json_file = os.path.join('raw_json_outputs', network, media_type, language, movie)
    
#     video_file = output_dir.replace('raw_json_outputs', 'media_files') + '.mp4'
#     json_file = os.path.join(output_dir, f'{num_frames}_frames', 'log.json')
    
#     print(json_file)
#     print(video_file)
#     with open(json_file, 'r') as f:
#         log_data = json.load(f)
#     inference_time = sum([l['Overall excution time'] for l in log_data]) + 10

#     infer = GeminiInfer(video_file, output_dir, chunk_size=num_frames, temperature=temperature, max_workers=max_workers)
#     metadata, meta_flag = infer.check_video()
#     print(processed_output)
#     # continue

#     query = f"""
#     UPDATE pipeline_jobs
#     SET inference_time = {inference_time:0.2f},
#          processed_output = '{processed_output}', 
#          metadata = '{json.dumps(metadata)}'::jsonb, 
#          infer_logs = '{json.dumps(log_data)}'::jsonb, 
#          status = 'pending'
#     WHERE s3_key = '{s3_key}' and status in ('done', 'failed') and stage = 'db_insertion'
#     """

#     print(query)

#     # continue

#     cursor = conn.cursor()
#     cursor.execute(query)
#     conn.commit()
#     cursor.close()
# conn.close()
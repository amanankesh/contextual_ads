from utils.download import download_s3_file, download_local_file
from utils.db import get_pg_conn
from utils.job_queue import *
import time

import json
import os

conn = get_pg_conn()
sleep_time = 2 #60*3
debug = False
status = "pending"
local_base_dir = "/Users/amana1/working_dir/videos"
i = 0
while True:
    job = fetch_next_job(conn, 'download', status=status) 
    
    if job:
        try:
            start = time.time()
            s3_key = job['s3_key']
            new_filename = job['filename'].replace('/', '\/')
            config = job['config']
            # print("config : ", config, "\n")

            local_dir = os.path.join(config['download_dir'], config['network'], config['media_type'], config['language'], config['channel'] if config['channel'] is not None else '')
            # local_path = download_s3_file('star-dl-datascience', s3_key, local_dir, new_filename, config['download_dir'])
            
            print(s3_key, local_dir, new_filename, config['download_dir'])
            local_path = download_local_file(local_base_dir, s3_key, local_dir, new_filename, config['download_dir'])
            
            # print("\nlocal_path : ", local_path,"\n")
            download_time = time.time() - start

            if local_path:
                print("Downloaded to:", local_path)
                update_job_stage(conn, job['id'], 'inference', new_status='pending', addons=[f"local_path = '{local_path}'", f"download_time = {download_time:0.2f}"])
        except Exception as e:
            print("Download failed for:", s3_key, e)
            mark_job_failed(conn, job['id'])

        if debug:
            print("Exiting due to debug mode")
            break
        
    else:
        print("Sleeping for 3 mins")
        time.sleep(sleep_time)
    
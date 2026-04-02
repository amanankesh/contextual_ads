"""Frame-based video inference with Gemini (Vertex)."""

import json
import os
import subprocess
import threading
import time
from collections import defaultdict
from datetime import datetime
from glob import glob
from io import BytesIO

import pandas as pd
from google import genai
from google.genai import types

from utils.video_metadata import *

from .json_utils import (
    check_for_dict,
    check_json,
    expand_frames_output,
    get_seconds,
    json_to_dict,
)
from .logging_utils import log, log_queue, log_worker
from .parallel import parallelize


def extract_frames_as_bytes(video_path, start, end, codec="png"):
    timestamps = list(range(start, end))
    images = []
    for ts in timestamps:
        cmd = [
            "ffmpeg",
            "-ss",
            str(ts),
            "-i",
            video_path,
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "-f",
            "image2pipe",
            "-vcodec",
            codec,
            "pipe:1",
        ]
        process = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if process.stdout:
            images.append(BytesIO(process.stdout))
    return images, codec


class Infer:
    def __init__(self, video_path, chunk_size=5, codec="png"):
        self.video_path = video_path
        self.chunk_size = chunk_size
        self.codec = codec
        self.duration = get_video_duration(self.video_path)
        self.metadata = None

    def check_video(self):
        flag = False
        if not self.metadata:
            self.metadata, flag = get_video_metadata(self.video_path)
        return self.metadata, flag

    @staticmethod
    def read_chunk(video_path, chunk_size, chunk_num, codec):
        start, end = chunk_size * chunk_num, chunk_size * (chunk_num + 1)
        images, codec = extract_frames_as_bytes(video_path, start, end, codec)
        return (f"chunk_{chunk_num:04d}.mp4", images)

    def read_all_chunks(self):
        chunks = self.duration // self.chunk_size
        func_args = [(self.video_path, self.chunk_size, chunk_num, self.codec) for chunk_num in range(chunks)]
        print("Reading frames")
        requests_info = parallelize(Infer.read_chunk, func_args, max_workers=20)
        log(f"Read frames: {self.video_path.split('/')[-1]}")
        return requests_info

    def infer(self):
        print("Not Implmented")


class GeminiInfer(Infer):
    def __init__(
        self,
        video_path,
        output_dir,
        chunk_size=5,
        codec="png",
        model="gemini-1.5-flash-002",
        project="js-titan-dslabs",
        location="us-central1",
        temperature=1.5,
        max_workers=10,
    ):
        super().__init__(video_path, chunk_size, codec)
        self.model = model
        self.client = genai.Client(
            vertexai=True,
            project=project,
            location=location,
        )
        self.temperature = temperature
        self.generate_content_config = types.GenerateContentConfig(
            temperature=self.temperature,
            top_p=0.95,
            max_output_tokens=8192,
            response_modalities=["TEXT"],
            safety_settings=[
                types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="OFF"),
                types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="OFF"),
                types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="OFF"),
                types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="OFF"),
            ],
            response_mime_type="application/json",
        )
        self.max_workers = max_workers
        self.json_dir = os.path.join(output_dir, f"{self.chunk_size}_frames")

    @staticmethod
    def encode(video_frames, mime_type="image/png"):
        return [types.Part.from_bytes(mime_type=mime_type, data=frame.getvalue()) for frame in video_frames]

    def check_if_exists(self):
        return len(glob(os.path.join(self.json_dir, "*prompt*.json"))) >= 2

    def check_video(self):
        flag = False
        if not self.metadata:
            first_frame, codec = extract_frames_as_bytes(self.video_path, 0, 1, self.codec)
            video_file = ("check_TC", first_frame)
            response = self.infer_with_frames(
                """
                Extract any visible timestamp from the bottom-center of the image and return it as a string. If none are present, return ''.
                JSON schema: 
                {
                    "timestamp" : `str`
                }
                """,
                video_file,
            )
            try:
                timecode = response["output"]["timestamp"]
            except Exception:
                timecode = None

            print(timecode)
            self.metadata, flag = get_video_metadata(self.video_path, tc=timecode)

        return self.metadata, flag

    def read_prompts(self, prompts_folder):
        prompt_list = []
        prompt_files = glob(os.path.join(prompts_folder, "*.txt"))
        prompt_files.sort()
        data = {"num_frames": self.chunk_size}
        for file in prompt_files:
            with open(file, "r") as f:
                prompt = f.read()
                formatted_prompt = prompt.format_map(defaultdict(str, {k: str(v) for k, v in data.items()}))
            prompt_list.append(formatted_prompt)
        return prompt_list

    def infer_with_frames(self, prompt, video_file):
        video_name, video_frames = video_file[0], GeminiInfer.encode(video_file[1])
        contents = [prompt, video_frames]

        start_time = time.time()

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=self.generate_content_config,
        )

        end_time = time.time()

        try:
            response_json = json.loads(response.text)
        except Exception:
            try:
                response_json = response.text
            except Exception:
                response_json = response

        input_token_count = response.usage_metadata.prompt_token_count
        output_token_count = response.usage_metadata.candidates_token_count

        return {
            "prompt": prompt,
            "video": video_name,
            "num_frames": len(video_frames),
            "temperature": self.temperature,
            "input_token_count": input_token_count,
            "output_token_count": output_token_count,
            "finish_reason": repr(response.candidates[0].finish_reason),
            "output": response_json,
            "time_taken (sec)": (end_time - start_time),
        }

    def infer_all_frames(self, prompt_list, frame_chunks):
        date = datetime.now().strftime("%Y-%m-%d")
        os.makedirs(self.json_dir, exist_ok=True)

        log_data = []
        for i, prompt in enumerate(prompt_list):
            output_filename = f"{self.model}_prompt{i+1}_{self.temperature}_{date}.json"
            output_path = os.path.join(self.json_dir, output_filename)

            if os.path.exists(output_path):
                continue

            start = time.time()
            results = parallelize(
                GeminiInfer.infer_with_frames,
                zip([self] * len(frame_chunks), [prompt] * len(frame_chunks), frame_chunks),
                max_workers=self.max_workers,
            )
            overall_execution_time = time.time() - start
            overall_data = {
                "prompt_num": i + 1,
                "Overall excution time": overall_execution_time,
                "Num Videos": len(frame_chunks),
                "Total_Input_tokens": 0,
                "Total_Output_tokens": 0,
            }
            unpacked_results = []
            unpacked_results_failed = []
            for res_tuple in results:
                args, res, msg = res_tuple

                if not msg:
                    unpacked_results.append(res)

                if msg or (not isinstance(res, dict)):
                    unpacked_results_failed.append(args[-1][0])
                    continue

                overall_data["Total_Input_tokens"] += res["input_token_count"] if res["input_token_count"] is not None else 0
                overall_data["Total_Output_tokens"] += res["output_token_count"] if res["output_token_count"] is not None else 0

            overall_data["Failed"] = unpacked_results_failed
            overall_data["Workers"] = self.max_workers
            log_data.append(overall_data)

            with open(output_path, "w") as f:
                json.dump(unpacked_results, f, indent=4, default=str)

        self.save_inference_logs(log_data)
        log(f"Movie inferred: {self.video_path.split('/')[-1]}")
        return log_data

    def save_inference_logs(self, log_data):
        log_path = os.path.join(self.json_dir, "log.json")
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                log_json = json.load(f)
                log_json += log_data
            with open(log_path, "w") as f:
                json.dump(log_json, f, indent=4, default=str)
        else:
            with open(log_path, "w") as f:
                json.dump(log_data, f, indent=4, default=str)

    def process_to_excel(self):
        folders = self.json_dir.split("/")
        date = datetime.now().strftime("%Y-%m-%d")
        processed_dir = "/".join(["processed_outputs"] + folders[1:-1])
        num_frames = folders[-1]

        if glob(os.path.join(processed_dir, f"{self.model}_{num_frames}_*.xlsx")):
            return

        all_dfs = []
        for i in range(1, 3):
            files = glob(os.path.join(self.json_dir, f"{self.model}_prompt{i}_*.json"))
            files.sort()
            file = files[-1]

            with open(file, "r") as f:
                json_list = json.load(f)
                df = pd.DataFrame(json_list)
                df["good_json"] = False
                df["output"] = df["output"].apply(json_to_dict)
                df["good_json"] = df["output"].apply(check_json)
                df1 = df[df["good_json"]].reset_index(drop=True)
                df2 = df[~df["good_json"]].reset_index(drop=True)
                df1 = expand_frames_output(df1)
                df1["output"] = df1["output"].apply(json_to_dict)
                df1["good_json"] = df1["output"].apply(check_json)
                df1_1 = df1[df1["good_json"]].reset_index(drop=True)
                df1_2 = df1[~df1["good_json"]].reset_index(drop=True)
                json_df = pd.json_normalize(df1_1["output"], max_level=0, errors="ignore")
                df1_1 = pd.concat([df1_1, json_df], axis=1)
                df = pd.concat([df1_1, df1_2, df2]).reset_index(drop=True)

                if "noticeable" in df.columns:
                    df["noticeable"] = df["noticeable"].apply(check_for_dict)
                    try:
                        json_df = pd.json_normalize(df["noticeable"].dropna(), max_level=0, errors="ignore")
                        json_df = json_df.add_prefix("noticeable_")
                        df = pd.concat([df, json_df], axis=1)
                    except Exception as e:
                        print("noticeable:", e)
                        print(file)

                if "unnoticeable" in df.columns:
                    df["unnoticeable"] = df["unnoticeable"].apply(check_for_dict)
                    try:
                        json_df = pd.json_normalize(df["unnoticeable"].dropna(), max_level=0, errors="ignore")
                        json_df = json_df.add_prefix("unnoticeable_")
                        df = pd.concat([df, json_df], axis=1)
                    except Exception as e:
                        print("unnoticeable:", e)
                        print(file)

                df["model"] = self.model
                df["prompt_num"] = i
            all_dfs.append(df)

        final_df = pd.merge(all_dfs[0], all_dfs[1], on=["video", "frame_num"])
        final_df["second"] = final_df[["video", "frame_num"]].apply(lambda x: get_seconds(x, self.chunk_size), axis=1)

        final_df.drop(
            columns=[
                "prompt_x",
                "prompt_y",
                "prompt_num_x",
                "prompt_num_y",
                "input_token_count_x",
                "input_token_count_y",
                "output_token_count_x",
                "output_token_count_y",
                "output_x",
                "output_y",
                "time_taken (sec)_x",
                "time_taken (sec)_y",
                "noticeable",
                "unnoticeable",
                "good_json_x",
                "good_json_y",
                "finish_reason_x",
                "finish_reason_y",
                "num_frames_x",
                "num_frames_y",
                "model_y",
            ],
            inplace=True,
        )

        final_df.rename(columns={"model_x": "model"}, inplace=True)
        final_df["movie"] = self.video_path.split("/")[-1].replace(".mp4", "")

        os.makedirs(processed_dir, exist_ok=True)
        out_file = os.path.join(processed_dir, f"{self.model}_{num_frames}_{date}.xlsx")
        final_df.to_excel(out_file, index=False)
        print("Processing json to excel successful")
        return out_file


def _cli_main():
    log_thread = threading.Thread(target=log_worker, daemon=True)
    log_thread.start()

    video_file = "../gemini-1.5-flash-002/v18_media_files/movies/hindi/BUDDY PART 01_GMH004699_HD_0.mp4"
    num_frames = 5
    output_dir = f"raw_json_outputs/movies/hindi/BUDDY PART 01_GMH004699_HD_0/{num_frames}_frames/"

    infer = GeminiInfer(video_file, output_dir, chunk_size=num_frames, temperature=0.5)
    print(infer.check_video())
    # prompt_list = infer.read_prompts('prompts/')
    # all_frames = [frames[1] for frames in infer.read_all_chunks()]
    # infer.infer_all_frames(prompt_list, all_frames)
    # infer.process_to_excel()

    # restore_terminal()  # Fixes terminal input issues
    # log_queue.put(None)
    # log_thread.join()


if __name__ == "__main__":
    _cli_main()

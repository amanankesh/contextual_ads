"""Audio-chunk inference with Gemini (extends frame pipeline client config)."""

import json
import math
import os
import time
from datetime import datetime
from glob import glob
from io import BytesIO

import pandas as pd
from google.genai import types
from pydub import AudioSegment

from .gemini_frames import GeminiInfer
from .json_utils import json_to_dict
from .logging_utils import log
from .parallel import parallelize


class GeminiAudioInfer(GeminiInfer):
    def __init__(
        self,
        audio_path,
        output_dir,
        chunk_size=5,
        model="gemini-2.5-flash",
        project="js-titan-dslabs",
        location="us-central1",
        temperature=1.5,
        max_workers=10,
    ):
        super().__init__(
            audio_path,
            output_dir,
            chunk_size,
            codec="wav",
            model=model,
            project=project,
            location=location,
            temperature=temperature,
            max_workers=max_workers,
        )
        self.json_dir = os.path.join(output_dir, f"{self.chunk_size}_audio")

    @staticmethod
    def read_audio_chunk(audio_path, chunk_size, chunk_num):
        """Extract one audio chunk as BytesIO using pydub."""
        print(f"Reading audio chunk {chunk_num}")
        audio = AudioSegment.from_file(audio_path)
        start_ms = chunk_size * 1000 * chunk_num
        end_ms = start_ms + chunk_size * 1000

        if start_ms >= len(audio):
            return None

        chunk = audio[start_ms:end_ms]
        buf = BytesIO()
        chunk.export(buf, format="wav")
        buf.seek(0)
        return (f"chunk_{chunk_num:04d}.wav", [buf])

    def check_audio(self):
        """Extract basic audio metadata."""
        try:
            audio = AudioSegment.from_file(self.video_path)
            duration_sec = len(audio) / 1000.0
            sample_rate = audio.frame_rate
            channels = audio.channels
            bitrate_kbps = (audio.frame_rate * audio.sample_width * 8 * audio.channels) / 1000

            metadata = {
                "duration_sec": round(duration_sec, 2),
                "sample_rate": sample_rate,
                "channels": channels,
                "bitrate_kbps": round(bitrate_kbps, 2),
                "num_chunks": math.ceil(duration_sec / (self.chunk_size)),
            }
            return metadata, True

        except Exception as e:
            return {"error": str(e)}, False

    def read_all_audio_chunks(self):
        """Read all audio chunks in parallel."""
        audio = AudioSegment.from_file(self.video_path)
        duration_ms = len(audio)
        total_chunks = math.ceil(duration_ms / (self.chunk_size * 1000))
        func_args = [(self.video_path, self.chunk_size, chunk_num) for chunk_num in range(total_chunks)]
        print("Reading audio chunks...")
        results = parallelize(GeminiAudioInfer.read_audio_chunk, func_args, max_workers=self.max_workers)
        audio_chunks = [r for (_, r, e) in results if r is not None and e is None]
        log(f"Read {len(audio_chunks)} audio chunks: {self.video_path.split('/')[-1]}")
        return audio_chunks

    @staticmethod
    def encode_audio(audio_parts, mime_type="audio/wav"):
        return [types.Part.from_bytes(mime_type=mime_type, data=a.getvalue()) for a in audio_parts]

    def infer_with_audio(self, prompt, audio_file):
        """Run Gemini inference on one audio chunk."""
        chunk_name, audio_parts = audio_file[0], GeminiAudioInfer.encode_audio(audio_file[1])
        contents = [prompt, audio_parts]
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
            response_json = response.text

        usage = getattr(response, "usage_metadata", None)
        output_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0
        input_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
        finish_reason = getattr(response.candidates[0], "finish_reason", None) if response.candidates else None
        print(f"Completed inference for {chunk_name} : ", output_tokens, input_tokens, finish_reason)

        return {
            "prompt": prompt,
            "audio_chunk": chunk_name,
            "num_audio_parts": len(audio_parts),
            "temperature": self.temperature,
            "input_token_count": input_tokens,
            "output_token_count": output_tokens,
            "finish_reason": finish_reason,
            "output": response_json,
            "time_taken (sec)": end_time - start_time,
        }

    def infer_all_audio(self, prompt_list, audio_chunks):
        """Run inference for all audio chunks across multiple prompts."""
        date = datetime.now().strftime("%Y-%m-%d")
        os.makedirs(self.json_dir, exist_ok=True)
        log_data = []

        for i, prompt in enumerate(prompt_list):
            output_filename = f"{self.model}_prompt{i+3}_{self.temperature}_{date}.json"
            output_path = os.path.join(self.json_dir, output_filename)
            if os.path.exists(output_path):
                continue

            start = time.time()
            results = parallelize(
                GeminiAudioInfer.infer_with_audio,
                zip([self] * len(audio_chunks), [prompt] * len(audio_chunks), audio_chunks),
                max_workers=self.max_workers,
            )
            total_time = time.time() - start

            summary = {
                "prompt_num": i + 3,
                "overall_time": total_time,
                "num_chunks": len(audio_chunks),
                "Total_Input_tokens": 0,
                "Total_Output_tokens": 0,
            }
            unpacked = []
            failed = []
            for args, res, err in results:
                if not err and isinstance(res, dict):
                    unpacked.append(res)
                    summary["Total_Input_tokens"] += res["input_token_count"] if res["input_token_count"] is not None else 0
                    summary["Total_Output_tokens"] += res["output_token_count"] if res["output_token_count"] is not None else 0
                else:
                    failed.append(args[-1][0])

            summary["Failed"] = failed
            summary["Workers"] = self.max_workers
            log_data.append(summary)

            with open(output_path, "w") as f:
                json.dump(unpacked, f, indent=4, default=str)

        self.save_inference_logs(log_data)
        log(f"Audio inferred: {self.video_path.split('/')[-1]}")
        return log_data

    def process_audio_to_excel(self):
        """Convert audio inference JSON results (prompt3 & prompt4) into Excel format."""
        folders = self.json_dir.split("/")
        date = datetime.now().strftime("%Y-%m-%d")
        processed_dir = "/".join(["processed_outputs"] + folders[1:-1])
        os.makedirs(processed_dir, exist_ok=True)

        out_file = os.path.join(processed_dir, f"{self.model}_audio_{date}.xlsx")
        if glob(os.path.join(processed_dir, f"{self.model}_audio_*.xlsx")):
            print("✅ Audio Excel already exists — skipping processing.")
            return out_file

        all_dfs = {}

        for i in range(3, 5):
            files = glob(os.path.join(self.json_dir, f"{self.model}_prompt{i}_*.json"))
            if not files:
                print(f"⚠️ No JSON files found for prompt {i}")
                continue

            files.sort()
            file = files[-1]

            with open(file, "r") as f:
                json_list = json.load(f)

            df = pd.DataFrame(json_list)
            df["good_json"] = df["output"].apply(lambda x: isinstance(json_to_dict(x), dict))
            good_df = df[df["good_json"]].reset_index(drop=True)

            if "model" not in good_df.columns:
                good_df["model"] = self.model
            if "temperature" not in good_df.columns:
                good_df["temperature"] = None

            print(good_df.columns)

            json_df = pd.json_normalize(good_df["output"], max_level=0, errors="ignore")
            final_df = pd.concat([good_df, json_df], axis=1)
            final_df["prompt_num"] = i

            all_dfs[i] = final_df

        if not all_dfs:
            print("❌ No valid audio JSONs found.")
            return None

        print(all_dfs[3].columns)
        print(all_dfs[4].columns)

        merged_df = pd.merge(
            all_dfs[3],
            all_dfs[4],
            on=["audio_chunk", "num_audio_parts", "temperature", "model"],
            suffixes=("_prompt3", "_prompt4"),
        )

        merged_df["movie"] = self.video_path.split("/")[-1].replace(".mp4", "")

        merged_df.to_excel(out_file, index=False)
        print(f"✅ Processed audio JSONs to Excel: {out_file}")
        return out_file

    def process_audio_to_excel_(self):
        """Convert audio inference JSON results into Excel format (alternate merge)."""
        folders = self.json_dir.split("/")
        date = datetime.now().strftime("%Y-%m-%d")
        processed_dir = "/".join(["processed_outputs"] + folders[1:-1])
        os.makedirs(processed_dir, exist_ok=True)

        if glob(os.path.join(processed_dir, f"{self.model}_audio_*.xlsx")):
            return

        all_dfs = []
        for i in range(3, 5):
            files = glob(os.path.join(self.json_dir, f"{self.model}_prompt{i}_*.json"))
            if not files:
                continue
            files.sort()
            file = files[-1]

            with open(file, "r") as f:
                json_list = json.load(f)
                df = pd.DataFrame(json_list)
                df["good_json"] = df["output"].apply(lambda x: isinstance(json_to_dict(x), dict))
                good_df = df[df["good_json"]].reset_index(drop=True)
                bad_df = df[~df["good_json"]].reset_index(drop=True)
                json_df = pd.json_normalize(good_df["output"], max_level=0, errors="ignore")
                final_df = pd.concat([good_df, json_df], axis=1)
                final_df["prompt_num"] = i
                tmp_df = pd.concat([final_df, bad_df])
                print(tmp_df.columns)
                all_dfs.append(pd.concat([final_df, bad_df]))

        if not all_dfs:
            print("No valid audio JSONs found.")
            return None
        final_df = pd.merge(all_dfs[0], all_dfs[1], on=["audio_chunk"])
        if "model" not in final_df.columns:
            final_df["model"] = self.model
        if "temperature" not in final_df.columns:
            final_df["temperature"] = self.temperature
        final_df = pd.concat(all_dfs).reset_index(drop=True)
        final_df["movie"] = self.video_path.split("/")[-1].replace(".mp4", "")

        out_file = os.path.join(processed_dir, f"{self.model}_audio_{date}.xlsx")
        final_df.to_excel(out_file, index=False)
        print("Processing audio JSON to Excel successful")
        return out_file

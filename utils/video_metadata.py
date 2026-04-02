import subprocess
import math
import json

import pytesseract
import cv2
import re

def extract_timecode(video_path):
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    # Check if video opened successfully
    if not cap.isOpened():
        print("Error: Could not open video (possibly corrupted).")
        return False
    
    # Read the first frame
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("Error: Could not read first frame (video may be corrupted).")
        return False

    # Get frame dimensions
    height, width, _ = frame.shape

    # Define bottom-center crop area
    crop_height = int(height * 0.15)  # Bottom 10% of the frame
    crop_width = int(width * 0.3)  # Center 30% of the width
    x_start = (width - crop_width) // 2
    y_start = height - crop_height

    cropped = frame[y_start:y_start + crop_height, x_start:x_start + crop_width]

    # Convert to grayscale for better OCR
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Show cropped image for verification
    # cv2.imshow("Cropped Timecode Region", thresh)
    # cv2.waitKey(5000)
    # cv2.destroyAllWindows()

    # Run OCR
    custom_oem_psm_config = r'--oem 1 --psm 6'  # Optimized for a single line of text
    text = pytesseract.image_to_string(thresh, config=custom_oem_psm_config).strip()
    timecode_pattern = r'\d{1,2}(\s*[:.]\s*\d{1,2}){3}'
    text = re.sub(r'L', '1', text)
    text = re.sub(r'O', '0', text)
    text = re.sub(r'7', ':', text)
    text = re.sub(r'\.', ':', text)
    match = re.search(timecode_pattern, text)

    if match:
        print(match.group())
        tc = match.group()
        tc = ':'.join(map(lambda x: f'{int(x.strip()):02}', tc.split(':')))
        # print(f"Extracted Timecode: {tc}")
        return tc, True
    else:
        # print("No timecode detected.")
        cv2.imshow("Cropped Timecode Region", thresh)
        cv2.waitKey(5000)
        # cv2.destroyAllWindows()
        print('TC:', text)
        return text, False

    # return '09:59:50:00', True

def check_audio_in_video(video_path):
    """Check if a video file contains an audio stream."""
    cmd = [
        "ffprobe", "-v", "error", 
        "-select_streams", "a", 
        "-show_entries", "stream=index", 
        "-of", "json", video_path
    ]
    
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    
    try:
        metadata = json.loads(result.stdout)
        if "streams" in metadata and metadata["streams"]:
            return {"audio_present": True, "audio_streams": len(metadata["streams"])}
        return {"audio_present": False}
    except json.JSONDecodeError:
        return {"error": "Could not parse ffprobe output"}

def check_media_integrity(video_path):
    cmd = ["ffprobe", "-v", "error", "-i", video_path, "-show_entries", "format=duration", "-of", "json"]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if result.stderr:
        return {"status": "corrupted", "error": result.stderr.strip()}
    
    try:
        metadata = json.loads(result.stdout)
        if "duration" in metadata["format"]:
            return {"status": "ok", "duration": metadata["format"]["duration"]}
    except json.JSONDecodeError:
        return {"status": "corrupted", "error": "Invalid metadata"}

    return {"status": "unknown"}

def get_video_metadata(video_path, tc=None):
    try:
        # Get metadata using ffprobe
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,bit_rate",
            "-show_entries", "format=duration,size,start_time",
            "-of", "json", video_path
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        integrity = check_media_integrity(video_path)
        audio_check = check_audio_in_video(video_path)

        metadata = json.loads(result.stdout)
        filename = video_path.split('/')[-1]

        # Extract required information
        width = metadata["streams"][0]["width"]
        height = metadata["streams"][0]["height"]
        bitrate = int(metadata["streams"][0].get("bit_rate", 0))  # in bits per second
        duration = float(metadata["format"]["duration"])  # in seconds
        filesize = int(metadata["format"]["size"])  # in bytes
        # start_time = float(metadata["format"].get("start_time", 0))  # First frame timecode

        # Convert bitrate to Mbps
        bitrate_mbps = bitrate / 1_000_000

        # Convert filesize to MB
        filesize_mb = filesize / (1024 * 1024)

        if not tc:
            timecode, flag = extract_timecode(video_path)
        else:
            timecode, flag = tc, True 

        agg_flag = integrity['status'] == 'ok' and flag and audio_check.get('audio_present') and width < 700

        return {
            "filename": filename,
            "resolution": f"{width}x{height}",
            "filesize_mb": round(filesize_mb, 2),
            "bitrate_mbps": round(bitrate_mbps, 2),
            "duration_sec": round(duration, 2),
            "not_corrupt": integrity['status'] == 'ok',
            "audio_present": audio_check.get('audio_present'),
            "timecode_present": flag,
            "timecode": timecode
            # "start_timecode": round(start_time, 3)  # First frame timecode in seconds
        }, agg_flag

    except Exception as e:
        return {"filename": filename, "error": "Error occured while getting metadata. Check file"}, False

def get_video_duration(video_path):
    """Gets the video duration using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", video_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    duration = float(result.stdout.strip())
    return math.ceil(duration)  # Round up

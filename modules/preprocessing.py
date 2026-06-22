import cv2
import numpy as np
import subprocess
import torch
import torchaudio
import os
import tempfile
import librosa

def extract_frames(video_path, max_frames=16):
    """
    Reads a video and extracts `max_frames` evenly spaced frames.
    Prevents loading the entire video into RAM.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video {video_path}")
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        # Fallback if frame count is unavailable
        frames_list = []
        while True:
            ret, frame = cap.read()
            if not ret: break
            frames_list.append(frame)
        total_frames = len(frames_list)
        if total_frames == 0:
            return np.zeros((max_frames, 224, 224, 3), dtype=np.uint8)
    else:
        frames_list = None
        
    # Calculate frame indices to extract evenly spaced frames
    indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
    
    extracted_frames = []
    
    if frames_list is not None:
        for idx in indices:
            frame = frames_list[idx]
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            extracted_frames.append(frame)
    else:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                extracted_frames.append(frame)
            else:
                # Padding if frame read fails
                extracted_frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
                
    cap.release()
    
    # If for some reason we didn't get enough frames, pad with zeros
    while len(extracted_frames) < max_frames:
        extracted_frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
        
    return extracted_frames

def extract_audio_mel(video_or_audio_path, sample_rate=16000, duration=3, n_mels=128):
    """
    Extracts audio from a video or reads an audio file, and computes the Mel Spectrogram.
    Uses ffmpeg for fast audio extraction from video without loading video frames.
    """
    # Create a temporary file to save the extracted audio
    try:
        # Check if it's already an audio file
        if video_or_audio_path.lower().endswith(('.wav', '.mp3', '.flac')):
            waveform, sr = torchaudio.load(video_or_audio_path)
        else:
            # Extract audio using ffmpeg and librosa
            # This is more robust than saving to a temp file if ffmpeg is available
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_audio:
                tmp_path = tmp_audio.name
            
            command = [
                'ffmpeg',
                '-i', video_or_audio_path,
                '-vn', # no video
                '-acodec', 'pcm_s16le',
                '-ar', str(sample_rate),
                '-ac', '1', # mono
                '-y', # overwrite
                '-loglevel', 'quiet',
                tmp_path
            ]
            subprocess.run(command, check=True)
            waveform, sr = torchaudio.load(tmp_path)
            os.remove(tmp_path)
            
    except Exception as e:
        # If no audio or extraction fails, return an empty spectrogram
        waveform = torch.zeros(1, sample_rate * duration)
        sr = sample_rate

    # Resample if necessary
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=sample_rate)
        waveform = resampler(waveform)

    # Pad or truncate to target duration
    target_length = sample_rate * duration
    if waveform.shape[1] > target_length:
        waveform = waveform[:, :target_length]
    else:
        padding = target_length - waveform.shape[1]
        waveform = torch.nn.functional.pad(waveform, (0, padding))

    # Compute Mel Spectrogram
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_mels=n_mels,
        n_fft=1024,
        hop_length=512
    )
    
    mel_spec = mel_transform(waveform) # Shape: (1, n_mels, time)
    # Convert to log scale (dB)
    mel_spec = torchaudio.transforms.AmplitudeToDB()(mel_spec)
    
    return mel_spec

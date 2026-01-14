import os
import soundfile as sf
import librosa
import numpy as np
import pandas as pd

TARGET_SR = 22050
TARGET_SUBTYPE = 'PCM_16'

def load_dataset(csv_path):
    """
    Loads the dataset from a CSV file.
    Expected columns: filename, text, speaker_id
    """
    if not os.path.exists(csv_path):
        return None, "CSV file not found."
    
    try:
        df = pd.read_csv(csv_path)
        required_columns = ['filename', 'text', 'speaker_id']
        if not all(col in df.columns for col in required_columns):
            return None, f"CSV must contain columns: {', '.join(required_columns)}"
        
        # Ensure filenames have .wav extension
        df['filename'] = df['filename'].apply(lambda x: x if x.endswith('.wav') else f"{x}.wav")
        return df, None
    except Exception as e:
        return None, f"Error loading CSV: {str(e)}"

def process_and_save_audio(audio_data, output_filename, output_dir="recordings"):
    """
    Processes the audio data and saves it to the specified path.
    - Resamples to 22050 Hz
    - Converts to Mono
    - Saves as 16-bit PCM WAV
    
    Args:
        audio_data: Tuple (sample_rate, numpy_array) from Gradio.
        output_filename: Name of the file to save.
        output_dir: Directory to save the file in.
    """
    if audio_data is None:
        return "No audio recorded."

    original_sr, audio = audio_data
    
    # Ensure audio is float32 for processing
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
        if np.max(np.abs(audio)) > 1.0:
            audio /= 32768.0 # Normalize 16-bit int to float if needed

    # Convert to Mono if stereo
    if len(audio.shape) > 1:
        audio = librosa.to_mono(audio.T)

    # Resample if necessary
    if original_sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=original_sr, target_sr=TARGET_SR)

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)

    # Save as 16-bit PCM WAV
    try:
        sf.write(output_path, audio, TARGET_SR, subtype=TARGET_SUBTYPE)
        return f"Saved: {output_filename}"
    except Exception as e:
        return f"Error saving file: {str(e)}"

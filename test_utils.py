import unittest
import numpy as np
import os
import soundfile as sf
from utils import process_and_save_audio

class TestAudioProcessing(unittest.TestCase):
    def test_audio_processing(self):
        # Create dummy audio: 44100Hz, Stereo, 1 second
        sr = 44100
        duration = 1.0
        t = np.linspace(0, duration, int(sr * duration))
        # Simple sine wave
        audio_L = 0.5 * np.sin(2 * np.pi * 440 * t)
        audio_R = 0.5 * np.sin(2 * np.pi * 440 * t)
        audio_stereo = np.vstack((audio_L, audio_R)).T.astype(np.float32)
        
        output_file = "test_output.wav"
        output_dir = "test_recordings"
        
        # Run processing
        msg = process_and_save_audio((sr, audio_stereo), output_file, output_dir=output_dir)
        print(msg)
        
        file_path = os.path.join(output_dir, output_file)
        self.assertTrue(os.path.exists(file_path), "Output file should exist")
        
        # Verify properties
        data, file_sr = sf.read(file_path)
        self.assertEqual(file_sr, 22050, "Sample rate should be 22050")
        self.assertEqual(len(data.shape), 1, "Audio should be mono")
        
        # Clean up
        import shutil
        shutil.rmtree(output_dir)

if __name__ == '__main__':
    unittest.main()

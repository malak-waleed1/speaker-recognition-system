## Speaker Recognition System (GUI)

An easy-to-use desktop application for training a speaker recognition model and performing real-time speaker identification from your microphone. It uses audio preprocessing, MFCC feature extraction, and a machine learning classifier (Random Forest or SVM) behind a simple Tkinter GUI.

### Features
- **Audio preprocessing**: noise removal and normalization
- **MFCC + deltas** feature extraction
- **ML models**: Random Forest or SVM (scikit-learn)
- **Real-time prediction** from microphone
- **GUI** for adding speakers, training, and live testing

### Folder structure
- `speaker_recognition_system.py`: main application
- `speaker_data/`: app data folder created automatically
  - `speaker_model.pkl`: saved trained model
  - `speaker_features.pkl`: stored features for each speaker
  - `audio_samples/`: placeholder directory for any audio assets you want to keep

### Requirements
- Windows 10/11
- Python 3.9–3.11 recommended
- A working microphone

### Setup (Windows)
1. Open PowerShell in the project folder.
2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate
   ```
3. Upgrade pip and install dependencies:
   ```powershell
   python -m pip install --upgrade pip wheel
   pip install -r requirements.txt
   ```

If installing `pyaudio` fails on Windows:
- Try installing via pipwin:
  ```powershell
  pip install pipwin
  pipwin install pyaudio
  ```
- Or install a prebuilt wheel compatible with your Python version, then re-run `pip install -r requirements.txt`.

### Run the app
```powershell
python speaker_recognition_system.py
```

### How to use
1. **Add speakers**
   - Enter a speaker name in the left panel.
   - Click **Add Speaker** and select one or more audio files (`.wav`, `.mp3`, `.flac`, `.m4a`).
   - The app preprocesses audio and stores extracted features.
2. **Train the model**
   - Click **Train Model**. After training, the model is saved to `speaker_data/speaker_model.pkl`.
3. **Live recognition**
   - Set the recording duration (seconds).
   - Click **Start Recording** to capture audio from your microphone and predict the speaker.

### Tips
- Use clear, relatively noise-free recordings for better accuracy.
- Add multiple samples per speaker (varied phrases) before training.
- Keep the same sample rate across files if possible; the app resamples to 22050 Hz internally.

### Troubleshooting
- **No default input device / OSError -9996**: Ensure a microphone is connected and set as the default recording device in Windows Sound settings.
- **Model not trained**: You must add at least one speaker with audio and click **Train Model** before live recognition.
- **PyAudio installation issues**: Use `pipwin install pyaudio` as shown above.
- **MP3 playback/reading issues**: Installing `audioread` is included; ensure FFmpeg is accessible on your system if some formats fail.

### License
This project is provided as-is for educational and experimental purposes.

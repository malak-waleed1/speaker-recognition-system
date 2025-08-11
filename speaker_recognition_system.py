import librosa
import soundfile as sf
import numpy as np
import joblib
import os
import json
import pickle
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import time
import pyaudio
import wave
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

class AudioPreprocessor:
    """Handles audio preprocessing including noise removal and normalization"""
    
    def __init__(self, sample_rate=22050):
        self.sample_rate = sample_rate
        
    def load_audio(self, file_path):
        """Load audio file and resample to target sample rate"""
        try:
            audio, sr = librosa.load(file_path, sr=self.sample_rate)
            return audio, sr
        except Exception as e:
            raise Exception(f"Error loading audio file: {str(e)}")
    
    def remove_noise(self, audio, noise_reduce_factor=0.1):
        """Remove noise using spectral gating"""
        # Compute spectrogram
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)
        phase = np.angle(stft)
        
        # Estimate noise from first few frames
        noise_estimate = np.mean(magnitude[:, :10], axis=1, keepdims=True)
        
        # Apply spectral gating
        gain = magnitude / (noise_estimate + 1e-8)
        gain = np.maximum(gain, noise_reduce_factor)
        
        # Reconstruct audio
        cleaned_stft = magnitude / gain * np.exp(1j * phase)
        cleaned_audio = librosa.istft(cleaned_stft)
        
        return cleaned_audio
    
    def normalize_audio(self, audio):
        """Normalize audio to prevent clipping and ensure consistent levels"""
        # Peak normalization
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.95
        
        return audio
    
    def preprocess_audio(self, file_path, apply_noise_reduction=True):
        """Complete audio preprocessing pipeline"""
        # Load and resample audio
        audio, sr = self.load_audio(file_path)
        
        # Remove noise if requested
        if apply_noise_reduction:
            audio = self.remove_noise(audio)
        
        # Normalize audio
        audio = self.normalize_audio(audio)
        
        return audio, sr

class FeatureExtractor:
    """Handles MFCC feature extraction and processing"""
    
    def __init__(self, n_mfcc=13, n_fft=2048, hop_length=512):
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
    
    def extract_mfcc(self, audio, sr):
        """Extract MFCC features from audio"""
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=self.n_mfcc,
                                    n_fft=self.n_fft, hop_length=self.hop_length)
        
        # Compute delta and delta-delta features
        mfcc_delta = librosa.feature.delta(mfccs)
        mfcc_delta2 = librosa.feature.delta(mfccs, order=2)
        
        # Concatenate all features
        features = np.concatenate([mfccs, mfcc_delta, mfcc_delta2], axis=0)
        
        return features
    
    def extract_statistical_features(self, mfcc_features):
        """Extract statistical features from MFCC coefficients"""
        # Calculate statistics for each MFCC coefficient
        mean_features = np.mean(mfcc_features, axis=1)
        std_features = np.std(mfcc_features, axis=1)
        min_features = np.min(mfcc_features, axis=1)
        max_features = np.max(mfcc_features, axis=1)
        
        # Concatenate all statistical features
        statistical_features = np.concatenate([
            mean_features, std_features, min_features, max_features
        ])
        
        return statistical_features
    
    def extract_features(self, audio, sr):
        """Complete feature extraction pipeline"""
        # Extract MFCC features
        mfcc_features = self.extract_mfcc(audio, sr)
        
        # Extract statistical features
        statistical_features = self.extract_statistical_features(mfcc_features)
        
        return statistical_features

class SpeakerClassifier:
    """Machine learning classifier for speaker recognition"""
    
    def __init__(self, model_type='random_forest'):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.speakers = []
        self.is_trained = False
        
    def create_model(self):
        """Create and initialize the machine learning model"""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif self.model_type == 'svm':
            self.model = SVC(kernel='rbf', probability=True, random_state=42)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def prepare_training_data(self, features_dict):
        """Prepare training data from features dictionary"""
        X = []
        y = []
        
        for speaker, features_list in features_dict.items():
            for features in features_list:
                X.append(features)
                y.append(speaker)
        
        return np.array(X), np.array(y)
    
    def train(self, features_dict):
        """Train the speaker recognition model"""
        # Create model if not exists
        if self.model is None:
            self.create_model()
        
        # Prepare training data
        X, y = self.prepare_training_data(features_dict)
        
        if len(X) == 0:
            raise ValueError("No training data provided")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Store speaker names
        self.speakers = list(features_dict.keys())
        self.is_trained = True
        
        return {
            'accuracy': accuracy,
            'classification_report': classification_report(y_test, y_pred),
            'n_speakers': len(self.speakers),
            'n_samples': len(X)
        }
    
    def predict(self, features):
        """Predict speaker from features"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Scale features
        features_scaled = self.scaler.transform([features])
        
        # Predict
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        return prediction, probabilities
    
    def save_model(self, filepath):
        """Save the trained model and scaler"""
        if not self.is_trained:
            raise ValueError("No trained model to save")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'speakers': self.speakers,
            'model_type': self.model_type,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.speakers = model_data['speakers']
        self.model_type = model_data['model_type']
        self.is_trained = model_data['is_trained']
        
        print(f"Model loaded from {filepath}")
        print(f"Trained speakers: {self.speakers}")

class AudioRecorder:
    """Handles real-time audio recording"""
    
    def __init__(self, sample_rate=22050, chunk_size=1024, channels=1):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.channels = channels
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.is_recording = False
        
    def start_recording(self):
        """Start audio recording"""
        if self.is_recording:
            return
        
        self.stream = self.audio.open(
            format=pyaudio.paFloat32,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        self.is_recording = True
    
    def stop_recording(self):
        """Stop audio recording"""
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        self.is_recording = False
    
    def record_audio(self, duration=3):
        """Record audio for specified duration"""
        self.start_recording()
        
        frames = []
        for _ in range(0, int(self.sample_rate / self.chunk_size * duration)):
            data = self.stream.read(self.chunk_size)
            frames.append(data)
        
        self.stop_recording()
        
        # Convert frames to numpy array
        audio_data = np.frombuffer(b''.join(frames), dtype=np.float32)
        return audio_data
    
    def __del__(self):
        """Cleanup audio resources"""
        if self.stream:
            self.stream.close()
        if self.audio:
            self.audio.terminate()

class SpeakerRecognitionSystem:
    """Main speaker recognition system"""
    
    def __init__(self):
        self.preprocessor = AudioPreprocessor()
        self.feature_extractor = FeatureExtractor()
        self.classifier = SpeakerClassifier()
        self.recorder = AudioRecorder()
        
        # Data storage
        self.data_dir = "speaker_data"
        self.model_file = os.path.join(self.data_dir, "speaker_model.pkl")
        self.features_file = os.path.join(self.data_dir, "speaker_features.pkl")
        
        self.create_directories()
        self.load_model()
        
    def create_directories(self):
        """Create necessary directories"""
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
        if not os.path.exists(os.path.join(self.data_dir, "audio_samples")):
            os.makedirs(os.path.join(self.data_dir, "audio_samples"))
    
    def load_model(self):
        """Load trained model if exists"""
        if os.path.exists(self.model_file):
            try:
                self.classifier.load_model(self.model_file)
                print("Loaded existing speaker recognition model")
            except Exception as e:
                print(f"Error loading model: {e}")
    
    def add_speaker(self, name, audio_files):
        """Add a new speaker to the system"""
        features_list = []
        
        for audio_file in audio_files:
            try:
                # Preprocess audio
                audio, sr = self.preprocessor.preprocess_audio(audio_file)
                
                # Extract features
                features = self.feature_extractor.extract_features(audio, sr)
                features_list.append(features)
                
            except Exception as e:
                print(f"Error processing {audio_file}: {e}")
                continue
        
        if not features_list:
            return False, "No valid audio files processed"
        
        # Store features
        self.save_speaker_features(name, features_list)
        
        return True, f"Successfully added {name} with {len(features_list)} samples"
    
    def save_speaker_features(self, name, features_list):
        """Save speaker features to file"""
        features_data = {}
        
        if os.path.exists(self.features_file):
            with open(self.features_file, 'rb') as f:
                features_data = pickle.load(f)
        
        features_data[name] = features_list
        
        with open(self.features_file, 'wb') as f:
            pickle.dump(features_data, f)
    
    def load_speaker_features(self):
        """Load all speaker features from file"""
        if not os.path.exists(self.features_file):
            return {}
        
        with open(self.features_file, 'rb') as f:
            return pickle.load(f)
    
    def train_model(self):
        """Train the speaker recognition model"""
        # Load all speaker features
        features_dict = self.load_speaker_features()
        
        if not features_dict:
            return False, "No speaker data available for training"
        
        try:
            # Train the model
            results = self.classifier.train(features_dict)
            
            # Save the trained model
            self.classifier.save_model(self.model_file)
            
            return True, f"Model trained successfully. Accuracy: {results['accuracy']:.2f}"
            
        except Exception as e:
            return False, f"Error training model: {str(e)}"
    
    def predict_speaker(self, audio_data):
        """Predict speaker from audio data"""
        if not self.classifier.is_trained:
            return "Unknown", [0.0], "Model not trained"
        
        try:
            # Preprocess audio
            audio = self.preprocessor.normalize_audio(audio_data)
            
            # Extract features
            features = self.feature_extractor.extract_features(audio, self.preprocessor.sample_rate)
            
            # Predict speaker
            prediction, probabilities = self.classifier.predict(features)
            
            return prediction, probabilities, "Success"
            
        except Exception as e:
            return "Unknown", [0.0], f"Error in prediction: {str(e)}"
    
    def record_and_predict(self, duration=3):
        """Record audio and predict speaker"""
        try:
            # Record audio
            audio_data = self.recorder.record_audio(duration)
            
            # Predict speaker
            prediction, probabilities, status = self.predict_speaker(audio_data)
            
            return prediction, probabilities, status
            
        except Exception as e:
            return "Unknown", [0.0], f"Error recording/predicting: {str(e)}"

class SpeakerRecognitionGUI:
    """GUI for the speaker recognition system"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Speaker Recognition System")
        self.root.geometry("1000x700")
        
        self.speaker_system = SpeakerRecognitionSystem()
        self.is_recording = False
        
        self.setup_gui()
    
    def setup_gui(self):
        """Setup the GUI interface"""
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Left panel - Controls
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side="left", fill="y", padx=(0, 10))
        
        # Speaker management
        speaker_frame = ttk.LabelFrame(left_frame, text="Speaker Management")
        speaker_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Label(speaker_frame, text="Speaker Name:").pack(anchor="w", padx=5, pady=(5, 0))
        self.name_entry = ttk.Entry(speaker_frame)
        self.name_entry.pack(fill="x", padx=5, pady=(0, 5))
        
        ttk.Button(speaker_frame, text="Add Speaker", 
                  command=self.add_speaker).pack(fill="x", padx=5, pady=5)
        ttk.Button(speaker_frame, text="Train Model", 
                  command=self.train_model).pack(fill="x", padx=5, pady=5)
        
        # Real-time recognition
        recog_frame = ttk.LabelFrame(left_frame, text="Real-time Recognition")
        recog_frame.pack(fill="x", pady=(0, 10))
        
        self.record_button = ttk.Button(recog_frame, text="Start Recording", 
                                       command=self.toggle_recording)
        self.record_button.pack(fill="x", padx=5, pady=5)
        
        ttk.Label(recog_frame, text="Recording Duration (seconds):").pack(anchor="w", padx=5)
        self.duration_var = tk.StringVar(value="3")
        duration_entry = ttk.Entry(recog_frame, textvariable=self.duration_var)
        duration_entry.pack(fill="x", padx=5, pady=(0, 5))
        
        # Results
        results_frame = ttk.LabelFrame(left_frame, text="Recognition Results")
        results_frame.pack(fill="x", pady=(0, 10))
        
        self.result_label = ttk.Label(results_frame, text="No prediction yet")
        self.result_label.pack(padx=5, pady=5)
        
        self.confidence_label = ttk.Label(results_frame, text="")
        self.confidence_label.pack(padx=5, pady=5)
        
        # Status
        status_frame = ttk.LabelFrame(left_frame, text="System Status")
        status_frame.pack(fill="x")
        
        self.status_label = ttk.Label(status_frame, text="Ready")
        self.status_label.pack(padx=5, pady=5)
        
        # Right panel - Speaker list and logs
        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side="right", fill="both", expand=True)
        
        # Speaker list
        list_frame = ttk.LabelFrame(right_frame, text="Registered Speakers")
        list_frame.pack(fill="both", expand=True, pady=(0, 10))
        
        self.speaker_listbox = tk.Listbox(list_frame)
        self.speaker_listbox.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Logs
        log_frame = ttk.LabelFrame(right_frame, text="System Logs")
        log_frame.pack(fill="both", expand=True)
        
        self.log_text = tk.Text(log_frame, wrap="word", height=10)
        self.log_text.pack(fill="both", expand=True, padx=5, pady=5)
        
        self.update_speaker_list()
        self.log("Speaker Recognition System initialized")
    
    def log(self, message):
        """Add message to log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_message = f"[{timestamp}] {message}\n"
        self.log_text.insert(tk.END, log_message)
        self.log_text.see(tk.END)
    
    def update_speaker_list(self):
        """Update the speaker listbox"""
        self.speaker_listbox.delete(0, tk.END)
        features_dict = self.speaker_system.load_speaker_features()
        for speaker in features_dict.keys():
            self.speaker_listbox.insert(tk.END, speaker)
    
    def add_speaker(self):
        """Add a new speaker to the system"""
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showerror("Error", "Please enter a speaker name")
            return
        
        # Open file dialog to select audio files
        audio_files = filedialog.askopenfilenames(
            title="Select audio files for speaker",
            filetypes=[("Audio files", "*.wav *.mp3 *.flac *.m4a")]
        )
        
        if audio_files:
            self.log(f"Adding speaker: {name} with {len(audio_files)} audio files")
            
            success, message = self.speaker_system.add_speaker(name, audio_files)
            
            if success:
                messagebox.showinfo("Success", message)
                self.name_entry.delete(0, tk.END)
                self.update_speaker_list()
                self.log(f"Successfully added speaker: {name}")
            else:
                messagebox.showerror("Error", message)
                self.log(f"Error adding speaker: {message}")
    
    def train_model(self):
        """Train the speaker recognition model"""
        self.log("Training speaker recognition model...")
        self.status_label.config(text="Training...")
        
        # Train in separate thread
        def train_thread():
            success, message = self.speaker_system.train_model()
            
            # Update GUI in main thread
            self.root.after(0, lambda: self.training_complete(success, message))
        
        threading.Thread(target=train_thread, daemon=True).start()
    
    def training_complete(self, success, message):
        """Handle training completion"""
        if success:
            messagebox.showinfo("Success", message)
            self.status_label.config(text="Model trained")
            self.log("Model training completed successfully")
        else:
            messagebox.showerror("Error", message)
            self.status_label.config(text="Training failed")
            self.log(f"Model training failed: {message}")
    
    def toggle_recording(self):
        """Toggle recording state"""
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()
    
    def start_recording(self):
        """Start recording and prediction"""
        if not self.speaker_system.classifier.is_trained:
            messagebox.showerror("Error", "Please train the model first")
            return
        
        self.is_recording = True
        self.record_button.config(text="Stop Recording")
        self.status_label.config(text="Recording...")
        self.log("Started recording for speaker recognition")
        
        # Start recording in separate thread
        def record_thread():
            try:
                duration = float(self.duration_var.get())
                prediction, probabilities, status = self.speaker_system.record_and_predict(duration)
                
                # Update GUI in main thread
                self.root.after(0, lambda: self.recording_complete(prediction, probabilities, status))
                
            except Exception as e:
                self.root.after(0, lambda: self.recording_complete("Unknown", [0.0], str(e)))
        
        threading.Thread(target=record_thread, daemon=True).start()
    
    def stop_recording(self):
        """Stop recording"""
        self.is_recording = False
        self.record_button.config(text="Start Recording")
        self.status_label.config(text="Ready")
        self.log("Stopped recording")
    
    def recording_complete(self, prediction, probabilities, status):
        """Handle recording completion"""
        self.stop_recording()
        
        if status == "Success":
            confidence = max(probabilities) * 100
            self.result_label.config(text=f"Predicted Speaker: {prediction}")
            self.confidence_label.config(text=f"Confidence: {confidence:.1f}%")
            self.log(f"Recognition result: {prediction} (confidence: {confidence:.1f}%)")
        else:
            self.result_label.config(text="Recognition failed")
            self.confidence_label.config(text="")
            self.log(f"Recognition error: {status}")
    
    def run(self):
        """Start the GUI application"""
        self.root.mainloop()

def main():
    """Main function to run the speaker recognition system"""
    print("Starting Speaker Recognition System...")
    print("Features:")
    print("- Audio preprocessing (noise removal, normalization)")
    print("- MFCC feature extraction")
    print("- Machine learning classification (Random Forest/SVM)")
    print("- Real-time speaker prediction")
    print("- Modular and extensible architecture")
    print("- User-friendly GUI interface")
    
    app = SpeakerRecognitionGUI()
    app.run()

if __name__ == "__main__":
    main() 
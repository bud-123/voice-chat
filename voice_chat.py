#!/usr/bin/env python3
"""
Lightweight Voice Chat Implementation with Coqui TTS
Dependencies identified for Docker image:
- openai (for chat API only)
- pyaudio
- speech_recognition
- pydub
- TTS (Coqui TTS - neural local TTS)
- torch, torchaudio (for neural models)
- requests
- python-dotenv
"""

import os
import sys
import time
import threading
import queue
import tempfile
from pathlib import Path
from typing import Optional, List

try:
    import openai
    import pyaudio
    import speech_recognition as sr
    from pydub import AudioSegment
    from pydub.playback import play
    import requests
    from TTS.api import TTS
    import torch
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install openai pyaudio speechrecognition pydub TTS torch torchaudio requests python-dotenv")
    print("System: sudo apt-get install espeak espeak-data libespeak1 libespeak-dev portaudio19-dev ffmpeg")
    sys.exit(1)

class CoquiVoiceChat:
    def __init__(self, api_key: str):
        """Initialize voice chat with OpenAI API key and Coqui TTS."""
        self.client = openai.OpenAI(api_key=api_key)
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        
        # Initialize Coqui TTS
        self.tts_models = {}
        self.current_model = None
        self.setup_coqui_tts()
        
        # Audio settings
        self.sample_rate = 16000
        self.chunk_size = 1024
        self.audio_format = pyaudio.paInt16
        
        # Initialize PyAudio
        self.audio = pyaudio.PyAudio()
        
        # Conversation history
        self.conversation = [
            {"role": "system", "content": "You are a helpful AI assistant. Keep responses conversational and concise."}
        ]
        
        print("🎤 Coqui TTS Voice Chat initialized!")

    def setup_coqui_tts(self):
        """Initialize Coqui TTS with available models."""
        print("🧠 Initializing Coqui TTS...")
        
        # Available models (from fast to high quality)
        self.available_models = {
            "fast": "tts_models/en/ljspeech/tacotron2-DDC",
            "quality": "tts_models/en/ljspeech/glow-tts",
            "vits": "tts_models/en/ljspeech/vits",
            "neural": "tts_models/en/vctk/vits",  # Multi-speaker
            "xtts": "tts_models/multilingual/multi-dataset/xtts_v2"  # Most advanced
        }
        
        # Try to load the default model
        try:
            model_name = self.available_models["quality"]  # Good balance of speed/quality
            print(f"📥 Loading TTS model: {model_name}")
            print("⏳ This may take a few minutes on first run (downloading model)...")
            
            self.current_model = TTS(model_name=model_name)
            print("✅ Coqui TTS ready!")
            
            # Check if GPU is available
            if torch.cuda.is_available():
                print(f"🚀 GPU detected: {torch.cuda.get_device_name()}")
                self.current_model.to("cuda")
            else:
                print("💻 Using CPU for TTS generation")
                
        except Exception as e:
            print(f"❌ Failed to load Coqui TTS: {e}")
            print("💡 Trying fallback to basic model...")
            try:
                model_name = self.available_models["fast"]
                self.current_model = TTS(model_name=model_name)
                print("✅ Fallback TTS model loaded!")
            except Exception as e2:
                print(f"❌ All TTS models failed: {e2}")
                sys.exit(1)

    def list_available_models(self):
        """List all available Coqui TTS models."""
        print("\n🧠 Available Coqui TTS Models:")
        for key, model_path in self.available_models.items():
            status = "✅ Loaded" if self.current_model and model_path in str(self.current_model) else "📥 Available"
            print(f"  {key}: {model_path} - {status}")
        
        # List all TTS models
        print("\n📋 All TTS Models (use 'model <full_name>' to switch):")
        try:
            models = TTS.list_models()
            for i, model in enumerate(models[:10]):  # Show first 10
                print(f"  {i+1}. {model}")
            if len(models) > 10:
                print(f"  ... and {len(models)-10} more models")
        except Exception as e:
            print(f"❌ Error listing models: {e}")

    def switch_model(self, model_key_or_name: str):
        """Switch to a different TTS model."""
        try:
            # Check if it's a predefined key
            if model_key_or_name in self.available_models:
                model_name = self.available_models[model_key_or_name]
            else:
                model_name = model_key_or_name
            
            print(f"🔄 Switching to model: {model_name}")
            print("⏳ Loading new model...")
            
            self.current_model = TTS(model_name=model_name)
            
            if torch.cuda.is_available():
                self.current_model.to("cuda")
            
            print("✅ Model switched successfully!")
            
        except Exception as e:
            print(f"❌ Failed to switch model: {e}")

    def get_model_speakers(self):
        """Get available speakers for multi-speaker models."""
        try:
            if hasattr(self.current_model, 'speakers') and self.current_model.speakers:
                print(f"\n🎭 Available speakers: {len(self.current_model.speakers)}")
                for i, speaker in enumerate(self.current_model.speakers[:10]):  # Show first 10
                    print(f"  {i}: {speaker}")
                if len(self.current_model.speakers) > 10:
                    print(f"  ... and {len(self.current_model.speakers)-10} more speakers")
                return self.current_model.speakers
            else:
                print("ℹ️ Current model doesn't support multiple speakers")
                return None
        except Exception as e:
            print(f"❌ Error getting speakers: {e}")
            return None

    def calibrate_microphone(self):
        """Calibrate microphone for ambient noise."""
        print("🔧 Calibrating microphone for ambient noise...")
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
        print("✅ Microphone calibrated!")

    def listen_for_speech(self) -> Optional[str]:
        """Listen for speech and convert to text using local speech recognition."""
        print("🎤 Listening...")
        
        try:
            with self.microphone as source:
                audio_data = self.recognizer.listen(source, timeout=1, phrase_time_limit=10)
            
            # Use Google's free speech recognition service
            text = self.recognizer.recognize_google(audio_data)
            return text.strip() if text.strip() else None
            
        except sr.UnknownValueError:
            return None
        except sr.RequestError as e:
            print(f"❌ Speech recognition error: {e}")
            return None
        except sr.WaitTimeoutError:
            return None
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            return None

    def get_ai_response(self, user_input: str) -> str:
        """Get response from OpenAI Chat API."""
        try:
            self.conversation.append({"role": "user", "content": user_input})
            
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=self.conversation,
                max_tokens=150,
                temperature=0.7
            )
            
            ai_response = response.choices[0].message.content.strip()
            self.conversation.append({"role": "assistant", "content": ai_response})
            
            # Keep conversation history manageable
            if len(self.conversation) > 20:
                self.conversation = self.conversation[:1] + self.conversation[-19:]
            
            return ai_response
            
        except Exception as e:
            print(f"❌ AI response error: {e}")
            return "Sorry, I encountered an error processing your request."

    def text_to_speech_coqui(self, text: str, speaker_idx: Optional[int] = None):
        """Convert text to speech using Coqui TTS."""
        try:
            print("🧠 Generating neural speech...")
            
            # Create temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_path = temp_file.name
            
            # Generate speech
            if speaker_idx is not None and hasattr(self.current_model, 'speakers'):
                # Multi-speaker model
                speakers = self.current_model.speakers
                if 0 <= speaker_idx < len(speakers):
                    speaker_name = speakers[speaker_idx]
                    self.current_model.tts_to_file(
                        text=text,
                        file_path=temp_path,
                        speaker=speaker_name
                    )
                else:
                    print(f"❌ Invalid speaker index: {speaker_idx}")
                    self.current_model.tts_to_file(text=text, file_path=temp_path)
            else:
                # Single speaker model
                self.current_model.tts_to_file(text=text, file_path=temp_path)
            
            # Play the generated audio
            print("🔊 Playing neural speech...")
            audio_segment = AudioSegment.from_wav(temp_path)
            play(audio_segment)
            
            # Cleanup
            os.unlink(temp_path)
            
        except Exception as e:
            print(f"❌ Coqui TTS error: {e}")
            print("📝 Text response:", text)

    def run_interactive_mode(self):
        """Run interactive voice chat mode."""
        print("\n🚀 Starting interactive neural voice chat!")
        print("Commands:")
        print("  - Press ENTER to start voice input")
        print("  - Type 'quit' or 'exit' to end")
        print("  - Type 'models' to list available TTS models")
        print("  - Type 'model <name>' to switch TTS model")
        print("  - Type 'speakers' to list available speakers")
        print("  - Type 'speaker <N>' to set speaker (for multi-speaker models)")
        print("  - Type any text for text-only mode")
        
        current_speaker = None
        
        while True:
            try:
                user_input = input("\n💬 You: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if user_input.lower() == 'models':
                    self.list_available_models()
                    continue
                
                if user_input.lower().startswith('model '):
                    model_name = user_input[6:].strip()
                    self.switch_model(model_name)
                    continue
                
                if user_input.lower() == 'speakers':
                    self.get_model_speakers()
                    continue
                
                if user_input.lower().startswith('speaker '):
                    try:
                        speaker_idx = int(user_input.split()[1])
                        speakers = self.get_model_speakers()
                        if speakers and 0 <= speaker_idx < len(speakers):
                            current_speaker = speaker_idx
                            print(f"🎭 Speaker set to: {speakers[speaker_idx]}")
                        else:
                            print("❌ Invalid speaker index")
                    except (IndexError, ValueError):
                        print("❌ Invalid speaker command. Use: speaker N")
                    continue
                
                if not user_input:  # Voice mode
                    print("🎤 Voice mode activated...")
                    user_input = self.listen_for_speech()
                    
                    if not user_input:
                        print("❌ No speech detected. Try again.")
                        continue
                    
                    print(f"🎤 You said: {user_input}")
                
                # Get AI response
                print("🤔 AI is thinking...")
                ai_response = self.get_ai_response(user_input)
                print(f"🤖 AI: {ai_response}")
                
                # Generate neural speech
                self.text_to_speech_coqui(ai_response, current_speaker)
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")

    def run_continuous_mode(self):
        """Run continuous listening mode."""
        print("\n🚀 Starting continuous neural voice chat!")
        print("Speak naturally. The system will detect when you're done speaking.")
        print("Press Ctrl+C to stop.")
        
        self.calibrate_microphone()
        
        try:
            while True:
                user_input = self.listen_for_speech()
                
                if user_input:
                    print(f"🎤 You: {user_input}")
                    
                    # Get and speak AI response
                    ai_response = self.get_ai_response(user_input)
                    print(f"🤖 AI: {ai_response}")
                    self.text_to_speech_coqui(ai_response)
                
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")

    def benchmark_tts(self, test_text: str = "This is a test of the neural text to speech system."):
        """Benchmark TTS generation speed."""
        print(f"\n⏱️ Benchmarking TTS with text: '{test_text}'")
        
        start_time = time.time()
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = temp_file.name
        
        try:
            self.current_model.tts_to_file(text=test_text, file_path=temp_path)
            generation_time = time.time() - start_time
            
            # Get audio duration
            audio = AudioSegment.from_wav(temp_path)
            audio_duration = len(audio) / 1000.0  # Convert to seconds
            
            realtime_factor = audio_duration / generation_time
            
            print(f"📊 Benchmark Results:")
            print(f"  Generation time: {generation_time:.2f}s")
            print(f"  Audio duration: {audio_duration:.2f}s")
            print(f"  Real-time factor: {realtime_factor:.2f}x")
            print(f"  {'🚀 Faster than real-time!' if realtime_factor > 1 else '🐌 Slower than real-time'}")
            
            os.unlink(temp_path)
            
        except Exception as e:
            print(f"❌ Benchmark failed: {e}")

    def __del__(self):
        """Cleanup resources."""
        if hasattr(self, 'audio'):
            self.audio.terminate()


def main():
    """Main function to run the voice chat application."""
    # Load API key from environment
    api_key = os.getenv('OPENAI_API_KEY')
    
    if not api_key:
        print("❌ Please set OPENAI_API_KEY environment variable")
        print("Example: export OPENAI_API_KEY='your-api-key-here'")
        return
    
    # Initialize voice chat
    print("🚀 Initializing Coqui TTS Voice Chat...")
    voice_chat = CoquiVoiceChat(api_key)
    
    # Choose mode
    print("\nSelect mode:")
    print("1. Interactive mode (press ENTER for voice, type for text)")
    print("2. Continuous voice mode (always listening)")
    print("3. Benchmark TTS performance")
    
    try:
        choice = input("Enter choice (1, 2, or 3): ").strip()
        
        if choice == "1":
            voice_chat.run_interactive_mode()
        elif choice == "2":
            voice_chat.run_continuous_mode()
        elif choice == "3":
            voice_chat.benchmark_tts()
            voice_chat.run_interactive_mode()
        else:
            print("Invalid choice. Starting interactive mode...")
            voice_chat.run_interactive_mode()
            
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")


if __name__ == "__main__":
    main()
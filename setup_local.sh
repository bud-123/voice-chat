#!/bin/bash
# Local Testing Setup for Coqui TTS Voice Chat

echo "🚀 Setting up Coqui TTS Voice Chat for local testing..."

# Check if OpenAI API key is set
if [ -z "$OPENAI_API_KEY" ]; then
    echo "❌ Please set OPENAI_API_KEY environment variable first:"
    echo "   export OPENAI_API_KEY='your-api-key-here'"
    echo ""
    echo "Or add it to your ~/.bashrc or ~/.zshrc:"
    echo "   echo 'export OPENAI_API_KEY=\"your-api-key-here\"' >> ~/.bashrc"
    exit 1
fi

echo "✅ OpenAI API key found"

# Detect operating system
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    OS="linux"
elif [[ "$OSTYPE" == "darwin"* ]]; then
    OS="macos"
elif [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
    OS="windows"
else
    echo "⚠️ Unknown OS: $OSTYPE"
    OS="unknown"
fi

echo "🖥️ Detected OS: $OS"

# Install system dependencies
echo "📦 Installing system dependencies..."

if [ "$OS" = "linux" ]; then
    # Ubuntu/Debian
    if command -v apt-get &> /dev/null; then
        echo "Using apt-get (Ubuntu/Debian)..."
        sudo apt-get update
        sudo apt-get install -y \
            python3-pip \
            python3-venv \
            portaudio19-dev \
            python3-pyaudio \
            ffmpeg \
            libsndfile1 \
            build-essential \
            espeak \
            espeak-data
    # Fedora/CentOS/RHEL
    elif command -v dnf &> /dev/null; then
        echo "Using dnf (Fedora/CentOS)..."
        sudo dnf install -y \
            python3-pip \
            python3-virtualenv \
            portaudio-devel \
            python3-pyaudio \
            ffmpeg \
            libsndfile \
            gcc \
            gcc-c++ \
            espeak \
            espeak-devel
    else
        echo "❌ Package manager not found. Please install dependencies manually."
        exit 1
    fi

elif [ "$OS" = "macos" ]; then
    # macOS with Homebrew
    if command -v brew &> /dev/null; then
        echo "Using Homebrew (macOS)..."
        brew install portaudio ffmpeg libsndfile espeak
    else
        echo "❌ Homebrew not found. Please install from https://brew.sh/"
        exit 1
    fi

elif [ "$OS" = "windows" ]; then
    echo "⚠️ Windows detected. Please ensure you have:"
    echo "   - Python 3.8+ installed"
    echo "   - Visual Studio Build Tools"
    echo "   - Windows SDK"
    echo "   - Run this script in Git Bash or WSL"
fi

# Check Python version
python_version=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "🐍 Python version: $python_version"

if [[ $(echo "$python_version >= 3.8" | bc -l) -eq 0 ]]; then
    echo "❌ Python 3.8+ required. Current version: $python_version"
    exit 1
fi

# Create virtual environment
echo "🔧 Creating virtual environment..."
python3 -m venv venv-coqui-local

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source venv-coqui-local/bin/activate

# Upgrade pip
echo "⬆️ Upgrading pip..."
pip install --upgrade pip

# Detect GPU
echo "🔍 Checking for GPU..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi > /dev/null 2>&1
    if [ $? -eq 0 ]; then
        echo "🚀 NVIDIA GPU detected!"
        GPU_AVAILABLE=true
    else
        echo "💻 NVIDIA drivers not working, using CPU"
        GPU_AVAILABLE=false
    fi
else
    echo "💻 No NVIDIA GPU detected, using CPU"
    GPU_AVAILABLE=false
fi

# Install PyTorch
echo "🧠 Installing PyTorch..."
if [ "$GPU_AVAILABLE" = true ]; then
    echo "📥 Installing GPU version..."
    pip install torch==2.0.1+cu118 torchaudio==2.0.2+cu118 --index-url https://download.pytorch.org/whl/cu118
else
    echo "📥 Installing CPU version..."
    pip install torch torchaudio
fi

# Install other dependencies
echo "📦 Installing Python packages..."
pip install \
    openai \
    pyaudio \
    speechrecognition \
    pydub \
    TTS \
    requests \
    python-dotenv \
    librosa \
    scipy \
    numpy

# Test installations
echo "🧪 Testing installations..."

# Test PyTorch
python3 -c "
import torch
print(f'✅ PyTorch {torch.__version__}')
print(f'✅ CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'✅ GPU: {torch.cuda.get_device_name()}')
"

# Test audio
python3 -c "
try:
    import pyaudio
    print('✅ PyAudio working')
except Exception as e:
    print(f'❌ PyAudio error: {e}')

try:
    import speech_recognition as sr
    print('✅ SpeechRecognition working')
except Exception as e:
    print(f'❌ SpeechRecognition error: {e}')

try:
    from pydub import AudioSegment
    print('✅ pydub working')
except Exception as e:
    print(f'❌ pydub error: {e}')
"

# Pre-download TTS model (this takes time!)
echo "📥 Pre-downloading TTS model (this may take 5-10 minutes)..."
echo "⏳ Downloading neural TTS model (~500MB)..."

python3 -c "
try:
    from TTS.api import TTS
    print('📥 Downloading TTS model...')
    tts = TTS(model_name='tts_models/en/ljspeech/glow-tts')
    print('✅ TTS model ready!')
    
    # Quick test
    print('🧪 Testing TTS generation...')
    import tempfile
    import os
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        temp_path = f.name
    
    tts.tts_to_file(text='Hello, this is a test of Coqui TTS.', file_path=temp_path)
    print('✅ TTS generation successful!')
    os.unlink(temp_path)
    
except Exception as e:
    print(f'❌ TTS setup failed: {e}')
    import traceback
    traceback.print_exc()
"

# Create .env file
echo "📝 Creating .env file..."
cat > .env << EOF
OPENAI_API_KEY=$OPENAI_API_KEY
EOF

echo ""
echo "🎉 Setup complete!"
echo ""
echo "🚀 To run the voice chat:"
echo "   1. Activate the environment: source venv-coqui-local/bin/activate"
echo "   2. Run the application: python voice_chat.py"
echo ""
echo "💡 Or use the quick start script: ./run_local.sh"

# Create quick run script
cat > run_local.sh << 'EOF'
#!/bin/bash
echo "🎤 Starting Coqui TTS Voice Chat..."
source venv-coqui-local/bin/activate
python voice_chat.py
EOF

chmod +x run_local.sh

echo "✅ Quick run script created: ./run_local.sh"
echo ""
echo "🔊 Make sure your microphone and speakers are working!"
echo "🎧 Test audio: aplay /usr/share/sounds/alsa/Front_Left.wav (Linux)"
echo "🎤 Test microphone: arecord -d 3 test.wav && aplay test.wav (Linux)"
# Voice Chat Application

This is a lightweight and interactive voice chat application built using OpenAI's chat API for intelligent responses and Coqui TTS (Text-to-Speech) for realistic voice synthesis. The application allows for natural spoken conversations with an AI assistant, offering various modes and customizable TTS models. 

It is a precursor test application for an OpenAI GPT-OSS Hackathon submission.

## Setup

To set up the application for local testing, follow these steps:

1.  **Set OpenAI API Key**: Ensure you have your OpenAI API key set as an environment variable:
    ```bash
    export OPENAI_API_KEY='your-api-key-here'
    ```
    Alternatively, you can add it to your `~/.bashrc` or `~/.zshrc` file.

2.  **Run Setup Script**: Execute the `setup_local.sh` script to install system dependencies, create a Python virtual environment, install Python packages (including PyTorch for CPU or GPU), and pre-download the default Coqui TTS model.

    ```bash
    ./setup_local.sh
    ```
    This script will detect your operating system (Linux, macOS) and install necessary packages like `portaudio`, `ffmpeg`, `libsndfile`, and `espeak`. It will also check for NVIDIA GPU availability to install the appropriate PyTorch version. The initial TTS model download can take 5-10 minutes.

## Quick Start for Development

After running the initial setup script (`./setup_local.sh`), you can quickly get started with development by:

1.  **Ensuring your OpenAI API key is set** (as described in Setup Step 1).
2.  **Activating the virtual environment and running the application**:
    ```bash
    source venv-coqui-local/bin/activate
    python voice_chat.py
    ```
    This will start the interactive voice chat, allowing you to begin development immediately.

## Usage

After completing the setup, you can run the voice chat application in several modes:

1.  **Activate Virtual Environment**:
    ```bash
    source venv-coqui-local/bin/activate
    ```

2.  **Run the Application**:
    ```bash
    python voice_chat.py
    ```
    You will then be prompted to select a mode:

    *   **Interactive mode (1)**: Press ENTER to start voice input, or type text for a text-only conversation.
        *   Type `quit` or `exit` to end the chat.
        *   Type `models` to list available TTS models.
        *   Type `model <name>` to switch the TTS model (e.g., `model neural`).
        *   Type `speakers` to list available speakers for multi-speaker models.
        *   Type `speaker <N>` to set a specific speaker by index.
    *   **Continuous voice mode (2)**: The application will continuously listen for your speech and respond. Press `Ctrl+C` to stop.
    *   **Benchmark TTS performance (3)**: This mode will run a benchmark on the TTS generation speed and then switch to interactive mode.

    Alternatively, you can use the quick start script:
    ```bash
    ./run_local.sh
    ```

## Features

*   **Interactive Voice Conversation**: Engage in natural language conversations with an AI assistant.
*   **Coqui TTS Integration**: Utilizes Coqui Text-to-Speech for high-quality, neural voice generation.
*   **Multiple TTS Models**: Supports switching between various Coqui TTS models for different voice qualities and speeds (e.g., `tacotron2-DDC` for fast, `glow-tts` for quality, `vits`, `neural`, `xtts_v2`).
*   **Multi-Speaker Support**: For compatible models, select from multiple available speakers.
*   **Speech Recognition**: Converts spoken input to text using Google's speech recognition service.
*   **Conversation History**: Maintains a short conversation history to provide context to the AI.
*   **Microphone Calibration**: Adjusts for ambient noise to improve speech recognition accuracy.
*   **Performance Benchmarking**: Tools to measure TTS generation speed.
*   **Platform Compatibility**: Setup script supports Linux (apt-get, dnf) and macOS (Homebrew).

## Dependencies

The application relies on the following key Python libraries:

*   `openai`: For interacting with the OpenAI Chat API.
*   `pyaudio`, `speech_recognition`, `pydub`: For audio input, speech-to-text, and audio playback.
*   `TTS`: The Coqui TTS library for text-to-speech synthesis.
*   `torch`, `torchaudio`: Core libraries for neural network operations, used by Coqui TTS.
*   `requests`, `python-dotenv`: For web requests and environment variable management.

System-level dependencies include `portaudio`, `ffmpeg`, `libsndfile`, and `espeak`.

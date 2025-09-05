# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview
This is a macOS-specific voice dictation tool that uses OpenAI's Whisper model for real-time speech-to-text transcription. The application listens for a trigger key (right option by default), records audio while the key is held, and automatically transcribes and types the recognized text when released.

## Core Architecture
- **Single-file application**: All functionality is contained in `main.py`
- **Event-driven design**: Uses `pynput` for keyboard event handling and `sounddevice` for audio streaming
- **Threaded processing**: Audio transcription runs in separate threads to avoid blocking the keyboard listener
- **Model management**: Whisper models are downloaded and stored in the `models/` directory

## Key Components
- **Audio Pipeline**: `sounddevice` → numpy arrays → Whisper transcription
- **Keyboard Control**: `pynput.keyboard` for trigger key detection and text input
- **Model Loading**: Whisper models loaded with custom download root (`./models`)

## Configuration
- **Trigger Key**: Configurable via `TRIGGER_KEY` constant (default: right option key)
- **Audio Settings**: 16kHz sample rate, mono channel (Whisper requirements)
- **Model Selection**: Configurable via `MODEL_SIZE` constant (tiny, base, small, medium, large)

## Development Commands
Since this project uses `pyproject.toml` without specified dependencies in the file, you'll need to install dependencies manually:

```bash
# Install required dependencies
pip install numpy pynput sounddevice openai-whisper

# Run the application
python main.py
```

## Platform Requirements
- **macOS only**: The application checks for `platform == "darwin"` and will exit on other systems
- **Audio permissions**: Requires microphone access permissions
- **Accessibility permissions**: May require accessibility permissions for keyboard input simulation

## Model Storage
Whisper models are downloaded to `./models/` directory on first use. The models directory contains different sized models (base.pt, small.pt, medium.pt, large-v3.pt) for various accuracy/speed tradeoffs.
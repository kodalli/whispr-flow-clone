import threading
import numpy as np
import pynput
import sounddevice as sd
import whisper
from sys import platform

# --- Configuration ---
# The key to press to start/stop recording.
# Using right option key as 'fn' is not detectable by pynput on macOS.
# You can change this to another key if you prefer.
# To find other key names, you can run a small script to print them:
# from pynput import keyboard
# def on_press(key): print(f'Key pressed: {key}')
# with keyboard.Listener(on_press=on_press) as listener: listener.join()
TRIGGER_KEY = pynput.keyboard.Key.alt_r

# Audio recording settings
SAMPLE_RATE = 16000  # Whisper requires 16000Hz
CHANNELS = 1

# Whisper model
# "tiny", "base", "small", "medium", "large"
# Larger models are more accurate but slower and require more resources.
# On first run, the model will be downloaded.
MODEL_SIZE = "small"


# --- Global State ---
is_recording = False
audio_data = []
stream = None
model = None


def on_press(key):
    """Callback function for when a key is pressed."""
    global is_recording, stream, audio_data
    if key == TRIGGER_KEY and not is_recording:
        print("Recording started...")
        is_recording = True
        audio_data = []

        def audio_callback(indata, frames, time, status):
            """This is called for each audio block from the microphone."""
            if status:
                print(status)
            if is_recording:
                audio_data.append(indata.copy())

        # Start the audio stream
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            callback=audio_callback,
            dtype="float32",
        )
        stream.start()


def process_audio_and_transcribe():
    """Processes the recorded audio and transcribes it."""
    global audio_data
    if model is None:
        print("Error: Whisper model is not loaded.")
        return

    if not audio_data:
        print("No audio recorded.")
        return

    print("Processing audio...")
    # Concatenate all recorded audio chunks
    audio_np = np.concatenate(audio_data, axis=0)
    audio_data = []  # Clear the recorded data

    # Transcribe the audio
    print(f"Transcribing with '{MODEL_SIZE}' model...")
    result = model.transcribe(audio_np.flatten())

    transcribed_text = result["text"]
    assert isinstance(transcribed_text, str)
    transcribed_text = transcribed_text.strip()
    print(f"Transcription: {transcribed_text}")

    # Type the transcribed text
    if transcribed_text:
        print("Typing text...")
        keyboard_controller = pynput.keyboard.Controller()
        # Add a small space to detatch from the previous word if needed.
        keyboard_controller.type(" " + transcribed_text)
        print("Done.")


def on_release(key):
    """Callback function for when a key is released."""
    global is_recording, stream
    if key == TRIGGER_KEY and is_recording:
        print("Recording stopped.")
        is_recording = False

        # Stop and close the audio stream
        if stream:
            stream.stop()
            stream.close()
            stream = None

        # Run transcription in a separate thread to avoid blocking
        # the keyboard listener.
        threading.Thread(target=process_audio_and_transcribe).start()


def main():
    """Main function to set up and run the listener."""
    global model
    if platform != "darwin":
        print("This script is designed for macOS.")
        return

    print("Loading Whisper model...")
    # Using 'model_root' to ensure the model is stored in a predictable location.
    model = whisper.load_model(MODEL_SIZE, download_root="./models")
    print(f"Whisper model '{MODEL_SIZE}' loaded.")
    print(f"\nHold the RIGHT OPTION (⌥) key to start dictation.")
    print("Release it to transcribe and paste.")
    print("Press Ctrl+C in the terminal to exit.\n")

    # Set up the keyboard listener
    with pynput.keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        listener.join()


if __name__ == "__main__":
    main()

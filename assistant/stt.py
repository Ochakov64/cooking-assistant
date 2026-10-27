"""Speech-to-text with NVIDIA Parakeet TDT 0.6B v2 through sherpa-onnx (CPU)."""
import glob
import wave

import numpy as np
import sherpa_onnx


def load(model_dir, threads=4):
    """model_dir holds encoder/decoder/joiner .onnx files (int8 or fp16) plus tokens.txt."""
    part = lambda name: glob.glob(f"{model_dir}/{name}*.onnx")[0]
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=part("encoder"), decoder=part("decoder"), joiner=part("joiner"),
        tokens=f"{model_dir}/tokens.txt", num_threads=threads, model_type="nemo_transducer")


def read_wav(path):
    """Returns (sample_rate, float32 samples in [-1, 1]) for a 16-bit mono WAV."""
    with wave.open(path) as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"{path}: expected 16-bit mono WAV")
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        return w.getframerate(), pcm.astype(np.float32) / 32768


def transcribe(recognizer, sample_rate, samples):
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, samples)
    recognizer.decode_stream(stream)
    return stream.result.text.strip()

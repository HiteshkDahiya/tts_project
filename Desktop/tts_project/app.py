import os
import sys
import json
import torch
import librosa
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import soundfile as sf
import io
import base64
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

from styletts2_integration import StyleTTS2Inference
from knowledge_base import PDFKnowledgeBase, PDFRAGKnowledgeBaseSync

# -------------------------------------------------
# Setup
# -------------------------------------------------
sys.path.insert(0, os.path.abspath("StyleTTS2"))
load_dotenv()

app = Flask(__name__)
CORS(app)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

VOICE_AUDIO_DIR = Path("voices")
VOICE_AUDIO_DIR.mkdir(exist_ok=True)

VOICE_REGISTRY_PATH = Path("voice.json")

def load_audio_safely(path):
    """
    Load audio robustly and force PCM float32
    """
    path_str = str(path)
    
    # First try soundfile (fastest for WAV)
    try:
        audio, sr = sf.read(path_str, always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio.astype(np.float32)
        return audio, sr
    except Exception as e:
        print(f"Soundfile failed, trying librosa: {e}")
    
    # Then try librosa with explicit backend
    try:
        # Try with audioread backend explicitly
        audio, sr = librosa.load(path_str, sr=None, mono=True)
        audio = audio.astype(np.float32)
        return audio, sr
    except Exception as e:
        print(f"Librosa failed: {e}")
    
    raise RuntimeError(f"Failed to load audio file: {path_str}")

def analyze_reference_audio_improved(path):
    """
    Better feature extraction for StyleTTS2 with FIXED pitch detection
    """
    y, sr = load_audio_safely(path)
    
    # Trim silence for better analysis
    y_trimmed, _ = librosa.effects.trim(y, top_db=20)
    
    if len(y_trimmed) == 0:
        y_trimmed = y  # Use original if trimming removed everything
    
    # 1. PITCH ANALYSIS - FIXED!
    try:
        # Use pyin for better pitch detection
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y_trimmed,
            fmin=librosa.note_to_hz('C2'),  # ~65 Hz
            fmax=librosa.note_to_hz('C7'),  # ~2093 Hz
            sr=sr,
            frame_length=2048
        )
        
        # Get only voiced frames
        if voiced_flag.any():
            valid_f0 = f0[voiced_flag]
            valid_f0 = valid_f0[~np.isnan(valid_f0)]
            
            if len(valid_f0) > 0:
                pitch_mean = np.mean(valid_f0)
                print(f"✓ Pitch detected: {pitch_mean:.1f} Hz (from {len(valid_f0)} frames)")
            else:
                pitch_mean = 150.0
                print(f"⚠ No valid pitch frames, using default: {pitch_mean} Hz")
        else:
            pitch_mean = 150.0
            print(f"⚠ No voiced frames detected, using default: {pitch_mean} Hz")
            
    except Exception as e:
        print(f"⚠ Pitch detection error: {e}")
        pitch_mean = 150.0  # Default if pitch detection fails
    
    # 2. SPEECH RATE (more accurate)
    intervals = librosa.effects.split(y_trimmed, top_db=25)
    speech_rate = len(intervals) / (len(y_trimmed) / sr) if len(intervals) > 0 else 3.0
    
    # 3. ENERGY/LOUDNESS
    rms = librosa.feature.rms(y=y_trimmed)[0]
    energy_mean = np.mean(rms) if len(rms) > 0 else 0.05
    
    # 4. VOICE QUALITY (spectral features)
    try:
        spectral_centroid = librosa.feature.spectral_centroid(y=y_trimmed, sr=sr)[0]
        brightness = np.mean(spectral_centroid) / 1000  # Normalize
    except:
        brightness = 2.0
    
    # 5. DURATION
    duration = len(y) / sr
    
    # Debug print
    print(f"\n=== AUDIO ANALYSIS ===")
    print(f"Duration: {duration:.2f}s")
    print(f"Pitch: {pitch_mean:.1f} Hz")
    print(f"Speech rate: {speech_rate:.1f} syllables/s")
    print(f"Energy: {energy_mean:.3f}")
    print(f"=====================\n")
    
    return {
        "pitch": float(pitch_mean),
        "speech_rate": float(speech_rate),
        "energy": float(energy_mean),
        "brightness": float(brightness),
        "duration": float(duration),
        "sample_rate": int(sr)
    }

def map_features_to_style_improved(features):
    """
    FIXED mapping for voice cloning
    """
    pitch = features["pitch"]
    energy = features["energy"]
    
    print(f"\n📊 STYLE PARAMETER MAPPING")
    print(f"Detected pitch: {pitch} Hz")
    print(f"Detected energy: {energy}")
    
    # FIX for pitch detection issues
    if pitch > 300:  # Unrealistically high pitch (detection error)
        print(f"⚠ Pitch detection likely wrong ({pitch} Hz > 300 Hz)")
        print(f"  Using default pitch of 150 Hz")
        pitch = 150.0
    
    # Voice cloning parameters
    # For true cloning, we need VERY LOW alpha
    alpha = 0.08  # 92% reference voice, 8% AI
    
    # Beta based on corrected pitch
    if pitch > 200:
        beta = 0.9  # Slightly lower pitch
    elif pitch > 150:
        beta = 0.95
    elif pitch < 100:
        beta = 1.1  # Slightly higher pitch
    else:
        beta = 1.0
    
    # Clamp
    alpha = np.clip(alpha, 0.05, 0.15)  # Critical range for cloning
    beta = np.clip(beta, 0.8, 1.2)
    
    print(f"✅ Final parameters:")
    print(f"   Alpha: {alpha:.3f} ({(1-alpha)*100:.0f}% reference voice)")
    print(f"   Beta: {beta:.3f}")
    print(f"   Note: Lower alpha = more reference voice characteristics")
    
    return {
        "alpha": float(alpha),
        "beta": float(beta),
        "diffusion_steps": 10,
        "embedding_scale": 1.0,
    }


# -------------------------------------------------
# Voice registry helpers
# -------------------------------------------------
def load_voice_registry():
    if not VOICE_REGISTRY_PATH.exists():
        raise RuntimeError("voice.json not found")
    return json.loads(VOICE_REGISTRY_PATH.read_text())

def save_voice_registry(registry):
    VOICE_REGISTRY_PATH.write_text(json.dumps(registry, indent=2))

def next_speaker_id(registry):
    return max(map(int, registry.keys()), default=0) + 1

# -------------------------------------------------
# Hybrid TTS Model (SIMPLIFIED - NO SPEECHBRAIN)
# -------------------------------------------------
class HybridTTSModel:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.sample_rate = 24000
        self.model_loaded = False

        try:
            self.styletts = StyleTTS2Inference(
                model_path="models/epoch_2nd_00100.pth",
                config_path="models/config.yml",
                device=self.device
            )
            self.sample_rate = self.styletts.sample_rate
            self.model_loaded = True
            print("✓ StyleTTS2 loaded")
        except Exception as e:
            self.styletts = None
            print(f"⚠ StyleTTS2 load failed: {e}")

    def synthesize_with_reference(
        self,
        text,
        reference_audio_path,
        alpha=0.1,
        beta=1.0,
        diffusion_steps=7,
        embedding_scale=1.0,
    ):
        """
        Synthesize using reference audio for cloning
        """
        if not self.styletts:
            raise RuntimeError("StyleTTS2 not loaded")
        
        # Load reference audio with proper resampling
        ref_audio, ref_sr = load_audio_safely(reference_audio_path)
        
        # Ensure audio is mono
        if ref_audio.ndim > 1:
            ref_audio = ref_audio.mean(axis=1)
        
        # Resample to StyleTTS2 sample rate
        if ref_sr != self.sample_rate:
            import librosa
            ref_audio = librosa.resample(
                ref_audio, 
                orig_sr=ref_sr, 
                target_sr=self.sample_rate
            )
        
        # Normalize audio
        max_val = np.max(np.abs(ref_audio))
        if max_val > 0:
            ref_audio = ref_audio / max_val
        
        # Try the reference-based method
        if hasattr(self.styletts, 'synthesize_with_reference'):
            try:
                return self.styletts.synthesize_with_reference(
                    text=text,
                    reference_audio=ref_audio,
                    alpha=alpha,
                    beta=beta,
                    diffusion_steps=diffusion_steps,
                    embedding_scale=embedding_scale
                )
            except Exception as e:
                print(f"Reference synthesis failed: {e}")
                # Fallback to regular synthesis
                print("Falling back to regular synthesis...")
                return self.styletts.synthesize(
                    text=text,
                    alpha=alpha,
                    beta=beta,
                    diffusion_steps=diffusion_steps,
                    embedding_scale=embedding_scale
                )
        else:
            # Fallback to regular synthesis
            print("Using regular synthesis")
            return self.styletts.synthesize(
                text=text,
                alpha=alpha,
                beta=beta,
                diffusion_steps=diffusion_steps,
                embedding_scale=embedding_scale
            )

    def synthesize(
        self,
        text,
        language="en",
        speaker_id=0,
        alpha=None,
        beta=None,
        diffusion_steps=None,
        embedding_scale=None,
    ):
        registry = load_voice_registry()
        speaker = registry.get(str(speaker_id))

        if not speaker:
            speaker = registry["0"]
        
        if alpha is None:
            print(f"speaker_id :{speaker_id}")
        else:
            print(">>>parameters are selected manually")

        # Resolve parameters
        alpha = alpha if alpha is not None else speaker.get("alpha")
        beta = beta if beta is not None else speaker.get("beta")
        diffusion_steps = diffusion_steps if diffusion_steps is not None else speaker.get("diffusion_steps")
        embedding_scale = embedding_scale if embedding_scale is not None else speaker.get("embedding_scale")
        
        print(f"alpha: {alpha}")
        print(f"beta: {beta}")
        print(f"diffusion_steps: {diffusion_steps}")
        print(f"embedding_scale: {embedding_scale}")
        return self.styletts.synthesize(
            text=text,
            alpha=alpha,
            beta=beta,
            diffusion_steps=diffusion_steps,
            embedding_scale=embedding_scale
        )

# -------------------------------------------------
# Init
# -------------------------------------------------
tts_model = HybridTTSModel()

try:
    kb = PDFRAGKnowledgeBaseSync(PDFKnowledgeBase())
    print("✓ Knowledge base ready")
except Exception:
    kb = None
    print("⚠ Knowledge base not available")

# -------------------------------------------------
# Routes
# -------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/synthesize", methods=["POST"])
def synthesize():
    data = request.json
    text = data["text"]
    speaker_id = data.get("speaker_id", 0)

    registry = load_voice_registry()
    speaker = registry.get(str(speaker_id))

    if not speaker:
        return jsonify({"success": False, "error": "Speaker not found"}), 400

    # Check if this is a cloned voice with reference audio
    reference_audio_path = speaker.get("reference_audio")
    
    try:
        if reference_audio_path and Path(reference_audio_path).exists():
            # Use reference audio for cloned voices
            audio, sr = tts_model.synthesize_with_reference(
                text=text,
                reference_audio_path=reference_audio_path,
                alpha=data.get("alpha", speaker.get("alpha", 0.1)),
                beta=data.get("beta", speaker.get("beta", 1.0)),
                diffusion_steps=data.get("diffusion_steps", speaker.get("diffusion_steps", 7)),
                embedding_scale=data.get("embedding_scale", speaker.get("embedding_scale", 1.0)),
            )
        else:
            # Use regular synthesis for preset voices
            audio, sr = tts_model.synthesize(
                text=text,
                language=data.get("language", "en"),
                speaker_id=speaker_id,
                alpha=data.get("alpha"),
                beta=data.get("beta"),
                diffusion_steps=data.get("diffusion_steps"),
                embedding_scale=data.get("embedding_scale"),
            )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

    filename = f"tts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
    sf.write(OUTPUT_DIR / filename, audio, sr)

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    buf.seek(0)

    return jsonify({
        "success": True,
        "audio": base64.b64encode(buf.read()).decode(),
        "filename": filename,
        "sample_rate": sr,
        "duration": len(audio) / sr,
        "used_reference": reference_audio_path is not None
    })

    
@app.route("/api/clone", methods=["POST"])
def clone_voice():
    # Get parameters from request
    text = request.form.get("text")
    ref_file = request.files.get("reference_audio")
    alpha = request.form.get("alpha")
    beta = request.form.get("beta")
    
    # Validate required parameters
    if not text or not ref_file:
        return jsonify({"success": False, "error": "Missing text or audio file"}), 400
    
    # Validate and parse alpha/beta parameters
    try:
        alpha = float(alpha) if alpha else 0.3  # Default from your UI
        beta = float(beta) if beta else 0.7     # Default from your UI
        
        # Validate parameter ranges (0.0 to 1.0 typically)
        if not (0.0 <= alpha <= 1.0) or not (0.0 <= beta <= 1.0):
            return jsonify({
                "success": False, 
                "error": "Alpha and Beta must be between 0.0 and 1.0"
            }), 400
    except ValueError:
        return jsonify({
            "success": False, 
            "error": "Alpha and Beta must be numeric values"
        }), 400
    
    # Generate unique speaker ID
    registry = load_voice_registry()
    speaker_id = next_speaker_id(registry)
    
    # Create voice directory
    voice_dir = VOICE_AUDIO_DIR / f"voice_{speaker_id}"
    voice_dir.mkdir(exist_ok=True)
    
    # Save reference audio
    original_path = voice_dir / "reference.wav"
    ref_file.save(original_path)
    
    print(f"Processing voice cloning with alpha={alpha}, beta={beta}")
    
    # Analyze reference audio for metadata (optional)
    try:
        y, sr = load_audio_safely(original_path)
        audio_duration = len(y) / sr
        
        # Validate audio duration
        if audio_duration < 3.0:
            return jsonify({
                "success": False,
                "error": f"Audio too short ({audio_duration:.1f}s). Minimum 3 seconds recommended."
            }), 400
            
        if audio_duration > 15.0:
            # Trim to first 15 seconds
            y = y[:int(15.0 * sr)]
            trimmed_path = voice_dir / "reference_trimmed.wav"
            sf.write(trimmed_path, y, sr)
            original_path = trimmed_path
        
        # Analyze audio features (optional, for registry)
        features = analyze_reference_audio_improved(original_path)
        
    except Exception as e:
        print(f"Audio analysis warning: {str(e)}")
        features = {}  # Continue without features if analysis fails
    
    # Register voice with user-provided alpha/beta
    registry[str(speaker_id)] = {
        "name": f"Cloned Voice {speaker_id}",
        "alpha": alpha,  # Use user-provided alpha
        "beta": beta,    # Use user-provided beta
        "diffusion_steps": 10,  # Default or calculated from features
        "embedding_scale": 1.0,  # Default
        "reference_audio": str(original_path),
        "reference_duration": audio_duration if 'audio_duration' in locals() else 0,
        "pitch": features.get("pitch", 0) if features else 0,
        "speech_rate": features.get("speech_rate", 0) if features else 0,
        "created_at": datetime.now().isoformat(),
    }
    # save_voice_registry(registry)
    
    # Debug output
    print(f"\n=== VOICE CLONING DEBUG ===")
    print(f"Text: {text[:50]}...")
    print(f"Audio duration: {audio_duration:.2f}s" if 'audio_duration' in locals() else "Audio duration: N/A")
    print(f"User alpha: {alpha}")
    print(f"User beta: {beta}")
    print(f"=========================\n")
    
    # Generate voice using reference audio and user parameters
    # Try to fix the synthesis method
    try:
        # Check if we can use reference audio
        if hasattr(tts_model.styletts, 'synthesize_with_reference'):
            audio, sr = tts_model.synthesize_with_reference(
                text=text,
                reference_audio_path=original_path,
                alpha=alpha,
                beta=beta,
            )
        else:
            # Fallback to regular synthesis
            print("⚠ Reference audio synthesis not available, using regular synthesis")
            audio, sr = tts_model.synthesize(
                text=text,
                alpha=alpha,
                beta=beta,
            )
    except Exception as e:
        print(f"Failed to generate audio: {str(e)}", flush=True)
        return jsonify({"success": False, "error": f"Failed to generate audio: {str(e)}"}), 500
    
    # Save output file
    filename = f"cloned_{speaker_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
    sf.write(OUTPUT_DIR / filename, audio, sr)
    
    # Prepare audio response
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    buf.seek(0)
    
    return jsonify({
        "success": True,
        "audio": base64.b64encode(buf.read()).decode(),
        "filename": filename,
        "speaker_id": speaker_id,
        "parameters": {
            "alpha": alpha,
            "beta": beta,
            "diffusion_steps": registry[str(speaker_id)]["diffusion_steps"],
            "embedding_scale": registry[str(speaker_id)]["embedding_scale"],
        },
        "reference_duration": registry[str(speaker_id)]["reference_duration"],
        "note": f"Voice cloned using reference audio. Adjust alpha and beta for finer control."
    })


@app.route("/api/voices")
def get_voices():
    registry = load_voice_registry()
    voices = []
    for k, v in registry.items():
        voice_info = {
            "id": int(k),
            "name": v["name"],
            "description": "Cloned Style" if v.get("reference_duration") else "Preset",
            "type": "cloned" if v.get("reference_duration") else "preset"
        }
        
        # Add extra info for cloned voices
        if v.get("reference_duration"):
            voice_info["duration"] = v.get("reference_duration")
            voice_info["pitch"] = v.get("pitch")
            voice_info["speech_rate"] = v.get("speech_rate")
            
        voices.append(voice_info)
    
    return jsonify(voices)

@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.json
    question = data.get("question")

    if not question or kb is None:
        return jsonify({"success": False}), 400

    answer = kb.ask_sync(question, language=data.get("language", "en"))

    audio, sr = tts_model.synthesize(
        text=answer,
        language=data.get("language", "en"),
        speaker_id=data.get("speaker_id", 0)
    )

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    buf.seek(0)

    return jsonify({
        "success": True,
        "answer": answer,
        "audio": base64.b64encode(buf.read()).decode()
    })

# -------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
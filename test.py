# test_voice_differences.py
import sys
sys.path.insert(0, ".")

from styletts2_integration import StyleTTS2Inference
import soundfile as sf

tts = StyleTTS2Inference(
    model_path="models/epoch_2nd_00100.pth",
    config_path="models/config.yml",
    device="cpu"
)

# Same text for all to compare
test_text = "I feel absolutely thrilled about this incredible opportunity!"

profiles = [
    ("Natural", {"beta": 0.85, "diffusion_steps": 5, "embedding_scale": 1.0}),
    ("Calm", {"beta": 0.95, "diffusion_steps": 3, "embedding_scale": 0.7}),
    ("Expressive", {"beta": 0.75, "diffusion_steps": 8, "embedding_scale": 1.5}),
    ("Dramatic", {"beta": 1.05, "diffusion_steps": 10, "embedding_scale": 2.0}),
]

print("Testing voice profile differences:\n")

for name, params in profiles:
    print(f"{name}:")
    print(f"  Params: beta={params['beta']}, steps={params['diffusion_steps']}, scale={params['embedding_scale']}")
    
    audio, sr = tts.synthesize(test_text, **params)
    duration = len(audio) / sr
    
    print(f"  Duration: {duration:.2f}s")
    
    sf.write(f"voice_{name.lower()}.wav", audio, sr)
    print(f"  Saved: voice_{name.lower()}.wav\n")
    
print("Listen to all 4 files. They should sound distinctly different!")
print("1. Natural - Balanced, neutral")
print("2. Calm - Gentle, steady")  
print("3. Expressive - Dynamic, emotional")
print("4. Dramatic - Exaggerated, theatrical")
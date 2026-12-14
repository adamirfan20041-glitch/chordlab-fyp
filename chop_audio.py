import os
import librosa
import soundfile as sf
import glob

# --- CONFIGURATION ---
OUTPUT_DIR = "dataset"                             
os.makedirs(OUTPUT_DIR, exist_ok=True)

def chop_all_audio():
    # Find all .wav files in this folder AND any subfolders
    all_wavs = glob.glob('**/*.wav', recursive=True)
    
    # FILTER: ONLY keep files that have "guitar" in their path!
    wav_files = [f for f in all_wavs if 'guitar' in f.lower()]
    
    lab_files = glob.glob('**/*.lab', recursive=True)
    
    if not wav_files:
        print("Error: No guitar .wav files found!")
        return
    if not lab_files:
        print("Error: No .lab file found!")
        return
        
    lab_file = lab_files[0]
    print(f"Using annotation file: {lab_file}")
    
    total_clips = 0
    
    with open(lab_file, 'r') as f:
        lines = f.readlines()
        
    for wav_file in wav_files:
        print(f"\nProcessing {wav_file}... (this might take a few seconds)")
        
        try:
            y, sr = librosa.load(wav_file, sr=22050, mono=True)
        except Exception as e:
            print(f"Could not load {wav_file}. Error: {e}")
            continue
            
        wav_prefix = wav_file.replace("\\", "_").replace("/", "_").replace(".wav", "").replace(" ", "_")
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
                
            start_sec = float(parts[0])
            end_sec = float(parts[1])
            chord_label = parts[2]
            
            start_idx = int(start_sec * sr)
            end_idx = int(end_sec * sr)
            
            if end_idx > len(y):
                break 
            
            clip = y[start_idx:end_idx]
            
            if chord_label.endswith(":maj"):
                root_note = chord_label.replace(":maj", "")
                folder_name = f"{root_note}_major"
            elif chord_label.endswith(":min"):
                root_note = chord_label.replace(":min", "")
                folder_name = f"{root_note}_minor"
            else:
                continue 
                
            chord_folder = os.path.join(OUTPUT_DIR, folder_name)
            os.makedirs(chord_folder, exist_ok=True)
            
            clip_path = os.path.join(chord_folder, f"{wav_prefix}_{folder_name}_{total_clips}.wav")
            sf.write(clip_path, clip, sr)
            
            total_clips += 1
            
    print(f"\nSUCCESS! Chopped and saved {total_clips} basic major/minor GUITAR chords into the '{OUTPUT_DIR}' folder.")

if __name__ == "__main__":
    chop_all_audio()
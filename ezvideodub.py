#!/usr/bin/env python3
"""
AI Voice Dubbing Script with Timestamp Synchronization
Uses Edge-TTS for voice generation and FFmpeg for video processing

Improvements in this version:
- SRT Preprocessing: Automatically fixes common subtitle formatting errors.
- Pitch-Preserving Audio Stretching: Uses FFmpeg for natural-sounding speed adjustments.
- Robust Dependency Checking & Duration Detection.
- Original audio is mixed at 50% volume in the final output.
- Non-speech text in subtitles (e.g., [noise]) is automatically skipped.
- Individual TTS generation errors are handled gracefully without crashing.
"""

import os
import asyncio
import tempfile
import shutil
from pathlib import Path
import edge_tts
import ffmpeg
import pysrt
from pydub import AudioSegment
import subprocess
import re

# ==================== CONFIGURATION ====================
# Input/Output files (configure these)
input = "input.mp4"          # Input video/audio file
subtitles = "subtitles.srt"  # Subtitle file with timestamps (SRT format)
output = "output_dubbed.mp4" # Output video/audio file

# Voice settings (customize as needed)
VOICE = "en-US-AvaNeural"   # Edge-TTS voice (see available voices with: edge-tts --list-voices)
RATE = "+10%"                 # Speech rate adjustment (-50% to +100%)
VOLUME = "+0%"               # Volume adjustment (-50% to +100%)
PITCH = "+0Hz"               # Pitch adjustment (-50Hz to +50Hz)

# Processing settings
SUBTITLE_ENCODING = 'utf-8'  # Subtitle file encoding
TEMP_DIR = "temp_dubbing"    # Temporary directory for processing
# ========================================================

class VideoDubber:
    def __init__(self, input_file, subtitle_file, output_file):
        self.input_file = Path(input_file)
        self.original_subtitle_file = Path(subtitle_file)
        self.subtitle_file = Path(subtitle_file) # This will be updated by the preprocessor
        self.output_file = Path(output_file)
        self.temp_dir = Path(TEMP_DIR)
        self.audio_segments = []

        # Check if input files exist
        if not self.input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        if not self.original_subtitle_file.exists():
            raise FileNotFoundError(f"Subtitle file not found: {subtitle_file}")

        # Create temp directory
        self.temp_dir.mkdir(exist_ok=True)
        print(f"✓ Initialized dubbing process")
        print(f"  Input: {self.input_file}")
        print(f"  Subtitles: {self.original_subtitle_file}")
        print(f"  Output: {self.output_file}")
        print(f"  Voice: {VOICE}")

    def preprocess_srt_file(self):
        """
        Reads the user-provided SRT file, fixes common formatting errors,
        and saves a clean version to the temporary directory.
        """
        print("\n🔬 Preprocessing SRT file to fix common formatting issues...")
        
        fixed_srt_path = self.temp_dir / "subtitles_fixed.srt"
        
        try:
            with open(self.original_subtitle_file, 'r', encoding=SUBTITLE_ENCODING, errors='ignore') as f_in:
                lines = f_in.readlines()

            fixed_lines = []
            for line in lines:
                line = line.strip()
                
                if '-->' in line:
                    line = line.replace('.', ',')
                    
                    parts = line.split('-->')
                    if len(parts) == 2:
                        start_time = parts[0].strip()
                        end_time = parts[1].strip()
                        
                        if start_time.count(':') == 1:
                            start_time = "00:" + start_time
                        if end_time.count(':') == 1:
                            end_time = "00:" + end_time
                            
                        line = f"{start_time} --> {end_time}"
                
                fixed_lines.append(line)

            with open(fixed_srt_path, 'w', encoding=SUBTITLE_ENCODING) as f_out:
                f_out.write('\n'.join(fixed_lines))

            print(f"✓ SRT file preprocessed successfully. Using temporary file: {fixed_srt_path}")
            return fixed_srt_path
            
        except Exception as e:
            print(f"❌ Error during SRT preprocessing: {e}")
            raise

    def parse_subtitles(self):
        """Parse SRT subtitle file"""
        print("\n📝 Parsing subtitles...")
        try:
            subs = pysrt.open(str(self.subtitle_file), encoding=SUBTITLE_ENCODING)
            print(f"  Found {len(subs)} subtitle entries")
            return subs
        except Exception as e:
            print(f"❌ Error parsing subtitles: {e}")
            raise

    async def generate_tts(self, text, output_path):
        """Generate TTS audio for a text segment"""
        communicate = edge_tts.Communicate(
            text,
            VOICE,
            rate=RATE,
            volume=VOLUME,
            pitch=PITCH
        )
        await communicate.save(str(output_path))

    async def process_subtitles(self, subtitles):
        """Generate TTS for all subtitle segments"""
        print("\n🎙️ Generating voice dubbing...")
        
        # <<< CHANGE: Create a dictionary to map each task to its segment data.
        # This allows us to retrieve segment info (like index and text) in the error message.
        task_to_segment = {}
        
        for i, sub in enumerate(subtitles, 1):
            clean_text = re.sub(r'\[.*?\]', '', sub.text).strip()
            
            if not clean_text:
                print(f"  ⏭️ Skipping segment {i} (no speakable text).")
                continue

            audio_path = self.temp_dir / f"segment_{i:04d}.mp3"
            
            segment_data = {
                'index': i,
                'start_ms': sub.start.ordinal,
                'end_ms': sub.end.ordinal,
                'text': clean_text,
                'audio_path': audio_path
            }
            
            task = asyncio.create_task(self.generate_tts(clean_text, audio_path))
            task_to_segment[task] = segment_data

        # <<< CHANGE: Process tasks as they complete and handle failures individually.
        successful_segments = []
        total_tasks = len(task_to_segment)
        
        for i, task in enumerate(asyncio.as_completed(task_to_segment), 1):
            segment = task_to_segment[task]
            try:
                await task  # This will raise an exception if the task failed
                successful_segments.append(segment)
                print(f"  ✓ Generated segment {i}/{total_tasks} (Index: {segment['index']})...")
            except Exception as e:
                # If a task fails, print a detailed error and continue with the others.
                print(f"  ❌ FAILED to generate segment {i}/{total_tasks} (Index: {segment['index']}).")
                print(f"    Text: '{segment['text']}'")
                print(f"    Error: {e}")
        
        # Sort successful segments by index to ensure correct order for the next step.
        self.audio_segments = sorted(successful_segments, key=lambda s: s['index'])
        print(f"\n✓ Successfully generated {len(self.audio_segments)} out of {total_tasks} possible audio segments.")


    def create_synchronized_audio(self):
        """
        Combine all audio segments with proper timing, using FFmpeg for pitch-preserving speed adjustment.
        """
        print("\n🔧 Synchronizing audio segments...")

        MAX_SPEED_RATIO = 1.8 

        try:
            probe = ffmpeg.probe(str(self.input_file))
            video_duration = float(probe['format']['duration']) * 1000
        except Exception as e:
            print(f"❌ Error probing video duration: {e}")
            raise

        combined = AudioSegment.silent(duration=int(video_duration))
        
        for segment in self.audio_segments:
            try:
                # Check if the audio file was actually created before processing
                if not segment['audio_path'].exists():
                    print(f"  ⏭️ Skipping segment {segment['index']} as its audio file is missing (likely failed generation).")
                    continue
                    
                expected_duration = segment['end_ms'] - segment['start_ms']
                if expected_duration <= 0:
                    print(f"  ⏭️ Skipping segment {segment['index']} due to zero/negative duration.")
                    continue

                audio_probe = ffmpeg.probe(str(segment['audio_path']))
                actual_duration = float(audio_probe['format']['duration']) * 1000

                processed_audio_path = segment['audio_path']

                if actual_duration > expected_duration:
                    speed_ratio = actual_duration / expected_duration
                    
                    if speed_ratio > MAX_SPEED_RATIO:
                        print(f"  ⚠️ Warning: Segment {segment['index']} is too long for its time slot.")
                        print(f"     Required speed: {speed_ratio:.2f}x. Capping at {MAX_SPEED_RATIO}x. Audio will be trimmed.")
                        speed_ratio = MAX_SPEED_RATIO
                    
                    print(f"  ⏱️ Speeding up segment {segment['index']} by {speed_ratio:.2f}x")
                    
                    processed_audio_path = segment['audio_path'].with_suffix('.wav')

                    (
                        ffmpeg
                        .input(str(segment['audio_path']))
                        .filter('atempo', speed_ratio)
                        .output(str(processed_audio_path))
                        .run(overwrite_output=True, quiet=True)
                    )

                audio = AudioSegment.from_file(str(processed_audio_path))

                if len(audio) > expected_duration:
                    audio = audio[:expected_duration]

                combined = combined.overlay(audio, position=segment['start_ms'])
                print(f"  Synchronized segment {segment['index']}: {segment['start_ms']/1000:.1f}s - {segment['end_ms']/1000:.1f}s")
                
            except Exception as e:
                print(f"  ❌ Error processing segment {segment['index']}: {e}")
        
        combined_path = self.temp_dir / "dubbed_audio.wav"
        combined.export(str(combined_path), format="wav")
        print(f"✓ Created synchronized audio track")
        return combined_path

    def merge_with_video(self, audio_path):
        """Merge dubbed audio with video, keeping original audio at 50% volume."""
        print("\n🎬 Merging audio with video...")

        try:
            probe = ffmpeg.probe(str(self.input_file))
            has_video = any(stream['codec_type'] == 'video' for stream in probe['streams'])
            has_audio = any(stream['codec_type'] == 'audio' for stream in probe['streams'])

            input_media = ffmpeg.input(str(self.input_file))
            input_dubbed = ffmpeg.input(str(audio_path))
            
            output_streams = []

            if has_video:
                output_streams.append(input_media['v'])

            if has_audio:
                # Mix original audio at 50% volume with the dubbed audio
                original_audio = input_media.audio.filter('volume', 0.5)
                mixed_audio = ffmpeg.filter([original_audio, input_dubbed.audio], 'amix', inputs=2, duration='first')
                output_streams.append(mixed_audio)
            else:
                # If no original audio, just use the dubbed audio
                output_streams.append(input_dubbed.audio)

            # Define output arguments
            output_args = {
                'acodec': 'aac',
                'audio_bitrate': '192k'
            }
            if has_video:
                output_args['vcodec'] = 'copy'
            
            # Create the output
            output_stream = ffmpeg.output(*output_streams, str(self.output_file), **output_args)
            
            # Run the command
            ffmpeg.run(output_stream, overwrite_output=True, quiet=True)

            print(f"✓ Successfully created dubbed output: {self.output_file}")

        except ffmpeg.Error as e:
            print(f"❌ FFmpeg error: {e.stderr.decode()}")
            raise
        except Exception as e:
            print(f"❌ Error merging video: {e}")
            raise

    def cleanup(self):
        """Remove temporary files"""
        print("\n🧹 Cleaning up temporary files...")
        try:
            shutil.rmtree(self.temp_dir)
            print("✓ Cleanup complete")
        except Exception as e:
            print(f"  ⚠️ Warning: Could not remove temp directory: {e}")

    async def run(self):
        """Main dubbing pipeline"""
        try:
            self.subtitle_file = self.preprocess_srt_file()
            subtitles = self.parse_subtitles()
            await self.process_subtitles(subtitles)
            dubbed_audio = self.create_synchronized_audio()
            self.merge_with_video(dubbed_audio)
            
        except Exception as e:
            print(f"\n❌ A fatal error occurred in the main pipeline: {e}")
        finally:
            self.cleanup()
            print("\n✨ Dubbing process finished.")
            print(f"📁 Output saved to: {self.output_file}")

def check_dependencies():
    """Check if required dependencies are installed"""
    print("🔍 Checking dependencies...")
    
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True, text=True)
        print("  ✓ FFmpeg installed")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("  ❌ FFmpeg not found. Please install FFmpeg and ensure it's in your system's PATH.")
        print("     Windows: Download from https://ffmpeg.org/download.html")
        print("     Mac: `brew install ffmpeg`")
        print("     Linux: `sudo apt install ffmpeg` or similar")
        return False
    
    required_packages = {
        'edge-tts': 'edge_tts',
        'ffmpeg-python': 'ffmpeg',
        'pysrt': 'pysrt',
        'pydub': 'pydub'
    }
    missing_packages = []
    
    for pip_name, import_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"  ✓ {pip_name} installed")
        except ImportError:
            missing_packages.append(pip_name)
            print(f"  ❌ {pip_name} not found")
    
    if missing_packages:
        print(f"\n📦 Install missing packages with:")
        print(f"   pip install {' '.join(missing_packages)}")
        return False
    
    return True

async def list_voices():
    """List available Edge-TTS voices"""
    print("\n🎤 Available voices:")
    voices = await edge_tts.list_voices()
    for voice in voices:
        print(f"  • {voice['ShortName']}: {voice['Gender']}, {voice['Locale']}")
    print("\nChange the VOICE variable to use a different voice\n")

async def main():
    """Main function"""
    print("=" * 60)
    print("🎬 AI Voice Dubbing with Timestamp Synchronization")
    print("=" * 60)
    
    if not check_dependencies():
        print("\n⚠️ Please install missing dependencies and try again.")
        return
    
    # The top-level try...except is now less critical for TTS errors but good for other potential issues.
    try:
        dubber = VideoDubber(input, subtitles, output)
        await dubber.run()
    except Exception as e:
        print(f"\nAn unexpected top-level error occurred: {e}")

if __name__ == "__main__":
    asyncio.run(main())
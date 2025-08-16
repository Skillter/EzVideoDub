
#!/usr/bin/env python3
"""
AI Voice Dubbing Script with Timestamp Synchronization
Uses Edge-TTS for voice generation and FFmpeg for video processing

Improvements in this version:
- Smart segment scheduling: Segments wait for their turn if previous segment uses overlap buffer
- Intelligent overlap usage: Only uses overlap buffer if segment would be cut off after speed adjustment
- Faster merging when time limit is set (uses stream copy with seeking)
- Segment timing: End time is taken from the start of the next subtitle (not the segment's own end)
- Configurable original audio volume mixing
- Time limit processing: Can process only a portion of the video (useful for testing)
- SRT Preprocessing: Automatically fixes common subtitle formatting errors.
- Pitch-Preserving Audio Stretching: Uses FFmpeg for natural-sounding speed adjustments.
- Robust Dependency Checking & Duration Detection.
- Non-speech text in subtitles (e.g., [noise]) is automatically skipped.
- Individual TTS generation errors are handled gracefully without crashing.
- Robust task cancellation ensures clean shutdown on error.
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

# Overlap buffer: How many milliseconds the next segment can "invade" into previous segment
# This prevents cutoffs by allowing segments to finish naturally
SEGMENT_OVERLAP_BUFFER = 3000  # 3 seconds in milliseconds (adjust as needed)

# Original audio mixing volume (0.0 = mute, 1.0 = full volume, 0.5 = 50% volume)
ORIGINAL_AUDIO_VOLUME = 0.3  # Default: 30% volume for background audio

# Process only up to this many seconds of the video (0 = process entire video)
# Useful for testing: e.g., 60 = process only first 1 minute
PROCESS_UNTIL_SECONDS = 0  # Set to 0 to disable limit and process entire video
# ========================================================

class VideoDubber:
    def __init__(self, input_file, subtitle_file, output_file):
        self.input_file = Path(input_file)
        self.original_subtitle_file = Path(subtitle_file)
        self.subtitle_file = Path(subtitle_file)
        self.output_file = Path(output_file)
        self.temp_dir = Path(TEMP_DIR)
        self.audio_segments = []
        self.tts_tasks = []
        self.process_until_ms = PROCESS_UNTIL_SECONDS * 1000 if PROCESS_UNTIL_SECONDS > 0 else None

        if not self.input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        if not self.original_subtitle_file.exists():
            raise FileNotFoundError(f"Subtitle file not found: {subtitle_file}")

        self.temp_dir.mkdir(exist_ok=True)
        print(f"✓ Initialized dubbing process")
        print(f"  Input: {self.input_file}")
        print(f"  Subtitles: {self.original_subtitle_file}")
        print(f"  Output: {self.output_file}")
        print(f"  Voice: {VOICE}")
        print(f"  Overlap Buffer: {SEGMENT_OVERLAP_BUFFER/1000:.1f} seconds")
        print(f"  Original Audio Volume: {ORIGINAL_AUDIO_VOLUME*100:.0f}%")
        if self.process_until_ms:
            print(f"  ⏱️ Processing limit: {PROCESS_UNTIL_SECONDS} seconds")

    def preprocess_srt_file(self):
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
        print("\n📝 Parsing subtitles...")
        try:
            subs = pysrt.open(str(self.subtitle_file), encoding=SUBTITLE_ENCODING)
            
            # Filter subtitles based on time limit if set
            if self.process_until_ms:
                original_count = len(subs)
                filtered_subs = []
                for sub in subs:
                    if sub.start.ordinal < self.process_until_ms:
                        filtered_subs.append(sub)
                    else:
                        break
                subs = pysrt.SubRipFile(filtered_subs)
                print(f"  Found {original_count} subtitle entries")
                print(f"  Processing {len(subs)} entries (up to {PROCESS_UNTIL_SECONDS}s mark)")
            else:
                print(f"  Found {len(subs)} subtitle entries")
            
            return subs
        except Exception as e:
            print(f"❌ Error parsing subtitles: {e}")
            raise

    async def generate_tts(self, text, output_path):
        communicate = edge_tts.Communicate(text, VOICE, rate=RATE, volume=VOLUME, pitch=PITCH)
        await communicate.save(str(output_path))

    async def generate_tts_with_segment(self, segment_data):
        """Generate TTS and return the segment data on success"""
        try:
            await self.generate_tts(segment_data['text'], segment_data['audio_path'])
            
            # Get actual duration of generated audio
            audio_probe = ffmpeg.probe(str(segment_data['audio_path']))
            actual_duration = float(audio_probe['format']['duration']) * 1000
            segment_data['actual_duration'] = actual_duration
            
            return segment_data
        except Exception as e:
            print(f"  ❌ FAILED to generate segment {segment_data['index']}.")
            print(f"    Text: '{segment_data['text']}'")
            print(f"    Error: {e}")
            return None

    async def process_subtitles(self, subtitles):
        print("\n🎙️ Generating voice dubbing...")
        tasks = []
        skipped_due_to_limit = 0
        
        for i, sub in enumerate(subtitles, 1):
            # Skip if we've reached the time limit
            if self.process_until_ms and sub.start.ordinal >= self.process_until_ms:
                skipped_due_to_limit += 1
                continue
                
            clean_text = re.sub(r'\[.*?\]', '', sub.text).strip()
            if not clean_text:
                print(f"  ⏭️ Skipping segment {i} (no speakable text).")
                continue

            audio_path = self.temp_dir / f"segment_{i:04d}.mp3"
            
            # Calculate base end time (without overlap buffer initially)
            if i < len(subtitles):
                next_sub = subtitles[i]  # i is already 1-indexed, so this gets the next
                base_end_ms = next_sub.start.ordinal
            else:
                base_end_ms = sub.end.ordinal
            
            # Apply time limit if set
            if self.process_until_ms:
                base_end_ms = min(base_end_ms, self.process_until_ms)
            
            segment_data = {
                'index': i,
                'subtitle_index': i - 1,  # Original subtitle index
                'start_ms': sub.start.ordinal,
                'base_end_ms': base_end_ms,  # End time without overlap buffer
                'text': clean_text,
                'audio_path': audio_path
            }
            
            task = asyncio.create_task(self.generate_tts_with_segment(segment_data))
            tasks.append(task)
            self.tts_tasks.append(task)

        if skipped_due_to_limit > 0:
            print(f"  ⏱️ Skipped {skipped_due_to_limit} segments due to time limit ({PROCESS_UNTIL_SECONDS}s)")

        # Process tasks as they complete
        successful_segments = []
        total_tasks = len(tasks)
        completed = 0
        
        for coro in asyncio.as_completed(tasks):
            completed += 1
            segment = await coro
            if segment:
                successful_segments.append(segment)
                print(f"  ✓ Generated segment {completed}/{total_tasks} (Index: {segment['index']})...")
        
        self.audio_segments = sorted(successful_segments, key=lambda s: s['index'])
        print(f"\n✓ Successfully generated {len(self.audio_segments)} out of {total_tasks} possible audio segments.")

    def create_synchronized_audio(self):
        print("\n🔧 Synchronizing audio segments...")
        MAX_SPEED_RATIO = 1.8
        
        try:
            probe = ffmpeg.probe(str(self.input_file))
            video_duration = float(probe['format']['duration']) * 1000
            
            # If we have a time limit, use that instead of full video duration
            if self.process_until_ms:
                video_duration = min(video_duration, self.process_until_ms)
                print(f"  Creating audio track for {video_duration/1000:.1f} seconds (limited from full duration)")
                
        except Exception as e:
            print(f"❌ Error probing video duration: {e}")
            raise

        combined = AudioSegment.silent(duration=int(video_duration))
        
        # Track the actual end time of each segment (including any delays or overlaps)
        segment_actual_ends = {}
        
        for idx, segment in enumerate(self.audio_segments):
            try:
                if not segment['audio_path'].exists():
                    continue
                
                # Determine the actual start time for this segment
                # It should start after the previous segment finishes (if it used overlap buffer)
                actual_start_ms = segment['start_ms']
                if idx > 0:
                    prev_segment = self.audio_segments[idx - 1]
                    prev_actual_end = segment_actual_ends.get(prev_segment['index'], prev_segment['base_end_ms'])
                    if prev_actual_end > actual_start_ms:
                        delay_ms = prev_actual_end - actual_start_ms
                        print(f"  ⏰ Delaying segment {segment['index']} by {delay_ms/1000:.2f}s (waiting for previous segment)")
                        actual_start_ms = prev_actual_end
                
                # Calculate available duration for this segment
                base_duration = segment['base_end_ms'] - segment['start_ms']
                actual_duration = segment['actual_duration']
                
                processed_audio_path = segment['audio_path']
                audio_after_speedup = actual_duration
                
                # First, try to speed up the audio to fit in the base duration
                if actual_duration > base_duration:
                    speed_ratio = actual_duration / base_duration
                    if speed_ratio <= MAX_SPEED_RATIO:
                        print(f"  ⏱️ Speeding up segment {segment['index']} by {speed_ratio:.2f}x to fit base duration")
                        processed_audio_path = segment['audio_path'].with_suffix('.wav')
                        (ffmpeg.input(str(segment['audio_path']))
                         .filter('atempo', speed_ratio)
                         .output(str(processed_audio_path))
                         .run(overwrite_output=True, quiet=True))
                        audio_after_speedup = base_duration
                    else:
                        # Speed up as much as possible
                        print(f"  ⏱️ Speeding up segment {segment['index']} by maximum {MAX_SPEED_RATIO}x")
                        processed_audio_path = segment['audio_path'].with_suffix('.wav')
                        (ffmpeg.input(str(segment['audio_path']))
                         .filter('atempo', MAX_SPEED_RATIO)
                         .output(str(processed_audio_path))
                         .run(overwrite_output=True, quiet=True))
                        audio_after_speedup = actual_duration / MAX_SPEED_RATIO
                
                audio = AudioSegment.from_file(str(processed_audio_path))
                
                # Check if we need to use the overlap buffer
                # Only use it if the audio would be cut off after speed adjustment
                needs_overlap = False
                effective_end_ms = actual_start_ms + len(audio)
                
                if effective_end_ms > segment['base_end_ms']:
                    # Check if overlap buffer can help
                    max_end_with_buffer = segment['base_end_ms'] + SEGMENT_OVERLAP_BUFFER
                    if effective_end_ms <= max_end_with_buffer:
                        needs_overlap = True
                        overlap_used = effective_end_ms - segment['base_end_ms']
                        print(f"  📌 Segment {segment['index']} using {overlap_used/1000:.2f}s of overlap buffer")
                        
                        # Apply fade out for smooth transition
                        fade_duration = min(500, overlap_used)
                        audio = audio.fade_out(fade_duration)
                        print(f"    └─ Applied {fade_duration}ms fade-out")
                    else:
                        # Even with buffer, it's too long - trim it
                        print(f"  ✂️ Segment {segment['index']} trimmed to fit with overlap buffer")
                        audio = audio[:max_end_with_buffer - actual_start_ms]
                        audio = audio.fade_out(500)
                        effective_end_ms = max_end_with_buffer
                
                # Place the audio
                combined = combined.overlay(audio, position=actual_start_ms)
                
                # Record the actual end time for this segment
                segment_actual_ends[segment['index']] = effective_end_ms
                
                print(f"  Synchronized segment {segment['index']}: {actual_start_ms/1000:.1f}s - {effective_end_ms/1000:.1f}s")
                if actual_start_ms != segment['start_ms']:
                    print(f"    └─ Started {(actual_start_ms - segment['start_ms'])/1000:.2f}s late due to previous overlap")
                    
            except Exception as e:
                print(f"  ❌ Error processing segment {segment['index']}: {e}")
        
        combined_path = self.temp_dir / "dubbed_audio.wav"
        combined.export(str(combined_path), format="wav")
        print(f"✓ Created synchronized audio track")
        return combined_path

    def merge_with_video(self, audio_path):
        print("\n🎬 Merging audio with video...")
        try:
            probe = ffmpeg.probe(str(self.input_file))
            has_video = any(stream['codec_type'] == 'video' for stream in probe['streams'])
            has_audio = any(stream['codec_type'] == 'audio' for stream in probe['streams'])
            
            if self.process_until_ms:
                # Fast method: Create trimmed temporary files first, then merge
                print("  Using fast merge method for time-limited processing...")
                
                # Create trimmed video/audio file
                trimmed_input = self.temp_dir / "trimmed_input.mp4"
                trim_cmd = [
                    'ffmpeg', '-i', str(self.input_file),
                    '-t', str(PROCESS_UNTIL_SECONDS),
                    '-c', 'copy',  # Copy streams for speed
                    '-y', str(trimmed_input)
                ]
                subprocess.run(trim_cmd, capture_output=True, check=True)
                
                # Now merge with the dubbed audio
                input_media = ffmpeg.input(str(trimmed_input))
                input_dubbed = ffmpeg.input(str(audio_path))
                
                output_streams = []
                
                if has_video:
                    output_streams.append(input_media['v'])
                
                if has_audio:
                    original_audio = input_media.audio.filter('volume', ORIGINAL_AUDIO_VOLUME)
                    mixed_audio = ffmpeg.filter([original_audio, input_dubbed.audio], 'amix', inputs=2, duration='first')
                    output_streams.append(mixed_audio)
                else:
                    output_streams.append(input_dubbed.audio)
                
                output_args = {'acodec': 'aac', 'audio_bitrate': '192k'}
                if has_video:
                    output_args['vcodec'] = 'copy'  # Can use copy since we pre-trimmed
                
                output_stream = ffmpeg.output(*output_streams, str(self.output_file), **output_args)
                ffmpeg.run(output_stream, overwrite_output=True, quiet=True)
                
                print(f"✓ Successfully created dubbed output (first {PROCESS_UNTIL_SECONDS}s): {self.output_file}")
            else:
                # Standard method for full video
                input_media = ffmpeg.input(str(self.input_file))
                input_dubbed = ffmpeg.input(str(audio_path))
                
                output_streams = []
                
                if has_video:
                    output_streams.append(input_media['v'])
                
                if has_audio:
                    original_audio = input_media.audio.filter('volume', ORIGINAL_AUDIO_VOLUME)
                    mixed_audio = ffmpeg.filter([original_audio, input_dubbed.audio], 'amix', inputs=2, duration='first')
                    output_streams.append(mixed_audio)
                else:
                    output_streams.append(input_dubbed.audio)
                
                output_args = {'acodec': 'aac', 'audio_bitrate': '192k'}
                if has_video:
                    output_args['vcodec'] = 'copy'
                
                output_stream = ffmpeg.output(*output_streams, str(self.output_file), **output_args)
                ffmpeg.run(output_stream, overwrite_output=True, quiet=True)
                
                print(f"✓ Successfully created dubbed output: {self.output_file}")
                
        except ffmpeg.Error as e:
            print(f"❌ FFmpeg error: {e.stderr.decode()}")
            raise
        except subprocess.CalledProcessError as e:
            print(f"❌ FFmpeg trimming error: {e.stderr.decode()}")
            raise
        except Exception as e:
            print(f"❌ Error merging video: {e}")
            raise

    def cleanup(self):
        print("\n🧹 Cleaning up temporary files...")
        try:
            if self.temp_dir.exists():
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
            
            if not self.audio_segments:
                print("\n❌ No audio segments were successfully generated. Aborting merge process.")
                return

            dubbed_audio = self.create_synchronized_audio()
            self.merge_with_video(dubbed_audio)
        except Exception as e:
            print(f"\n❌ A fatal error occurred in the main pipeline: {e}")
        finally:
            if self.tts_tasks:
                print("\nCancelling any outstanding TTS tasks...")
                for task in self.tts_tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*self.tts_tasks, return_exceptions=True)
                print("✓ All tasks cancelled.")
            
            self.cleanup()
            print("\n✨ Dubbing process finished.")
            if self.output_file.exists():
                print(f"📁 Output saved to: {self.output_file}")

def check_dependencies():
    print("🔍 Checking dependencies...")
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True, text=True)
        print("  ✓ FFmpeg installed")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("  ❌ FFmpeg not found. Please install it and add to PATH.")
        return False
    required_packages = {'edge-tts': 'edge_tts', 'ffmpeg-python': 'ffmpeg', 'pysrt': 'pysrt', 'pydub': 'pydub'}
    missing_packages = []
    for pip_name, import_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"  ✓ {pip_name} installed")
        except ImportError:
            missing_packages.append(pip_name)
            print(f"  ❌ {pip_name} not found")
    if missing_packages:
        print(f"\n📦 Install missing packages with: pip install {' '.join(missing_packages)}")
        return False
    return True

async def main():
    print("=" * 60)
    print("🎬 AI Voice Dubbing with Timestamp Synchronization")
    print("=" * 60)
    if not check_dependencies():
        print("\n⚠️ Please install missing dependencies and try again.")
        return
    
    dubber = None
    try:
        dubber = VideoDubber(input, subtitles, output)
        await dubber.run()
    except Exception as e:
        print(f"\nAn unexpected top-level error occurred: {e}")
        if dubber:
            dubber.cleanup()

if __name__ == "__main__":
    asyncio.run(main())

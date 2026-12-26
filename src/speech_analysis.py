

from pathlib import Path
import logging
import subprocess
import time

import pandas as pd
import whisper


logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {
    ".mp3", ".mpeg", ".wav", ".m4a", ".aac", ".ogg", ".flac"
}


class SpeechAnalyzer:
    """Convert audio files and transcribe Arabic speech using Whisper."""

    def __init__(self, model_size: str = "base"):
        self.model_size = model_size
        self.model = None

    def load_model(self):
        """Load the pretrained Whisper model."""

        logger.info("Loading Whisper model: %s", self.model_size)
        self.model = whisper.load_model(self.model_size)

    @staticmethod
    def convert_audio(
        audio_path: Path,
        output_path: Path
    ) -> Path:
        """Convert audio to 16 kHz mono WAV format."""

        output_path.parent.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", str(audio_path),
                "-ar", "16000",
                "-ac", "1",
                str(output_path)
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True
        )

        return output_path

    def process(
        self,
        audio_folder: Path,
        output_folder: Path
    ) -> pd.DataFrame:
        """Convert, transcribe and save all supported audio files."""

        audio_folder = Path(audio_folder)
        output_folder = Path(output_folder)

        converted_folder = output_folder / "processed_audio"
        transcript_folder = output_folder / "transcripts"

        converted_folder.mkdir(parents=True, exist_ok=True)
        transcript_folder.mkdir(parents=True, exist_ok=True)

        audio_paths = sorted(
            p for p in audio_folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_FORMATS
        )

        if not audio_paths:
            raise FileNotFoundError(
                f"No supported audio files found in {audio_folder}"
            )

        if self.model is None:
            self.load_model()

        records = []

        for index, audio_path in enumerate(audio_paths, start=1):
            track_id = f"audio{index}"

            converted_path = converted_folder / f"{track_id}.wav"

            self.convert_audio(audio_path, converted_path)

            logger.info("Transcribing %s", audio_path.name)

            start_time = time.time()

            result = self.model.transcribe(
                str(converted_path),
                language="ar",
                task="transcribe",
                fp16=False
            )

            processing_time = time.time() - start_time
            transcript = result["text"].strip()

            transcript_path = transcript_folder / f"{track_id}.txt"

            with open(
                transcript_path,
                "w",
                encoding="utf-8"
            ) as file:
                file.write(transcript)

            duration = (
                result["segments"][-1]["end"]
                if result["segments"] else 0
            )

            records.append({
                "track_id": track_id,
                "duration_s": round(duration, 2),
                "detected_language": result["language"],
                "model_size": self.model_size,
                "processing_time_s": round(processing_time, 2)
            })

            logger.info("Saved transcript %s", transcript_path.name)

        transcripts_df = pd.DataFrame(records)

        transcripts_df.to_csv(
            transcript_folder / "transcripts.csv",
            index=False,
            encoding="utf-8-sig"
        )

        logger.info(
            "Speech analysis completed for %d audio tracks.",
            len(transcripts_df)
        )

        return transcripts_df


def process_audio(
    audio_folder: Path,
    output_folder: Path,
    model_size: str = "base"
) -> pd.DataFrame:
    """Run speech analysis through the pipeline interface."""

    analyzer = SpeechAnalyzer(model_size=model_size)

    return analyzer.process(audio_folder, output_folder)

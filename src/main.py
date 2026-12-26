

from pathlib import Path
import logging

from src.text_analysis import process_text
from src.image_analysis import process_images
from src.speech_analysis import process_audio
from src.evaluator import ProjectEvaluator


def main():
    """Run the complete ArabSense AI analysis pipeline."""

    project_folder = Path(__file__).resolve().parent.parent

    # Input folders and files
    comments_file = project_folder / "data" / "processed" / "comments_cleaned.csv"
    image_folder = project_folder / "data" / "images"
    audio_folder = project_folder / "data" / "raw" / "audio"

    # Output folders
    output_folder = project_folder / "outputs"
    text_output = output_folder / "text_results.csv"
    image_output = output_folder / "images"

    output_folder.mkdir(parents=True, exist_ok=True)

    logging.info("Starting ArabSense AI pipeline.")

    logging.info("Starting text analysis...")
    process_text(
        input_csv=comments_file,
        output_csv=text_output
    )

    logging.info("Starting image analysis...")
    process_images(
        image_folder=image_folder,
        output_folder=image_output
    )

    logging.info("Starting speech analysis...")
    process_audio(
        audio_folder=audio_folder,
        output_folder=output_folder
    )

    logging.info("Starting project evaluation...")
    evaluator = ProjectEvaluator(output_folder)
    evaluation = evaluator.evaluate()

    logging.info(
        "Evaluation result: %d/%d checks passed.",
        evaluation["passed"],
        evaluation["total"]
    )

    logging.info("ArabSense AI pipeline completed.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    main()

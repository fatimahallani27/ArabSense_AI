

from pathlib import Path
import json
import logging

import pandas as pd


logger = logging.getLogger(__name__)


class ProjectEvaluator:
    """Evaluate the generated outputs of the ArabSense AI pipeline."""

    def __init__(self, output_folder: Path):
        self.output_folder = Path(output_folder)

    def check_file(self, file_path: Path) -> bool:
        """Check whether a file exists and is not empty."""

        exists = file_path.exists() and file_path.stat().st_size > 0

        if exists:
            logger.info("PASS: %s", file_path.name)
        else:
            logger.warning("MISSING OR EMPTY: %s", file_path)

        return exists

    def check_csv(self, file_path: Path, required_columns: list) -> bool:
        """Check a CSV file and its required columns."""

        if not self.check_file(file_path):
            return False

        try:
            df = pd.read_csv(file_path)
            missing = [
                column for column in required_columns
                if column not in df.columns
            ]

            if missing:
                logger.warning(
                    "Missing columns in %s: %s",
                    file_path.name,
                    missing
                )
                return False

            logger.info(
                "PASS: %s contains %d records.",
                file_path.name,
                len(df)
            )
            return True

        except Exception as error:
            logger.error("Could not read %s: %s", file_path, error)
            return False

    def check_image_json(self, file_path: Path) -> bool:
        """Check the image analysis JSON output."""

        if not self.check_file(file_path):
            return False

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, (dict, list)):
                return False

            logger.info("PASS: Image JSON is valid.")
            return True

        except (json.JSONDecodeError, OSError) as error:
            logger.error("Invalid image JSON: %s", error)
            return False

    def evaluate(self) -> dict:
        """Evaluate all expected project outputs."""

        results = {
            "text_results": self.check_csv(
                self.output_folder / "text_results.csv",
                [
                    "comment_id",
                    "text",
                    "sentiment",
                    "sentiment_score",
                    "entities"
                ]
            ),

            "image_objects": self.check_image_json(
                self.output_folder / "images" / "image_objects.json"
            ),

            "transcripts": self.check_csv(
                self.output_folder / "transcripts" / "transcripts.csv",
                [
                    "track_id",
                    "duration_s",
                    "detected_language",
                    "model_size",
                    "processing_time_s"
                ]
            )
        }

        passed = sum(results.values())
        total = len(results)

        logger.info(
            "Evaluation completed: %d/%d output checks passed.",
            passed,
            total
        )

        return {
            "results": results,
            "passed": passed,
            "total": total,
            "success": all(results.values())
        }



from pathlib import Path
import json
import logging

import pandas as pd
from transformers import pipeline


logger = logging.getLogger(__name__)

SENTIMENT_MODEL = "AbdelrahmanAkl/arabic-sentiment-compass-arabert"
NER_MODEL = "MostafaAhmed98/AraBert-Arabic-NER-CoNLLpp"


class TextAnalyzer:
    """Analyse Arabic comments using sentiment analysis and NER."""

    def __init__(self, batch_size: int = 8):
        self.batch_size = batch_size
        self.sentiment_model = None
        self.ner_model = None

    def load_models(self):
        """Load the pretrained sentiment and NER models."""

        logger.info("Loading Arabic text analysis models...")

        self.sentiment_model = pipeline(
            "sentiment-analysis",
            model=SENTIMENT_MODEL,
            tokenizer=SENTIMENT_MODEL
        )

        self.ner_model = pipeline(
            "ner",
            model=NER_MODEL,
            tokenizer=NER_MODEL,
            aggregation_strategy="simple"
        )

    def process(
        self,
        input_csv: Path,
        output_csv: Path
    ) -> pd.DataFrame:
        """Process comments and save sentiment and entity results."""

        input_csv = Path(input_csv)
        output_csv = Path(output_csv)

        comments = pd.read_csv(input_csv)
        comments["text"] = comments["text"].fillna("").astype(str)

        if self.sentiment_model is None or self.ner_model is None:
            self.load_models()

        texts = comments["text"].tolist()

        sentiment_results = []
        entity_results = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]

            sentiment_results.extend(
                self.sentiment_model(
                    batch,
                    batch_size=self.batch_size
                )
            )

            entity_results.extend(
                self.ner_model(
                    batch,
                    batch_size=self.batch_size
                )
            )

        comments["sentiment"] = [
            result["label"] for result in sentiment_results
        ]

        comments["sentiment_score"] = [
            float(result["score"]) for result in sentiment_results
        ]

        formatted_entities = []

        for entities in entity_results:
            extracted = []

            for entity in entities:
                extracted.append({
                    "entity": entity["word"],
                    "type": entity["entity_group"]
                })

            formatted_entities.append(
                json.dumps(extracted, ensure_ascii=False)
            )

        comments["entities"] = formatted_entities

        output = comments[
            [
                "comment_id",
                "text",
                "sentiment",
                "sentiment_score",
                "entities"
            ]
        ].copy()

        output_csv.parent.mkdir(parents=True, exist_ok=True)

        output.to_csv(
            output_csv,
            index=False,
            encoding="utf-8-sig"
        )

        logger.info(
            "Text analysis completed for %d comments.",
            len(output)
        )

        return output


def process_text(
    input_csv: Path,
    output_csv: Path,
    batch_size: int = 8
) -> pd.DataFrame:
    """Run the text analyzer through the pipeline interface."""

    analyzer = TextAnalyzer(batch_size=batch_size)

    return analyzer.process(input_csv, output_csv)


# ArabSense AI
### Multimodal Analysis of Lebanese Basketball Content

## 1. Project Overview

ArabSense AI is a Python-based multimodal analysis system designed to analyse Lebanese basketball content collected from Instagram.

The system combines three artificial intelligence components:

- **Text Analysis:** Arabic sentiment analysis and Named Entity Recognition (NER).
- **Image Analysis:** Object detection using YOLO11 and extraction of object attributes.
- **Speech Analysis:** Arabic speech transcription using OpenAI Whisper.

The objective is to transform social-media content into structured data for further analysis.

## 2. Technologies Used

- Python
- Pandas and NumPy
- Hugging Face Transformers
- AraBERT
- YOLO11 (Ultralytics)
- OpenAI Whisper
- FFmpeg
- Apify
- Matplotlib

## 3. Project Structure

```text
ArabSense_AI/
├── data/
│   ├── raw/
│   │   ├── comments_raw.csv
│   │   └── audio/
│   ├── processed/
│   │   ├── comments_cleaned.csv
│   │   └── audio/
│   └── images/
├── notebooks/
├── outputs/
│   ├── images/
│   ├── transcripts/
│   └── text_results.csv
├── src/
│   ├── __init__.py
│   ├── data_collection.py
│   ├── text_analysis.py
│   ├── image_analysis.py
│   ├── speech_analysis.py
│   └── main.py
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

## 4. Models

### Text Analysis
- Sentiment model: `AbdelrahmanAkl/arabic-sentiment-compass-arabert`
- NER model: `MostafaAhmed98/AraBert-Arabic-NER-CoNLLpp`

### Image Analysis
- YOLO11n pretrained object detection model.
- Selected categories: person, chair and sports ball.
- Extracted attributes: color, size and position.

### Speech Analysis
- OpenAI Whisper.
- Model size: base.
- Transcription language: Arabic.

## 5. Dataset

The project uses Instagram content related to Lebanese basketball:

- 500 raw comments collected from one Instagram post.
- 489 comments retained after cleaning.
- 10 basketball-related images.
- 5 audio tracks.

## 6. Installation and Execution

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Install FFmpeg separately if it is not already available.

Configure the Apify API token in the `.env` file:

```text
APIFY_TOKEN=your_token_here
```

Run the complete analysis pipeline from the project root:

python -m src.main

7. Generated Outputs

outputs/text_results.csv

outputs/images/image_objects.json

Annotated images in outputs/images/annotated_final/

Individual transcripts in outputs/transcripts/

outputs/transcripts/transcripts.csv

8. Limitations

The person category does not distinguish basketball players from referees or spectators.

Background music and recording quality can affect speech transcription.

Arabic dialects and informal spelling can affect model performance.

The project uses pretrained models without additional model training.

9. Project Scope

This project demonstrates the integration of pretrained machine-learning models, data collection, object-oriented programming and multimodal data processing in a unified Python pipeline.
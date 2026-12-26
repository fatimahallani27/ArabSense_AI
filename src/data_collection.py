

import logging
import os
from pathlib import Path

import pandas as pd
from apify_client import ApifyClient
from dotenv import load_dotenv


logger = logging.getLogger(__name__)


class InstagramScraper:
    """Collect Instagram comments using the Apify Instagram Comment Scraper."""

    ACTOR_ID = "data_wiki/instagram-comment-scraper"

    def __init__(self, token: str | None = None):
        project_folder = Path(__file__).resolve().parent.parent

        load_dotenv(project_folder / ".env")

        self.token = token or os.getenv("APIFY_TOKEN")

        if not self.token:
            raise ValueError("APIFY_TOKEN was not found in the .env file.")

        self.client = ApifyClient(self.token)

    def scrape_comments(
        self,
        post_url: str,
        results_limit: int = 500
    ) -> pd.DataFrame:
        """Scrape comments from one Instagram post."""

        run_input = {
            "urls": [post_url],
            "resultsLimit": results_limit
        }

        logger.info("Starting Instagram comment collection.")

        run = self.client.actor(self.ACTOR_ID).call(
            run_input=run_input
        )

        if not run or run.status != "SUCCEEDED":
            raise RuntimeError("Instagram scraping did not succeed.")

        items = list(
            self.client.dataset(
                run.default_dataset_id
            ).iterate_items()
        )

        comments = pd.DataFrame(items)

        logger.info("Collected %d comments.", len(comments))

        return comments

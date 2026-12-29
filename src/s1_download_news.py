from pathlib import Path
from tempfile import TemporaryDirectory
from huggingface_hub import HfFileSystem
from src.constants import NEWS_PATH

# define the hugging face location of the raw news dataset
NEWS_HF_PATH = f"datasets/beachside1234/FNSPID/Stock_news/{NEWS_PATH.name}"


def download_news():
    """download the raw news dataset if needed and return its local path"""

    # if the raw news dataset already exists locally, return its path
    if NEWS_PATH.is_file():
        return NEWS_PATH

    # otherwise, create a directory for the raw dataset
    NEWS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # download to a temporary folder so an interrupted download can be retried.
    with TemporaryDirectory(dir=NEWS_PATH.parent) as temp_dir:
        temp_path = Path(temp_dir) / NEWS_PATH.name
        fs = HfFileSystem()
        fs.get_file(NEWS_HF_PATH, str(temp_path))
        temp_path.replace(NEWS_PATH)

    return NEWS_PATH


def main():
    news_path = download_news()
    print(f"raw news dataset available at: {news_path}")


if __name__ == "__main__":
    main()
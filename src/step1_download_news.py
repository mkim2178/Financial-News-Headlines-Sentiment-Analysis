from pathlib import Path
from huggingface_hub import HfFileSystem

# root directory of the project
ROOT = Path(__file__).parent.parent

# directory of the raw dataset
RAW_DIR = ROOT / "data" / "raw"

# create data/raw/ if it does not exist
RAW_DIR.mkdir(parents=True, exist_ok=True)

# name of the raw dataset file
filename = "nasdaq_exteral_data.parquet"

# initialize the file system of HuggingFace
fs = HfFileSystem()
fs.get_file(
    f"datasets/beachside1234/FNSPID/Stock_news/{filename}",
    str(RAW_DIR / filename)
)

# print the path of the downloaded raw dataset file
print(f"raw dataset downloaded to: {RAW_DIR / filename}")
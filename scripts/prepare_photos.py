"""Convert the H&M product photos once into one compact Parquet file for the notebook.

Result: hm_parquet/photos.parquet, one row per article with a photo
- article_id: the same number as in articles.parquet
- width, height: size of the original photo in pixels
- px_0 ... px_1535: the photo in grey scale, shrunk to 32 x 48 pixels and laid out as one row
  (0 = black, 255 = white), stored as uint8, one byte per value
Also photos_colour/<article_id>.jpg: a small colour copy of every photo, only for looking at photos.
The photos are read directly from the Kaggle zip, nothing is unpacked.
"""
import os
import time
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
# tqdm shows a progress bar for the loop
from tqdm import tqdm

# Kaggle download and output folders, all in the data/ folder of the repository
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ZIP_PATH = os.path.join(DATA_DIR, "hm_fashion_recommendations.zip")
TARGET_DIR = os.path.join(DATA_DIR, "hm_parquet")
COLOUR_DIR = os.path.join(DATA_DIR, "photos_colour")
os.makedirs(TARGET_DIR, exist_ok=True)
os.makedirs(COLOUR_DIR, exist_ok=True)

# size of the grey photo, (width, height) in pixels: 32 * 48 = 1536 values per photo
IMAGE_SIZE = (32, 48)
N_PIXELS = IMAGE_SIZE[0] * IMAGE_SIZE[1]
# the colour copy fits into 200 x 300 pixels and keeps the original aspect ratio
COPY_SIZE = (200, 300)

# strong compression, the same settings as for the other parquet files
WRITE_OPTIONS = {"compression": "zstd", "compression_level": 9, "use_dictionary": True}


zip_file = zipfile.ZipFile(ZIP_PATH)

# every photo sits at images/<first three digits>/<ten-digit article_id>.jpg
photo_paths = [name for name in zip_file.namelist()
               if name.startswith("images/") and name.endswith(".jpg")]
print("photos in the zip:", len(photo_paths))

# one row per photo, filled in the loop; uint8 = whole numbers from 0 to 255
pixels = np.zeros((len(photo_paths), N_PIXELS), dtype="uint8")
article_ids, widths, heights = [], [], []

start_time = time.time()
for i, path in enumerate(tqdm(photo_paths, desc="photos", unit="photo")):
    img = Image.open(zip_file.open(path))

    # the file name without ".jpg" is the article_id with leading zeros; int() drops them
    article_ids.append(int(path.split("/")[-1][:-4]))
    widths.append(img.width)
    heights.append(img.height)

    # grey scale ("L"), shrunk to 32 x 48, then laid out as one row of 1536 values
    grey = img.convert("L").resize(IMAGE_SIZE)
    pixels[i] = np.array(grey).flatten()

    # small colour copy, named like the original file (ten-digit article_id with leading zeros)
    copy = img.convert("RGB")
    copy.thumbnail(COPY_SIZE)
    copy.save(os.path.join(COLOUR_DIR, path.split("/")[-1]), quality=90)

# one table: article_id, original size, then one column per pixel
photos = pd.DataFrame(pixels, columns=[f"px_{k}" for k in range(N_PIXELS)])
photos.insert(0, "article_id", np.array(article_ids, dtype="int32"))
photos.insert(1, "width", np.array(widths, dtype="int16"))
photos.insert(2, "height", np.array(heights, dtype="int16"))

target = os.path.join(TARGET_DIR, "photos.parquet")
photos.to_parquet(target, index=False, **WRITE_OPTIONS)
print("photos done:", photos.shape, f"| {time.time() - start_time:.0f} s")
print("photos.parquet", f"{os.path.getsize(target) / 1e6:.1f} MB")
colour_mb = sum(os.path.getsize(os.path.join(COLOUR_DIR, f)) for f in os.listdir(COLOUR_DIR)) / 1e6
print("photos_colour", f"{colour_mb:.1f} MB")

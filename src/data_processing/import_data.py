
import os
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient

# Load environment variables
load_dotenv()

# Connect to MongoDB
mongo_uri = os.getenv("MONGO_URI")
client = MongoClient(mongo_uri)

db = client["cinemind"]

# Dataset location
data_path = "data/raw"

files = ["movies.csv", "ratings.csv", "tags.csv", "links.csv"]

for file in files:

    print(f"\nProcessing {file}...")

    df = pd.read_csv(os.path.join(data_path, file))

    collection_name = os.path.splitext(file)[0]

    collection = db[collection_name]

    records = df.to_dict("records")

    # Insert records into MongoDB
    if records:
        collection.insert_many(records)

    print(f"{file} imported successfully: {len(records)} records")

print("\nAll datasets imported successfully!")

client.close()

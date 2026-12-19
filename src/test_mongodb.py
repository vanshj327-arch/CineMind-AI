
import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

mongo_uri = os.getenv("MONGO_URI")
client = MongoClient(mongo_uri)

db = client["cinemind"]

print("SUCCESS! MongoDB connected.")
print("Database:", db.name)
print("Databases:", client.list_database_names())
print("Collections:", db.list_collection_names())

print("\nCollection Details:")

for collection_name in db.list_collection_names():
    count = db[collection_name].count_documents({})
    print(f"{collection_name}: {count} records")

client.close()

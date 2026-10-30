"""
Database utility module for MongoDB operations using PyMongo.
Provides connection helpers, ingestion, queries, aggregations,
indexing, demonstration methods, and model result persistence.
"""

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.database import Database
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError

from src.config import (
    MONGO_URI,
    DB_NAME,
    RAW_COLLECTION,
    RESULTS_COLLECTION,
    CSV_PATH,
)


def get_client(uri: Optional[str] = None) -> MongoClient:
    """
    Establish a connection to the MongoDB server.
    
    Pings the server to verify connectivity. Raises a descriptive
    ConnectionError if the server is unreachable.
    """
    target_uri = uri or MONGO_URI
    client: MongoClient = MongoClient(target_uri, serverSelectionTimeoutMS=5000)
    try:
        # Ping the admin database to verify active connection
        client.admin.command("ping")
    except (ConnectionFailure, ServerSelectionTimeoutError) as exc:
        raise ConnectionError(
            f"Unable to connect to MongoDB at '{target_uri}'.\n"
            "Please ensure MongoDB is running locally (e.g. 'mongod' on port 27017) "
            "or provide a valid MongoDB Atlas URI in your .env file (MONGO_URI=...)."
        ) from exc
    return client


def get_db(client: Optional[MongoClient] = None) -> Database:
    """
    Return the project database (insurance_db).
    """
    c = client if client is not None else get_client()
    return c[DB_NAME]


def load_csv_to_mongo(
    csv_path: Optional[str] = None,
    drop_existing: bool = True,
    db: Optional[Database] = None,
) -> int:
    """
    Read insurance.csv and insert raw records into the policyholders collection.
    
    Idempotent: drops existing records when drop_existing=True to prevent duplicates.
    Raises FileNotFoundError with Kaggle instructions if CSV is missing.
    """
    target_path = Path(csv_path or CSV_PATH)
    if not target_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{target_path}'.\n"
            "Please download 'insurance.csv' from Kaggle (Medical Cost Personal Datasets)\n"
            "and place it inside the 'data/' directory before running this pipeline."
        )

    df = pd.read_csv(target_path)
    records = df.to_dict(orient="records")

    database = db if db is not None else get_db()
    collection = database[RAW_COLLECTION]

    if drop_existing:
        collection.delete_many({})

    if records:
        collection.insert_many(records)

    return collection.count_documents({})


def fetch_dataframe(db: Optional[Database] = None) -> pd.DataFrame:
    """
    Fetch all documents from the policyholders collection into a pandas DataFrame.
    Omits the MongoDB '_id' field to produce a clean DataFrame.
    """
    database = db if db is not None else get_db()
    cursor = database[RAW_COLLECTION].find({}, {"_id": 0})
    return pd.DataFrame(list(cursor))


def create_indexes(db: Optional[Database] = None) -> Dict[str, str]:
    """
    Create single-field indexes on 'smoker' and 'region' for query optimization.
    """
    database = db if db is not None else get_db()
    idx_smoker = database[RAW_COLLECTION].create_index("smoker")
    idx_region = database[RAW_COLLECTION].create_index("region")
    return {"smoker": idx_smoker, "region": idx_region}


def query_smokers(db: Optional[Database] = None) -> int:
    """
    Query documents where smoker == 'yes' and return count.
    """
    database = db if db is not None else get_db()
    return database[RAW_COLLECTION].count_documents({"smoker": "yes"})


def count_by_filter(filter_dict: Dict[str, Any], db: Optional[Database] = None) -> int:
    """
    Count documents matching an arbitrary MongoDB query filter.
    """
    database = db if db is not None else get_db()
    return database[RAW_COLLECTION].count_documents(filter_dict)


def agg_avg_charges_by_smoker(db: Optional[Database] = None) -> List[Dict[str, Any]]:
    """
    Aggregation 1: Group by smoker status, calculate average charges and count.
    """
    database = db if db is not None else get_db()
    pipeline = [
        {
            "$group": {
                "_id": "$smoker",
                "avg_charges": {"$avg": "$charges"},
                "count": {"$sum": 1},
            }
        },
        {"$sort": {"avg_charges": DESCENDING}},
    ]
    return list(database[RAW_COLLECTION].aggregate(pipeline))


def agg_avg_charges_by_region(db: Optional[Database] = None) -> List[Dict[str, Any]]:
    """
    Aggregation 2: Group by region, calculate average charges and count, sorted desc.
    """
    database = db if db is not None else get_db()
    pipeline = [
        {
            "$group": {
                "_id": "$region",
                "avg_charges": {"$avg": "$charges"},
                "count": {"$sum": 1},
            }
        },
        {"$sort": {"avg_charges": DESCENDING}},
    ]
    return list(database[RAW_COLLECTION].aggregate(pipeline))


def agg_by_age_group(db: Optional[Database] = None) -> List[Dict[str, Any]]:
    """
    Aggregation 3: Bucket documents by age into brackets [18, 30, 40, 50, 65]
    with default label '65+', computing average bmi, average charges, and count.
    """
    database = db if db is not None else get_db()
    pipeline = [
        {
            "$bucket": {
                "groupBy": "$age",
                "boundaries": [18, 30, 40, 50, 65],
                "default": "65+",
                "output": {
                    "avg_bmi": {"$avg": "$bmi"},
                    "avg_charges": {"$avg": "$charges"},
                    "count": {"$sum": 1},
                },
            }
        }
    ]
    return list(database[RAW_COLLECTION].aggregate(pipeline))


def demo_update_delete(db: Optional[Database] = None) -> Dict[str, Any]:
    """
    Demonstrate update_one and delete_one using a temporary dummy document.
    Ensures original raw policyholder documents remain completely untouched.
    """
    database = db if db is not None else get_db()
    coll = database[RAW_COLLECTION]

    dummy = {
        "age": 999,
        "sex": "other",
        "bmi": 20.0,
        "children": 0,
        "smoker": "no",
        "region": "northeast",
        "charges": 100.0,
        "is_temporary_demo_doc": True,
    }
    insert_res = coll.insert_one(dummy)
    doc_id = insert_res.inserted_id

    # Demonstrate update_one
    update_res = coll.update_one(
        {"_id": doc_id},
        {"$set": {"test_flag": "verified", "notes": "demo update successful"}},
    )
    doc_after_update = coll.find_one({"_id": doc_id})

    # Demonstrate delete_one
    delete_res = coll.delete_one({"_id": doc_id})
    doc_after_delete = coll.find_one({"_id": doc_id})

    return {
        "inserted_id": str(doc_id),
        "modified_count": update_res.modified_count,
        "doc_after_update_flag": doc_after_update.get("test_flag") if doc_after_update else None,
        "deleted_count": delete_res.deleted_count,
        "clean_removal_verified": doc_after_delete is None,
    }


def save_model_result(result_dict: Dict[str, Any], db: Optional[Database] = None) -> str:
    """
    Save a model evaluation result document into model_results collection.
    Automatically attaches an ISO UTC timestamp.
    """
    database = db if db is not None else get_db()
    record = dict(result_dict)
    if "timestamp" not in record:
        record["timestamp"] = datetime.now(timezone.utc).isoformat()

    insert_res = database[RESULTS_COLLECTION].insert_one(record)
    return str(insert_res.inserted_id)


def get_all_results(db: Optional[Database] = None) -> pd.DataFrame:
    """
    Fetch all model results from model_results collection as a pandas DataFrame.
    """
    database = db if db is not None else get_db()
    cursor = database[RESULTS_COLLECTION].find({}, {"_id": 0})
    return pd.DataFrame(list(cursor))


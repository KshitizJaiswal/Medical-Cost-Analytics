"""
Configuration module for Medical Insurance Cost Prediction project.
Loads environment variables and sets project-wide constants.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Project directory root
BASE_DIR = Path(__file__).resolve().parent.parent

# MongoDB configuration
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = "insurance_db"
RAW_COLLECTION = "policyholders"
DASHBOARD_COLLECTION = "dashboard_policyholders"
RESULTS_COLLECTION = "model_results"

# Dataset and output configuration
CSV_PATH = os.getenv("CSV_PATH", str(BASE_DIR / "data" / "insurance.csv"))
OUTPUT_DIR = os.getenv("OUTPUT_DIR", str(BASE_DIR / "outputs"))

# Modeling constants
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Design system tokens (following design_rules.md)
PALETTE = {
    "bg": "#F6F3EE",        # warm off-white
    "surface": "#FFFFFF",   # surface
    "text": "#1B1B1B",      # near-black
    "muted": "#6B6A66",     # secondary text
    "line": "#DAD6CD",      # 1px border / subtle grid
    "accent": "#C8452B",    # terracotta accent
    "accent_subtle": "#E88D7D",
    "neutral_dark": "#2E302F",
    "neutral_light": "#EFECE6",
}

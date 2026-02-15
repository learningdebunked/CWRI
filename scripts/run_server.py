#!/usr/bin/env python3
import os
import sys
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    uvicorn.run("src.api.server:app", host="0.0.0.0", port=8000, reload=False)

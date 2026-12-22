import os
import sys
from pathlib import Path

# Testler API'ye bağlanmaz; ChatOpenAI nesneleri kurulabilsin diye sahte anahtar yeterli.
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

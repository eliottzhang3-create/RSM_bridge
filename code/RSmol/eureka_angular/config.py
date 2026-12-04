"""Twenty-eight physical Qwen3 layers, twenty-nine raw boundaries."""
from pathlib import Path
from eureka_analysis.config import ROOT, REMOTE, WORLD, SEED, LAYERS, HIDDEN, SCHEMA, rows
from eureka_analysis.config import protocol as shared_protocol
PACKAGE = Path(__file__).resolve().parent
BOUNDARIES, MAX_SPAN = LAYERS+1, LAYERS//2
def protocol(task): return shared_protocol('angular', task)

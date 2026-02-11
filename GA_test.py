import os
os.environ['OLLAMA_NUM_PARALLEL']="2"
from genetic_algo import GASE
import pandas as pd
import json

METADATA = json.load(open("../archive/metadata.json"))
ORIGINALDATA = pd.read_csv("../archive/trainer.csv")
SYNDATA1 = pd.read_csv("../archive/synthetic_trainer.csv")
SYNDATA2 = pd.read_csv("../archive/synthetic_copilot.csv")
SYNDATA3 = pd.read_csv("../archive/synthetic_claude.csv")
GASEDATA = pd.read_csv("GASE_dataset3.csv")
BATCHSIZE = 5
MODELS =("llama3.2",)
    
if __name__ == "__main__":
    gase = GASE(original=ORIGINALDATA,models=MODELS, data=(SYNDATA1, SYNDATA2, GASEDATA), metadata=METADATA, max_generations=5)
    gase.run()
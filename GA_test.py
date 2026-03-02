import os
os.environ['OLLAMA_NUM_PARALLEL']="2"
from genetic_algo import GASE, ALL
import pandas as pd
import numpy as np
import json

METADATA = json.load(open("../archive/metadata.json"))
ORIGINALDATA = pd.read_csv("test.csv")
SYNDATA1 = pd.read_csv("../archive/synthetic_trainer.csv")
SYNDATA2 = pd.read_csv("../archive/synthetic_copilot.csv")
SYNDATA3 = pd.read_csv("../archive/synthetic_claude.csv")
GASEDATA = pd.read_csv("GASE_dataset3.csv")
GASEDATA2 = pd.read_csv("GASE_dataset.csv")
GASEDATA3 = pd.read_csv("GASE_dataset2.csv")
BATCHSIZE = 5
MODELS =("llama3.2",)

# Custom encoder to handle NumPy types
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()  # Convert arrays to lists
        elif isinstance(obj, (np.integer, np.int_)):
            return int(obj)  # Convert NumPy integers to Python int
        elif isinstance(obj, (np.floating, np.float_)):
            return float(obj)  # Convert NumPy floats to Python float
        elif isinstance(obj, (np.bool_)):
            return bool(obj)  # Convert NumPy booleans to Python bool
        return super().default(obj)
    
if __name__ == "__main__":
    data = ORIGINALDATA.sample(1000)
    gase = GASE(original=data,models=MODELS, max_generations=100, mode=ALL)
    # gase.run()
    scoreDicts, score = gase.parallel_fitness()
    for i, dict in enumerate(scoreDicts):
        with open(f"eval{i}.json", "w") as f:
            json.dump(dict, f, cls=NumpyEncoder, indent=4)


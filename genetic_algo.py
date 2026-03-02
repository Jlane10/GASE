import os
# os.environ['MPLBACKEND'] = 'Agg'
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1" 
# os.environ["OPENBLAS_NUM_THREADS"] = "1"
# os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
# os.environ["NUMEXPR_NUM_THREADS"] = "1"

# import matplotlib
# matplotlib.use('Agg') 
# import matplotlib.pyplot as plt

import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from multiprocessing import cpu_count, freeze_support
import ollama
from dataclasses import dataclass, field
from typing import Tuple, Callable
import json
from tqdm import tqdm
from contextlib import contextmanager
import random
import math
import json
import logging
from formatting import recover_json, align_columns, align_categorical_vals, validate_output, format_constraints, get_ollama_schema
from metadata_generator import generate_metadata

METADATA = "../archive/metadata.json"
CORES = max(cpu_count() - 12, 4)
MAXPOP = CORES * 2
CROSSOVER = 10
MAXGEN = 10
STARTINGSIZE = 100
MUTATIONSIZE = 50
BATCHSIZE = 10
MAXITERATIONS = STARTINGSIZE / 2
BASETEMP = 0.6
FIDELITYCAP = 20
ALL = ["fidelity", "diversity", "utility", "privacy"]


def ratio(val1, val2, smooth = 0) -> float:
    return (min(val1, val2) + smooth) / (max(val1, val2) + smooth)

@contextmanager
def silence_all():
    """
    Context manager that suppresses stdout, stderr, and logging.
    """
    # 1. Save original streams
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    
    # 2. Open devnull
    devnull = open(os.devnull, 'w')
    
    # 3. Suppress Logging (Critical for ML libraries)
    previous_level = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    
    try:
        # Redirect streams
        sys.stdout = devnull
        sys.stderr = devnull
        yield
    finally:
        # Restore everything
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        logging.disable(previous_level)
        devnull.close()

"""Idea: using syneval as the fitness function, create a GA tool meant to be used with a generation model to optimize
data in accordance with the metrics.
1. Original idea in my head optmizes the solution, not the generation, so the model is only used for population instantiation
a. select subsets of data from original (high overlap), run the model to create synthetic subsets, then evaluate and cross
b. crossing will have to involve keeping track of original data subsets correlating to synthetic ones when combined,
fitness will be determined against these subsets
c. can either stop at full size, or continue until population fully evolves to one type (will need to consider specifics for this)
2. Maybe should be GAE (genetic algorithms + endosymbiosis) where mutation can also involve introducing new data, that can simply
augment itself into a chromasome (decide whether identical dataset size is needed)
a. May also try implementing a mutation that regenerates data if all possible initial data of an entry is low quality
3. End goal is to gurantee privacy (will remove all matching PII entries) while also consistently improving other metrics
4. Another possible functionality is if a user has multiple models, they can pass their own synthetic data in as the population
a. could provide a module that accepts as many models as the user provides, then uses each of them to create distinct individuals
b. will create a patchwork dataset that theoretically takes the best from each model

AFTER V1:
results: multiple model implementation is running on tabular data, scoring is purely based on averages, and converges to identical datasets
of the original top result or only slight combination
1. small models rarely produce rows with correct column correlations, limited row-wise crossover rarely improves data
2. mutation with same weak models appears to have no beneficial results when randomly swapping rows

plans:
1. move from average to custom weights (0.8 is good, diminishing returns as score increases) or simply require a minimum
2. crossover must be more robust, cannot limit to 10 per generation (maybe minimum cross -> 1/2 population)
3. purposeful evaluation on a row per row basis (not sure about this one)

initial_placeholder: will be going with truncation selection + uniform mating to preserve diversity
"""

# todo: Main GA loop: population initialization ->  LOOP [SynEval fitness -> crossover -> mutation (ignore for now)]
# population initialization: original data -> sectioning function -> model -> population data array
# SynEval fitness: function for original data mapping -> multithreaded SynEval object calling per individual -> regularization of output -> storage of scores
# crossover: function for handling combination based on scores (tournament, sus, or custom [handle overlap])

def synEval_call(synthetic: pd.DataFrame, original: pd.DataFrame, metadata: dict, mode: list = ["fidelity", "utility", "diversity", "privacy"]) -> dict:
        """TODO
        """
        # NEED BOTH METADATA AND ORIGINAL DATA (currently class attributes)
        try:
            from SynEval.run import SynEval
            metric = SynEval(synthetic, original, metadata)
            input_columns = metadata["utility"].get("input_columns", [])
            output_columns = metadata["utility"].get("output_columns", [])

            dict = {"fidelity": {}, "utility": {}, "diversity": {}, "privacy": {}}
            with silence_all():
                for m in mode:
                    if m == "fidelity":
                        dict[m] = metric.evaluate_fidelity()
                    elif m == "utility":
                        dict[m] = metric.evaluate_utility(input_columns, output_columns)
                    elif m == "diversity":
                        dict[m] = metric.evaluate_diversity()
                    elif m == "privacy":
                        dict[m] = metric.evaluate_privacy()
                    else:
                        print(f"invalid metric {m} passed in mode vector")
                return dict
        
            # NEED TO DETERMINE ALGORITHM FOR COMBINING WEIGHTS (later on can perform advanced metric specifics)
            # Main idea is to implement diminishing returns where 0.8 is the inflection point? Want to penalize overspecialization
            """
            Fidelity:
            Already using diagnostic/quality scores, seem to already be improving all fidelity scores
            overall fidelity scores already combine numerical metrics
            Diversity: 
            coverage scores good as is, maybe take overall coverage (average)
            - going deeper, maybe use specific numerical/categorical coverage scores
            penalize duplication in synthetic data (can perform relative calculation manually if original duplication is 0)
            Entropy ratio/score difference (not sure how important but should look into)
            text scores will have to be taken individually and combined, weight will be proportional to #text columns/total columns


            """
        except Exception as e:
            print(f"!!! WORKER ERROR: {e}", flush=True)
            return {}

def is_thinking_model(model_name: str) -> bool:
        """
        Detects if a model is a 'Reasoning/Thinking' model.
        Checks model name conventions and Ollama metadata.
        """
        # 1. Name Check (Fast)
        name_lower = model_name.lower()
        keywords = ['r1', 'deepseek-r1', 'cot', 'reasoning', 'thinking', 'gpt-oss']
        if any(k in name_lower for k in keywords):
            print(f"tagged {model_name} as thinking")
            return True

        # 2. Metadata Check (Slower, requires API call)
        try:
            info = ollama.show(model_name)
            # Check for <think> in the template
            if '<think>' in info.get('template', ''):
                print(f"tagged {model_name} as thinking")
                return True
            # Check family
            if 'deepseek-r1' in info.get('details', {}).get('family', ''):
                print(f"tagged {model_name} as thinking")
                return True
        except:
            pass
            
        print(f"tagged {model_name} as non-thinking")
        return False

@dataclass
class GASE():
    # model: function
    original: pd.DataFrame
    metadata: dict = field(default_factory=dict)
    mode: list = field(default_factory=lambda: ["fidelity"])
    models: Tuple[str, ...] = field(default_factory=tuple)
    functions: Tuple[Callable, ...] = field(default_factory=tuple)
    data: Tuple[pd.DataFrame, ...] = field(default_factory=tuple)
    starting_pop: int = 20
    starting_size: int = STARTINGSIZE
    batch_size: int = BATCHSIZE
    max_generations: int = MAXGEN
    population: np.ndarray = field(init=False)

    def __post_init__(self):
        # ollama model stuff
        if not self.metadata:
            self.metadata = generate_metadata(self.original)
        self.text_ratio = len(self.metadata.get("text_columns", [])) / len(self.metadata.get("columns", {}).keys())
        self.text_weight = min(self.text_ratio * 0.7, 0.5)
        self.json_schema: dict = get_ollama_schema(self.metadata)
        self.constraints = format_constraints(self.metadata)
        initial = []
        for i, func in enumerate(self.functions):
            try:
                if callable(func):
                     initial.append(self.generate_member_from_func(func))
                else:
                    print(f"noncallable function {i} passed, skipping")
            except Exception as e:
                print(f"failure in function {i} execution, error: {e}, skipping")
        for model in self.models:
            try:
                print(f"loading {model}")
                format = self.json_schema
                if is_thinking_model(model):
                    format = None
                initial.append(self.generate_member_from_model(model=model, format=format, rows=self.starting_size))
            except Exception as e:
                print(f"failure in model {model} execution, error: {e}, skipping")
        initial += self.data
        self.population = np.empty(len(initial), dtype=object)
        self.population[:] = initial

        # self.pop_init()
    
    def process_llm_output(self, output) -> pd.DataFrame:
        columns = list(self.original.columns)
        # ROBUST PARSING
        data = recover_json(output)
        
        # Extract list of rows
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict):
            # Try 'rows', 'data', or find the first list value
            rows = data.get("rows") or data.get("data") or next((v for v in data.values() if isinstance(v, list)), [])
        else:
            rows = []

        try:
            if not rows:
                return pd.DataFrame(columns=columns)

            # 5. ALIGNMENT
            new_df = pd.DataFrame(rows)
        except Exception as e:
            print(f"failure at conversion to dataframe {e}, skipping")
            return pd.DataFrame(columns=columns)
        new_df = align_columns(new_df, columns)
        new_df = align_categorical_vals(new_df, self.metadata)


        # 6. VALIDATION
        return validate_output(new_df, self.metadata)
    
    def generate_member_from_model(self, model: str, format: dict = None, rows: int = STARTINGSIZE, temperature: float = BASETEMP) -> pd.DataFrame:
        """generates specified length dataset from provided ollama model (must be pulled locally)

        Args:
            model (_type_): _description_

        Returns:
            pd.DataFrame: _description_
        """
    
        df_list = []
        total_rows = 0
        iterations = 0
        while (total_rows < rows and iterations < MAXITERATIONS):
            df = self.process_llm_output(self.generate_synthetic_data_local(model=model, format=format))
            total_rows += len(df)
            iterations += 1
            df_list.append(df)
            print("rows remaining:", rows - total_rows)
        df = pd.concat(df_list, ignore_index=True)
        
        # unload model from vram
        try:
            ollama.generate(model=model, prompt="", keep_alive=0)
            print("Ollama model unloaded from VRAM.")
        except:
            pass

        return df
    
    def generate_member_from_func(self, model: Callable) -> pd.DataFrame:
        """generates specified length dataset from provided model function

        Args:
            model (_type_): _description_

        Returns:
            pd.DataFrame: _description_
        """
    
        df_list = []
        total_rows = 0
        iterations = 0
        while (total_rows < self.starting_size and iterations < MAXITERATIONS):
            df = self.process_llm_output(model(self.original))
            total_rows += len(df)
            iterations += 1
            df_list.append(df)
            print("rows remaining:", self.starting_size - total_rows)
        df = pd.concat(df_list, ignore_index=True)
        
        # POSSIBLY NEED TO UNLOAD API SERVER STILL
        # try:
        #     ollama.generate(model="phi3", prompt="", keep_alive=0)
        #     print("Ollama model unloaded from VRAM.")
        # except:
        #     pass

        return df
        
    def pop_init(self):
        """Sets up the population and corresponding original data (currently just an even split)
        NEED AN EXPLICIT WAY FOR ROW # TO BE TRACKED FOR ORIGINAL DATA
        """

        split_data = np.array_split(self.data, self.starting_pop)
        # self.population = [self.model(original) for original in split_data]

        return
    
    def run(self):
        iterations = 0
        score = self.parallel_fitness(max_pop=MAXPOP)
        top_fidelity_index =np.argmax(score)
        top_fidelity = score[top_fidelity_index]
        
        for generation in range(self.max_generations):
            self.crossover(max(CROSSOVER, len(self.population)//2))
            _, score = self.parallel_fitness(max_pop=MAXPOP) # returns scores to be used in logging
            # self.mutation()

            max_score = np.max(score)
            print("Generation:", generation, "completed")
            print("Average population fitness:", np.mean(score), "Top population fitness:", max_score)

            if "fidelity" in self.mode and (max_score > top_fidelity + 0.005 or iterations == FIDELITYCAP):
                print("switching to utility validation")
                top_fidelity_index = np.argmax(score)
                top_fidelity = score[top_fidelity_index]
                self.mode = ["utility"]
                iterations = 0
            elif "utility" in self.mode and iterations == 3:
                print("switching to privacy validation")
                self.mode = ["privacy"]
                iterations = 0
            elif "privacy" in self.mode and iterations == 3:
                print("validation complete, moving back to fidelity")
                self.mode = ["fidelity"]
                iterations = 0
            iterations += 1


        print("Final Generation completed, returning highest fitness synthetic data")

        best = self.population[np.argsort(-score)[0]]
        best.to_csv("GASE_dataset3.csv", index=False)
        return best
    
    def parallel_fitness(self, max_pop=MAXPOP):
        """multiprocessing for SynEval, needs to pass population, original, and metadata to the call
        followed by culling of population based on scores
        """

        job_generator = Parallel(n_jobs=CORES, return_as="generator", backend="loky")(
            delayed(synEval_call)(
                synthetic,
                self.original,
                self.metadata,
                self.mode
            ) for synthetic in self.population
        )

        scoreDicts = [result for result in tqdm(job_generator, total=len(self.population), desc="Syneval Processes")]

        if "privacy" in self.mode:
            from SynEval.privacy import SequentialTextEvaluator

            if not hasattr(self, 'text_evaluator'):
                print("Loading Sequential Models (Main Process)...")
                self.text_evaluator = SequentialTextEvaluator(self.original, self.metadata)
            print("Beginning Sequential step:")
            for (results, synthetic) in tqdm(zip(scoreDicts, self.population), total=len(scoreDicts), desc="sequential step"):
                output = self.text_evaluator.evaluate_synthetic(synthetic)
                results.update(output)

        score = np.array([self.synEval_score(scores) for scores in scoreDicts], dtype=float)

        cull_idx = np.argsort(-score)[:max_pop]
        if max_pop < len(self.population):
            self.population = self.population[cull_idx]
            score = score[cull_idx]

        return scoreDicts, score
    
    def synEval_score(self, scoreDict: dict):
        # should the text score to tabular score just be the actual column ratio? or value text more
        # start with ratio

        # Preliminary naive data conversions for proof-of-concept
        count = 0
        fidelity_final = 0
        diversity_final = 0
        utility_final = 0
        privacy_final = 0
        
        if "fidelity" in self.mode:
            count += 1
            # fidelity
            fidelity_diagnostic = scoreDict["fidelity"].get("diagnostic", {}).get("Overall", {}).get("score", 0)
            fidelity_quality = scoreDict["fidelity"].get("quality", {}).get("Overall", {}).get("score", 0)
            if fidelity_quality == None:
                fidelity_quality = 0

            # text metrics
            fidelity_text = scoreDict["fidelity"].get("text", {})

            fidelityText_len_mean = 0
            fidelityText_len_std = 0
            fidelityText_count_mean = 0
            fidelityText_count_std = 0

            fidelityText_sentiment_mean = 0
            fidelityText_sentiment_std = 0
            keys = fidelity_text.keys()

            fidelity_text_mean = 0

            if self.text_ratio:
                for col in keys:
                    dict = fidelity_text[col]
                    fidelityText_len_mean += ratio(dict.get("length_stats", {}).get("original_mean", 0), dict.get("length_stats", {}).get("synthetic_mean", 0))
                    fidelityText_len_std += ratio(dict.get("length_stats", {}).get("original_std", 0), dict.get("length_stats", {}).get("synthetic_std", 0))

                    fidelityText_count_mean += ratio(dict.get("word_count_stats", {}).get("original_mean", 0), dict.get("word_count_stats", {}).get("synthetic_mean", 0))
                    fidelityText_count_std += ratio(dict.get("word_count_stats", {}).get("original_std", 0), dict.get("word_count_stats", {}).get("synthetic_std", 0))

                    fidelityText_sentiment_mean += ratio(dict.get("sentiment_analysis", {}).get("original_mean", 0) + 1, dict.get("sentiment_analysis", {}).get("synthetic_mean", 0) + 1)
                    fidelityText_sentiment_std += ratio(dict.get("sentiment_analysis", {}).get("original_std", 0), dict.get("sentiment_analysis", {}).get("synthetic_std", 0))
                
                fidelity_text_mean = (fidelityText_len_mean + fidelityText_len_std + fidelityText_count_mean + fidelityText_count_std + fidelityText_sentiment_mean + fidelityText_sentiment_std) / (6 * len(keys))

            fidelity_final = self.text_weight * fidelity_text_mean + (1 - self.text_weight) * ((fidelity_diagnostic + fidelity_quality) / 2)

        if "diversity" in self.mode:
            count += 1
            # diversity
            tabular_diversity = scoreDict["diversity"].get("tabular_diversity", {})
            diversity_coverage = np.array([tabular_diversity.get(key, 0) for key in tabular_diversity.get("coverage", {}).keys()]).mean()
            diversity_syn_dupe_ratio = tabular_diversity.get("uniqueness", {}).get("synthetic_duplicate_ratio", 0)
            diversity_orig_dupe_ratio = tabular_diversity.get("uniqueness", {}).get("original_duplicate_ratio", 0)

            jeffrey_prior = 0.5 / self.starting_size # jeffrey's smoothing ratio for 0 cases
            num = min(diversity_syn_dupe_ratio, diversity_orig_dupe_ratio) + jeffrey_prior
            denom = max(diversity_syn_dupe_ratio, diversity_orig_dupe_ratio) + jeffrey_prior
            diversity_uniqueness = num / denom # score is based around distance from ratio match

            diversity_entropy = tabular_diversity.get("entropy_metrics", {}).get("dataset_entropy", {}).get("entropy_ratio", 0)
            if diversity_entropy > 1:
                diversity_entropy = 1 / diversity_entropy

            diversity_final = (diversity_coverage + diversity_uniqueness + diversity_entropy) / 3
        
        if "utility" in self.mode:
            count += 1
            # utility
            utility_real = scoreDict["utility"].get("real_data_model", {})
            utility_syn = scoreDict["utility"].get("synthetic_data_model", {})

            # SYNEVAL HAS NO REGRESSION UTILITY IMPLEMENTATION
            # if scoreDict["utility"].get("task_type", "") == "classification" or scoreDict["utility"].get("task_type", "") == "text_classification":
            utility_real_acc = utility_real.get("accuracy", 0)
            utility_syn_acc = utility_syn.get("accuracy", 0)
            utility_acc_ratio = min(utility_real_acc, utility_syn_acc) / max(utility_real_acc, utility_syn_acc)

            # using macro avg for now, but should compare results with micro
            utility_real_f1 = utility_real.get("macro avg", {}).get("f1-score", 0)
            utility_syn_f1 = utility_syn.get("macro avg", {}).get("f1-score", 0)
            utility_f1_ratio = min(utility_real_f1, utility_syn_f1) / max(utility_real_f1, utility_syn_f1)

            utility_final = utility_f1_ratio


        if "privacy" in self.mode:
            count += 1
            # privacy
            privacy = scoreDict.get("privacy", {})
            privacy_matches = privacy.get("exact_matches", {}).get("exact_match_percentage", 100) / 100
            privacy_mia_auc = privacy.get("membership_inference", {}).get("mia_auc_score", 1)
            # privacy_anon_risk = privacy.get("anonymeter", {}).get("overall_risk", {}).get("risk_score", 1)
            privacy_anon_inf = 0
            for col in privacy.get("anonymeter", {}).get("inference", []):
                privacy_anon_inf += col.get("risk", 1)
            privacy_anon_inf /= len(self.metadata["columns"])
            print("privacy_anon_inf:", privacy_anon_inf)
            print(privacy_matches)
            print(privacy_mia_auc)
            print("text_ratio:", self.text_ratio)


            # privacy text
            privacy_text_mean = 0
            if self.text_ratio:
                privacy_NER = privacy.get("named_entities", {}).get("overlap", {}).get("overlap_percentage", 100) / 100
                privacy_nom = privacy.get("nominal_mentions", {}).get("overlap", {}).get("overlap_percentage", 100) / 100
                privacy_style_orig = privacy.get("stylistic_outliers", {}).get("original", {}).get("outlier_percentage", 0)
                privacy_style_syn = privacy.get("stylistic_outliers", {}).get("synthetic", {}).get("outlier_percentage", 100)
                privacy_style = ratio(privacy_style_orig, privacy_style_syn)

                privacy_text_mean = (privacy_NER + privacy_nom + privacy_style) / 3

            privacy_final = self.text_weight * privacy_text_mean + (1 - self.text_weight) * (1 - privacy_matches) * (((1 - privacy_mia_auc) + (1 - privacy_anon_inf)) / 2)


        return (fidelity_final + diversity_final + utility_final + privacy_final) / count

    
    def crossover(self, cross_amount=10):
        """crossover static amount of times
        """

        def weighted_crossover(parents, weights):
            """
            parents: list of DataFrames [df1, df2, ...]
            weights: list of probabilities [0.8, 0.2]
            """
            n_samples = [int(w * len(parent)) for w, parent in zip(weights, parents)]
            
            parts = []
            for i, df in enumerate(parents):
                sample = df.sample(n=n_samples[i], replace=False) 
                parts.append(sample)
            
            child = pd.concat(parts).sample(frac=1).reset_index(drop=True)
            return child

        def generate_crossover_plan(survivors, num_children=10):
            """
            Generates a list of crossover 'recipes' based on the surviving population.
            """
            plan = []
            num_survivors = len(survivors)
            indices = range(num_survivors)

            for i in range(num_children):
                strategy_roll = i % 4 
                
                if strategy_roll == 0:
                    parents = random.sample(indices, 2)
                    weights = [0.5, 0.5]
                    
                elif strategy_roll == 1:
                    parents = random.sample(indices, 2)
                    weights = [0.8, 0.2] 
                    
                elif strategy_roll == 2 and num_survivors >= 3:
                    parents = random.sample(indices, 3)
                    weights = [0.33, 0.33, 0.34]
                
                else:
                    n_parents = random.randint(2, min(4, num_survivors))
                    parents = random.sample(indices, n_parents)
                    
                    # Dirichlet distribution creates random weights that sum to 1.0
                    weights = np.random.dirichlet(np.ones(n_parents)).tolist()
                    weights = [round(w, 2) for w in weights]

                plan.append({
                    'parents': [survivors[p] for p in parents],
                    'weights': weights
                })
            
            return plan
        
        children = [weighted_crossover(recipe["parents"], recipe["weights"]) for recipe in generate_crossover_plan(self.population, cross_amount)]
        nd_children = np.empty(len(children), dtype=object)
        nd_children[:] = children
        self.population = np.concatenate((self.population, nd_children))

        return
    
    def mutation(self):
        """TODO
        Plan is to retrigger the llms used for initial population with some novel version of original data,
        then randomly replace rows
        """

        if np.random.rand() < 0.1:
            print("triggering mutation event:")
            # 1. PRE-FLIGHT: Clear VRAM so Ollama can fit
            try:
                import torch
                import gc
                if hasattr(self, 'text_evaluator'):
                    del self.text_evaluator
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                    gc.collect()
                random_model = self.models[np.random.randint(0, len(self.models))]
                format = self.json_schema
                if is_thinking_model(random_model):
                    format = None
                new_rows: pd.DataFrame = self.generate_member_from_model(random_model, format=format, rows=MUTATIONSIZE, temperature=0.9)
                indices = np.random.randint(0, len(self.population), size=len(new_rows))
                for i in range(len(new_rows)):
                    target_df = self.population[indices[i]]
                    row_idx = np.random.randint(0, len(target_df))
                    target_df.iloc[row_idx] = new_rows.iloc[i]
            except Exception as e:
                print(f"mutation error {e}, skipping mutation")
    
    def generate_synthetic_data_local(
        self, 
        num_rows: int = BATCHSIZE,
        model: str = "phi3",
        format: dict = None,
        temperature: float = BASETEMP
    ) -> pd.DataFrame:

        # import torch
        # import gc

        columns = list(self.original.columns)
        # 1. Get a Better Sample (Randomize it)
        # Don't just take head(3). Take 3 random rows so the model sees variety.
        sample_rows = 15
        sample_csv = self.original.sample(sample_rows).to_string(index=False)
        row_tokens = len(sample_csv) / sample_rows
        ctx = 8192
        if format:
            ctx /= 2

        # Get strict data types to allow model to understand constraints
        

        system_prompt = f"""
        You are a synthetic data generator.
        Generate rows of data that strictly follow the schema rules below.

        STRICT SCHEMA RULES (You MUST follow these):
        {self.constraints}

        FORMATTING RULES:
        1. Output valid JSON only: {{ "rows": [...] }}
        2. Do NOT output markdown blocks or conversational text.
        3. No Nulls or NaNs.
        """

        prompt = f"""
        Analyze the following Reference Data samples to understand the value distributions, numerical ranges, and column correlations.

        Reference Data:
        {sample_csv}

        Task: Generate {num_rows} NEW rows that statistically resemble this reference data.
        - Maintain the same scale for numerical values (e.g. do not produce 9-digit numbers if the sample only has 5-digit numbers).
        - Maintain the implied relationships between columns visible in the sample.
        """

        try:
            response = ollama.generate(
                model=model, 
                system=system_prompt,
                prompt=prompt, 
                format=format,
                options={
                    # 'num_predict': row_tokens * (self.batch_size + 1),
                    'temperature': temperature,
                    'top_p': 0.9,
                    'num_ctx': ctx,
                }
            )
            
            return response['response']

        except Exception as e:
            print(f"Generation Error: {e}")




if __name__ == "__main__":
    freeze_support()
    original_data = pd.read_csv("../archive/trainer.csv")
    syn_data1 = pd.read_csv("../archive/synthetic_trainer.csv")
    syn_data2 = pd.read_csv("../archive/synthetic_copilot.csv")
    syn_data3 = pd.read_csv("../archive/synthetic_claude.csv")
    with open(METADATA) as f:
        metadata = json.load(f)

    print("finished dataset loading")
    gase = GASE(original=original_data, models=("phi3",), data=(syn_data1, syn_data2, syn_data3), metadata=metadata)
    # gase.run()
    print(gase.generate_member_from_model(num_rows=10, model="phi3"))
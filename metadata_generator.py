import pandas as pd
import json
import numpy as np
import sys

def generate_metadata(df, target_column=None, cat_threshold=50, cat_ratio=0.05):
    """
    Generates a JSON metadata file for a given CSV dataset based on specific formatting rules.
    """
    
    # Rule 5: Default the target column to the last column if not specified by the user
    if target_column is None:
        target_column = df.columns[-1]
        
    metadata = {
        "columns": {},
        "text_columns": [],
        "utility": {
            "input_columns": [col for col in df.columns if col != target_column],
            "output_columns": [target_column]
        }
    }
    
    for col in df.columns:
        col_info = {}
        col_series = df[col].dropna() # Drop NaNs for accurate type and unique value checking
        
        # Rule 6: Heuristic to determine column type
        is_numeric = pd.api.types.is_numeric_dtype(col_series)
        n_unique = col_series.nunique()
        total_rows = len(col_series)
        
        # Exception: Check if a numeric column is actually a low-cardinality category (like binary 0/1 target)
        if is_numeric and n_unique <= 5: 
            col_info["sdtype"] = "categorical"
            col_info["values"] = col_series.unique().tolist()
            
        elif is_numeric:
            col_info["sdtype"] = "numerical"
            # Rule 1: Flag uint if the numerical value cannot be negative
            if (col_series >= 0).all():
                col_info["ntype"] = "uint"
                
        elif pd.api.types.is_bool_dtype(col_series):
            col_info["sdtype"] = "categorical"
            col_info["values"] = [True, False]
            
        else:
            # Rule 6: Differentiate text and categorical
            if n_unique <= cat_threshold or (total_rows > 0 and (n_unique / total_rows) < cat_ratio):
                col_info["sdtype"] = "categorical"
                # Convert to standard Python list for JSON serialization
                col_info["values"] = col_series.unique().tolist()
            else:
                col_info["sdtype"] = "text"
                # Rule 3: Compile text columns in a separate key
                metadata["text_columns"].append(col)
                # Rule 2: No "values" key for text columns
        
        # Rule 4: PII is completely omitted
        metadata["columns"][col] = col_info
        
    # Clean up the text_columns key if it's empty to keep the JSON tidy
    if not metadata["text_columns"]:
        del metadata["text_columns"]
        
    return metadata

# Example Usage:
if __name__ == "__main__":
    options = sys.argv[1:]
    if len(options) != 2:
        print("invalid # of options (not 2)")
        exit()
    # You can test it by pointing it to your local dataset
    df = pd.read_csv(options[0])
    outfilePath = options[1]
    metadata = generate_metadata(df, target_column="income_>50K")
    # Write to file
    with open(outfilePath, 'w') as f:
        json.dump(metadata, f, indent=2)
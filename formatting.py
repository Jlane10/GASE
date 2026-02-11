import pandas as pd
import re
import json

BATCHSIZE = 5

def format_constraints(metadata_json):
    """
    Converts the metadata JSON into a strict text schema for the LLM.
    """
    constraints = []
    
    for col_name, info in metadata_json['columns'].items():
        # Handle Categorical Columns (The most important part!)
        if info['sdtype'] == 'categorical' and 'values' in info:
            # Join options with pipes or commas
            options = ", ".join([str(v) for v in info['values']])
            constraints.append(f"- Column '{col_name}' allowed values: [{options}]")
            
        # Handle Numerical Columns
        elif info['sdtype'] == 'numerical':
            constraints.append(f"- Column '{col_name}' must be type {info['ntype']}.")
            
    return "\n".join(constraints)


def align_columns(synthetic_df: pd.DataFrame, original_columns: list) -> pd.DataFrame:
    """
    Renames and aligns columns. 
    Coalesces split columns (e.g. 'hours-per-week' and 'hours_per_week').
    """
    def get_fingerprint(col_name):
        return re.sub(r'[^a-z0-9]', '', str(col_name).lower())

    # Create the result container
    aligned_df = pd.DataFrame(index=synthetic_df.index)
    
    for target_col in original_columns:
        target_fp = get_fingerprint(target_col)
        
        # Find all columns in the synthetic data that match this fingerprint
        matching_cols = [
            col for col in synthetic_df.columns 
            if get_fingerprint(col) == target_fp
        ]
        
        if not matching_cols:
            aligned_df[target_col] = None
        elif len(matching_cols) == 1:
            aligned_df[target_col] = synthetic_df[matching_cols[0]]
        else:
            # Merge split columns
            # 'bfill' ensures if col A is NaN but col B has data, we keep data.
            # We explicitly infer objects to prevent type errors during fill
            combined = synthetic_df[matching_cols].bfill(axis=1).iloc[:, 0]
            aligned_df[target_col] = combined

    return aligned_df


def recover_json(raw_content):
    """
    attempts to find useable json formatting in proper and improper llm output
    outputs dictionary if json found
    """
    try:
        return json.loads(raw_content)
    except json.JSONDecodeError:
        print("JSON ERROR")
        print(raw_content)
        matches = re.findall(r'\{[^{}]*\}', raw_content)
        if matches:
            fixed_json = f'{{"rows": [{",".join(matches)}]}}'
            try:
                return json.loads(fixed_json)
            except:
                print("JSON STILL BROKEN AFTER REPAIR")
                return {} # Failed repair
        else:
            print("NO JSON MATCHES")
            return {}


def align_categorical_vals(df: pd.DataFrame, metadata_json: dict) -> pd.DataFrame:
    """
    Attempts to map fuzzy values back to the allowed metadata list.
    Example: Maps 'Puerto Rico' -> 'Puerto-Rico', 'Private Sector' -> 'Private'
    """
    import difflib
    try:
        df = df.copy()
        
        for col, info in metadata_json['columns'].items():
            if col not in df.columns or info['sdtype'] != 'categorical':
                continue
                
            allowed_values = info['values']
            # Create a lowercase map for exact case-insensitive matching first
            lower_map = {str(v).lower(): v for v in allowed_values}
            
            def fix_value(val):
                if pd.isna(val): return val
                s_val = str(val).strip()
                
                # 1. Exact Match
                if s_val in allowed_values:
                    return s_val
                    
                # 2. Case-insensitive Match
                if s_val.lower() in lower_map:
                    return lower_map[s_val.lower()]
                
                # 3. Fuzzy Match (e.g. 'Puerto Rico' -> 'Puerto-Rico')
                # get_close_matches returns a list, we take the top 1 if robust enough
                matches = difflib.get_close_matches(s_val, [str(v) for v in allowed_values], n=1, cutoff=0.8)
                if matches:
                    return matches[0]
                
                return val # Return original (will be dropped by validator later)

            df[col] = df[col].apply(fix_value)
            
        return df
    except Exception as e:
        print(f"error: {e} in categorical alignment")
        return df


def validate_output(df: pd.DataFrame, metadata_json: dict) -> pd.DataFrame:
    """
    Strictly validates rows against metadata constraints.
    Drops any row that contains an invalid categorical value or out-of-bounds number.
    """
    if df.empty:
        return df

    # We will build a boolean mask (True = Keep, False = Drop)
    # Start with all True
    keep_mask = pd.Series(True, index=df.index)
    original_length = len(df)
    print("original length:", original_length)
    df = df.drop_duplicates()

    if len(df) < original_length:
        print("removed", original_length - len(df), "duplicates")

    for col, info in metadata_json['columns'].items():
        if col not in df.columns:
            continue
            
        # 1. Validate Categorical Columns
        if info['sdtype'] == 'categorical' and 'values' in info:
            allowed_values = set(info['values'])
            
            # Check if value is in allowed list
            # We use map instead of isin to handle potential type mismatches (str vs int) better
            is_valid = df[col].astype(str).isin([str(v) for v in allowed_values])
            
            # Debug: Print what we are dropping
            invalid_count = (~is_valid).sum()
            if invalid_count > 0:
                print(f"   -> Dropping {invalid_count} rows due to invalid '{col}'")
            
            keep_mask = keep_mask & is_valid

        # 2. Validate Numerical Columns (Basic sanity checks)
        elif info['sdtype'] == 'numerical':
            # Check if it can be numeric (not "ten" or "N/A")
            is_numeric = pd.to_numeric(df[col], errors='coerce').notna()
            
            # Optional: Add specific bounds if you know them
            # e.g., age must be > 0
            # if col == 'age':
            #     is_numeric = is_numeric & (pd.to_numeric(df[col], errors='coerce') > 0)
                
            keep_mask = keep_mask & is_numeric

    # Apply the mask
    clean_df = df[keep_mask].copy()
    
    # Fix Types: Enforce numerical types on numerical columns
    # (LLMs often output strings "40" instead of int 40)
    for col, info in metadata_json['columns'].items():
        if col in clean_df.columns and info['sdtype'] == 'numerical':
            clean_df[col] = pd.to_numeric(clean_df[col], errors='coerce')
    
    print("final length:", len(clean_df))
    return clean_df


def get_ollama_schema(metadata: dict) -> dict:
    """
    Converts your custom metadata into an official JSON Schema 
    enforcing specific categorical values (Enums).
    """
    properties = {}
    required_fields = []

    for col, info in metadata['columns'].items():
        required_fields.append(col)
        
        # Map Categorical -> String with Enums
        if info['sdtype'] == 'categorical':
            field_schema = {
                "type": "string",
            }
            # STRICTEST RULE: Enforce allowed values if they exist
            if 'values' in info:
                field_schema["enum"] = [str(v) for v in info['values']]
            
            properties[col] = field_schema

        # Map Numerical -> Number or Integer
        elif info['sdtype'] == 'numerical':
            # You can check if data is strictly int or float here if you want
            properties[col] = {
                "type": "number" 
            }
        
        # Map Boolean/Other
        elif info['sdtype'] == 'boolean':
            properties[col] = {"type": "boolean"}
        else:
            properties[col] = {"type": "string"}

    # We want the LLM to output an OBJECT containing a LIST of rows
    # { "rows": [ {row1}, {row2} ] }
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": properties,
                    "required": required_fields
                }
            }
        },
        "required": ["rows"]
    }
    
    return schema
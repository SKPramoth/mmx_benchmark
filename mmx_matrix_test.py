# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 13:23:19 2026

@author: ArnavSingh
"""

import numpy as np
import pandas as pd

def generate_hcp_promo_data(
    num_hcps=5,
    num_months=24,
    num_channels=5,
    random_seed=42
):
    np.random.seed(random_seed)

    # Generate IDs
    hcp_ids = [f"HCP_{i+1}" for i in range(num_hcps)]
    months = pd.date_range(start="2024-01-01", periods=num_months, freq="MS")
    channels = [f"Channel_{i+1}" for i in range(num_channels)]

    # Create full grid
    index = pd.MultiIndex.from_product(
        [hcp_ids, months],
        names=["hcp_id", "month"]
    )

    df = pd.DataFrame(index=index).reset_index()

    # --- Generate channel promotional activities ---
    # Example: number of touches (calls, emails, etc.)
    for channel in channels:
        df[channel] = np.random.poisson(lam=3, size=len(df))

    # --- Assign channel effectiveness weights ---
    # These simulate true impact coefficients
    channel_weights = {
        channel: np.random.uniform(0.5, 2.0)
        for channel in channels
    }

    # --- Generate HCP baseline sales potential ---
    hcp_baseline = {
        hcp: np.random.uniform(50, 200)
        for hcp in hcp_ids
    }

    df["baseline_sales"] = df["hcp_id"].map(hcp_baseline)

    # --- Calculate promotional impact ---
    df["promo_impact"] = 0

    for channel in channels:
        df["promo_impact"] += df[channel] * channel_weights[channel]

    # --- Add noise ---
    noise = np.random.normal(0, 10, size=len(df))

    # --- Final Sales ---
    df["sales"] = df["baseline_sales"] + df["promo_impact"] + noise

    # Clean up
    df = df.sort_values(["hcp_id", "month"]).reset_index(drop=True)

    return df, channel_weights


# Example usage
if __name__ == "__main__":
    df, weights = generate_hcp_promo_data(
        num_hcps=100000,
        num_months=24,
        num_channels=4
    )

    print("Channel True Weights (Impact Strength):")
    print(weights)
    print("\nSample Data:")
    print(df.head())
    #%%
    df["coef_channe_1"] = .3
    df.info()
    
#%%


# def get_impact_national_lvl(Activity, month_index = 1):
#     ''' DocString '''
#     #Create a Matrix 


import numpy as np

def generate_matrix(a, n=4):
    """
    Vectorized generation of the upper triangular matrix:
    
    [1  a  a^2  a^3 ...]
    [0  1   a   a^2 ...]
    [0  0   1    a  ...]
    ...
    """
    # Create index grid
    i, j = np.indices((n, n))
    
    # Compute powers only where j >= i (upper triangular)
    M = np.where(j >= i, a ** (j - i), 0)
    
    return M

#%%

a=.5
adstock_matrix = generate_matrix(a, 24)


#%%

import time 
# start_time = time.perf_counter()

hcp_activity = df.pivot(index="hcp_id", columns='month', values='Channel_1')
hcp_activity_np = hcp_activity.to_numpy()
hcp_activity_np_wt = hcp_activity_np/hcp_activity_np.sum()

start_time = time.perf_counter()
National_Activity = 1000
decompased_hcp_activity = National_Activity*hcp_activity_np_wt
decompased_hcp_activity_adsticked = np.dot(decompased_hcp_activity,adstock_matrix)
print(decompased_hcp_activity_adsticked)
#%%
impactables = .3 * np.log(1+decompased_hcp_activity_adsticked)  
impactables_month = np.sum(impactables, axis =0)
impactables_national = impactables_month.sum()

end_time = time.perf_counter()

elapsed_time = end_time - start_time
print(f"Execution time: {elapsed_time:.4f} seconds")


    
    
    
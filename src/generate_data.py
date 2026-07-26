"""
generate_data.py
Generates a realistic multi-variate housing dataset for the price-prediction
pipeline. Built synthetically (numpy) so the project has no external
download dependency, but every feature/relationship is modeled after real
housing-price drivers (area, rooms, age, location quality, amenities, etc.)
so the downstream EDA / feature-engineering / modeling steps behave exactly
like they would on a real-world dataset (Kaggle House Prices / Ames-style).
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 620  # 500+ records requirement


def generate_housing_data(n=N):
    # --- Core numeric features ---
    area_sqft = RNG.normal(1750, 650, n).clip(400, 5500)
    bedrooms = RNG.integers(1, 6, n)
    bathrooms = RNG.integers(1, 4, n)
    floors = RNG.choice([1, 1.5, 2, 2.5, 3], n, p=[0.35, 0.1, 0.35, 0.1, 0.1])
    age_years = RNG.integers(0, 60, n)
    garage_spaces = RNG.integers(0, 3, n)
    lot_size = area_sqft * RNG.uniform(1.1, 2.8, n)
    distance_to_city_km = RNG.exponential(8, n).clip(0.5, 45)
    school_rating = RNG.integers(1, 11, n)
    crime_index = RNG.uniform(0, 10, n)
    renovation_years_ago = np.where(
        RNG.random(n) < 0.4, RNG.integers(0, 20, n), age_years
    )

    # --- Categorical features ---
    neighborhood = RNG.choice(
        ["Downtown", "Suburban", "Rural", "Waterfront", "Industrial-adjacent"],
        n, p=[0.25, 0.35, 0.15, 0.15, 0.10]
    )
    condition = RNG.choice(
        ["Excellent", "Good", "Fair", "Poor"], n, p=[0.2, 0.45, 0.25, 0.10]
    )
    has_basement = RNG.choice(["Yes", "No"], n, p=[0.55, 0.45])
    heating_type = RNG.choice(["Gas", "Electric", "Solar", "None"], n, p=[0.5, 0.35, 0.1, 0.05])

    # --- A few extra numeric/boolean amenity features to cross 15+ features ---
    has_pool = RNG.choice([0, 1], n, p=[0.85, 0.15])
    has_garden = RNG.choice([0, 1], n, p=[0.4, 0.6])
    num_bathrooms_upgraded = RNG.integers(0, bathrooms + 1)

    # --- Neighborhood / condition price multipliers (ground truth signal) ---
    neigh_mult = pd.Series(neighborhood).map({
        "Downtown": 1.35, "Waterfront": 1.55, "Suburban": 1.05,
        "Rural": 0.75, "Industrial-adjacent": 0.70
    }).values
    cond_mult = pd.Series(condition).map({
        "Excellent": 1.25, "Good": 1.05, "Fair": 0.9, "Poor": 0.7
    }).values

    # --- Ground-truth price formula + noise (creates realistic, learnable signal) ---
    base_price = (
        area_sqft * 118
        + bedrooms * 4200
        + bathrooms * 6100
        + garage_spaces * 3800
        + school_rating * 2600
        - age_years * 950
        - crime_index * 2100
        - distance_to_city_km * 1100
        + has_pool * 9500
        + has_garden * 2200
        + (has_basement == "Yes") * 6800
        + lot_size * 6.5
    )
    price = base_price * neigh_mult * cond_mult
    price = price * RNG.normal(1.0, 0.08, n)  # market noise
    price = price.clip(35000, None)

    # --- Inject a handful of outliers on purpose (project claims outlier detection) ---
    outlier_idx = RNG.choice(n, size=max(8, int(0.015 * n)), replace=False)
    price[outlier_idx] *= RNG.uniform(2.2, 3.5, len(outlier_idx))

    # --- Inject a few missing values (realistic messiness) ---
    df = pd.DataFrame({
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "floors": floors,
        "age_years": age_years,
        "garage_spaces": garage_spaces,
        "lot_size": lot_size,
        "distance_to_city_km": distance_to_city_km,
        "school_rating": school_rating,
        "crime_index": crime_index,
        "renovation_years_ago": renovation_years_ago,
        "neighborhood": neighborhood,
        "condition": condition,
        "has_basement": has_basement,
        "heating_type": heating_type,
        "has_pool": has_pool,
        "has_garden": has_garden,
        "bathrooms_upgraded": num_bathrooms_upgraded,
        "price": price,
    })

    miss_idx = RNG.choice(n, size=int(0.02 * n), replace=False)
    df.loc[miss_idx, "school_rating"] = np.nan

    return df


if __name__ == "__main__":
    data = generate_housing_data()
    data.to_csv("data/housing_data.csv", index=False)
    print(f"Generated {len(data)} rows x {data.shape[1]} columns -> data/housing_data.csv")

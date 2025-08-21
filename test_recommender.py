# test_recommender.py
import pandas as pd
import pytest
from recommender import apply_weights, recommend_phone

# Sample dataset
features = ["price", "brand_name", "ram_capacity"]
weights = {"price": 2, "brand_name": 1, "ram_capacity": 3}
target = "model"

@pytest.fixture
def sample_data():
    df = pd.DataFrame({
        "model": ["PhoneA", "PhoneB", "PhoneC"],
        "price": [10000, 20000, 30000],
        "brand_name": [0, 0, 0],  # Encoded single brand
        "ram_capacity": [4, 6, 8]
    })
    return df


def test_apply_weights_basic(sample_data):
    weighted = apply_weights(sample_data[features], weights)
    # White-box test (Loop testing & Data flow correctness)
    assert (weighted["price"] == sample_data["price"] * 2).all()
    assert (weighted["ram_capacity"] == sample_data["ram_capacity"] * 3).all()


def test_recommend_exact_match(sample_data):
    # Input matches PhoneB exactly
    input_df = pd.DataFrame([{
        "price": 20000, "brand_name": 0, "ram_capacity": 6
    }])
    model = recommend_phone(input_df, sample_data, sample_data, features, weights, target)
    assert model == "PhoneB"


def test_recommend_closest_match(sample_data):
    # Input is closer to PhoneC
    input_df = pd.DataFrame([{
        "price": 29000, "brand_name": 0, "ram_capacity": 8
    }])
    model = recommend_phone(input_df, sample_data, sample_data, features, weights, target)
    assert model == "PhoneC"


def test_empty_brand(sample_data):
    # Black-box test: Brand filter leads to no match
    input_df = pd.DataFrame([{
        "price": 15000, "brand_name": 99, "ram_capacity": 6
    }])
    model = recommend_phone(input_df, sample_data, sample_data, features, weights, target)
    assert model is None


def test_boundary_value_analysis(sample_data):
    # BVA: test min price
    input_df = pd.DataFrame([{
        "price": 10000, "brand_name": 0, "ram_capacity": 4
    }])
    model = recommend_phone(input_df, sample_data, sample_data, features, weights, target)
    assert model == "PhoneA"

    # BVA: test max price
    input_df = pd.DataFrame([{
        "price": 30000, "brand_name": 0, "ram_capacity": 8
    }])
    model = recommend_phone(input_df, sample_data, sample_data, features, weights, target)
    assert model == "PhoneC"


def test_equivalence_partitioning(sample_data):
    # Valid input
    valid_input = pd.DataFrame([{"price": 20000, "brand_name": 0, "ram_capacity": 6}])
    assert recommend_phone(valid_input, sample_data, sample_data, features, weights, target) == "PhoneB"

    # Invalid input (negative price)
    invalid_input = pd.DataFrame([{"price": -5000, "brand_name": 0, "ram_capacity": 4}])
    result = recommend_phone(invalid_input, sample_data, sample_data, features, weights, target)
    assert result in ["PhoneA", "PhoneB", "PhoneC"]  # handled gracefully


def test_error_guessing(sample_data):
    # Missing column
    bad_input = pd.DataFrame([{"price": 15000, "brand_name": 0}])
    with pytest.raises(KeyError):
        recommend_phone(bad_input, sample_data, sample_data, features, weights, target)

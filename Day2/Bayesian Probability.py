from turtle import lt

import numpy as np

def calculate_disease_probability():
    """
    Demonstrates Conditional Probability using Bayes' Theorem.
    Scenario: A patient tests positive for a rare disease.
    """
    
    # --- STEP 1: Define the Prior Probability (Prevalence) ---
    # The probability of a random person actually having the disease (1%)
    p_disease = 0.01  
    # The probability of not having the disease (99%)
    p_no_disease = 1 - p_disease
    
    # --- STEP 2: Define Test Accuracy (Evidence) ---
    # Sensitivity (True Positive Rate): Probability of testing positive IF you have the disease
    p_positive_given_disease = 0.95  
    # Specificity (True Negative Rate): Probability of testing negative IF you are healthy
    # False Positive Rate: 1 - Specificity (e.g., 5% chance of a healthy person testing positive)
    p_positive_given_no_disease = 0.05 
    
    # --- STEP 3: Total Probability of a Positive Test ---
    # We must account for both True Positives (from sick people) 
    # and False Positives (from healthy people)
    p_positive = (p_positive_given_disease * p_disease) + \
                 (p_positive_given_no_disease * p_no_disease)
    
    # --- STEP 4: Bayes' Theorem Calculation ---
    # We want P(Disease | Positive), which is:
    # (True Positives) / (Total Positive Tests)
    p_disease_given_positive = (p_positive_given_disease * p_disease) / p_positive
        
    return p_disease_given_positive

# Execute the function
prob = calculate_disease_probability()

# Output the results
print(f"--- Conditional Probability Analysis ---")
print(f"Given a 1% prevalence and 95% test sensitivity:")
print(f"Probability of actually having the disease given a positive test: {prob:.2%}")
print(f"Analysis: Even with a highly sensitive test, the probability is low ")
print(f"because the disease is rare, creating many false positives.")

# To help students visualize why this happens:

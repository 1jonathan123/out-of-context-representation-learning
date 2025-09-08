# Out-of-Context Representation Learning Implementation
This repository contains the code for the paper *“Out-of-Context Relational Reasoning in Large Language Models.”*

## `main_run.py`
Runs the tests on the selected model, performing 10 runs for each test.

## `main_results_table.py`
Generates the results table in LaTeX format, identical to the one in the paper.

## `main_average_scores.py`
Computes and presents the average score of a specific model across all tasks.

## `main_average_test.py`
Tests a model using the *average* learned tokens across the 10 runs from `main_run.py`.

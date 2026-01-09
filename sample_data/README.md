# sample_data

This directory contains a CSV (`flood_samples.csv`) with 300 synthetic flood risk samples and an `.xls` (tab-separated) variant for easy opening in Excel.

How to open:
- In Excel: File → Open → select `flood_samples.xls` (or the CSV). Excel will parse the values.
- The file includes a header row with the 10 features and a `label` column (0/1/2).

If you want to regenerate or extend the dataset, open `neural_network/tests/flood_prediction_pipeline.cpp` and use the generation functions there to create different sizes or add noise.

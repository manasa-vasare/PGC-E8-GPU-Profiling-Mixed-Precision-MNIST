from lab_common import run_experiment, save_result

# Run FP32 training
result = run_experiment(
    use_amp=False,
    batch_size=128
)

# Display results
print("\nFP32 RESULTS:")
print(result)

# Save results to CSV
save_result(result)
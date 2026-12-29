import time
from cleanvision import Imagelab

if __name__ == '__main__':
    dataset_path = "data/processed/val"

    print("Initializing Imagelab for your dataset...")
    start_time = time.time()

    # Point CleanVision at the dataset folder
    imagelab = Imagelab(data_path=dataset_path)

    print("Finding issues...")
    imagelab.find_issues(n_jobs=1)

    elapsed = time.time() - start_time
    print(f"Finished in {elapsed:.2f} seconds!")

    # 1. Print the full report to the terminal
    print("\n--- Generating Full Report ---")
    imagelab.report()

    # 2. Also save the issues table as a CSV, which is easier to dig through in a spreadsheet
    csv_output_path = "reports/tables/dataset_issues_report.csv"
    imagelab.issues.to_csv(csv_output_path)
    print(f"\nFull report successfully saved to {csv_output_path}!")

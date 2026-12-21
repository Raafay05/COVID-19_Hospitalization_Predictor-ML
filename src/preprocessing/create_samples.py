"""
Randomly select records and Generate the 1M-75M CSV files

categorical encoding since some variables such as age are represented
as strings that contain an age range, which will need to be encoded
into integers; further considerations include checking data quality,
possible class imbalance, and the relationship between prediction time
and information available to the model.

Keep count of all 21 variables and represent them graphically using
MatPlotLib

"""

import sys                                                                  #For command line arguyments and exit()
import pathlib                                                              #For opening and checking entered file path
import zipfile                                                              #For creating a ZIP file object
from src.preprocessing.inspect_data import validate_zip, inspect_dataset    #For checking the ZIP file and getting total_records processed
import pandas as pd                                                         #For writing CSV files
import numpy as np                                                          #For verifying types and efficient rank lookups
import time                                                                 #Timing how long code takes to run

def validate_sample_config(file_path, sizes, chunk_size, seed, output_dir):
    file_path = pathlib.Path(file_path)
    csv_name = validate_zip(file_path)

    #Validate all variables and their types
    if not sizes:
        raise ValueError("Empty list entered.")

    for i in sizes:
        if isinstance(i, bool) or not isinstance(i, (int, np.integer)):
            raise TypeError("Sample sizes must be an integer.")
        elif i <= 0:
            raise ValueError("There is a zero or negative integer.")
        elif i > 75000000:
            raise ValueError("A file with more than 75M records cannot be created.")

    #Sort array from smallest to largest and remove any duplicates using set()
    print(f"Unsorted Array: {sizes}")
    sizes = sorted(set(sizes))
    print(f"Sorted Array: {sizes}\n")

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("The chunk size must be an integer.")
    elif chunk_size <= 0:
        raise ValueError("Invalid chunksize entered, please enter a postive, nonzero integer.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("The seed must be an integer.")

    output_dir = pathlib.Path(output_dir)

    #If the directory does not exist, then create a directory.
    output_dir.mkdir(parents=True, exist_ok=True)

    return {"file_path": file_path, "csv_name": csv_name, "sizes": sizes, "chunk_size": chunk_size, "seed": seed, "output_dir": output_dir}

def generate_sampling_plan(total_records, sizes, seed):
    if total_records <= 0:
        raise ValueError("The total records must be a postive, nonzero integer.")

    for size in sizes:
        if size > total_records:
            raise ValueError("The entered size for the file is larger than the amount of records. Enter a valid size.")

    #Create a random number generator with seed = 42 so that results are reproducible
    rng = np.random.default_rng(seed)
    #Random selection order where every original index only occurs once.
    permutation = rng.permutation(total_records)

    #Create an empty rank array. The rank is the index of rank_lookup. The rank is used to determine what records are included in the sample files.
    rank_lookup = np.empty(total_records, dtype=np.int32)
    rank_lookup[permutation] = np.arange(total_records, dtype=np.int32)

    return rank_lookup

def create_samples(file_path, csv_name, sizes, chunk_size, rank_lookup, output_dir):
    #Original CSV's row chunk position
    current_chunk_row = 0
    verify_file_record_count = [0, 0, 0, 0, 0, 0]

    #Open the zipfile, then the CSV file
    with zipfile.ZipFile(file_path, "r") as zip_file:
        with zip_file.open(csv_name, "r") as csv_file:
            csv_chunk_iterator = pd.read_csv(csv_file, chunksize=chunk_size, keep_default_na=False, dtype={"state_fips_code": "string", "county_fips_code": "string"})
            first_chunk = True

            for chunk in csv_chunk_iterator:
                #Find the corresponding chunk ranks in the rank_lookup array
                chunk_ranks = rank_lookup[current_chunk_row:current_chunk_row+len(chunk)]
                #Update the current_chunk_row with the current chunk size
                current_chunk_row += len(chunk)

                #Find all ranks that are within the specified file size
                for i, size in enumerate(sizes):
                    #Filter out ranks that are within the size
                    selected_for_sample = chunk_ranks < size
                    #Retrieve the original CSV data for the filtered ranks
                    matching_chunk_rows = chunk.iloc[selected_for_sample]

                    #Route the file
                    output_path = get_sample_output_file(size, output_dir)
                    #Put DataFrame rows into CSV file
                    matching_chunk_rows.to_csv(output_path, mode="w" if first_chunk else "a", header=first_chunk, index=False)
                    verify_file_record_count[i] += len(matching_chunk_rows)

                first_chunk=False

            #Verify that all of the data was processed
            if len(rank_lookup) != current_chunk_row:
                raise ValueError("Not all data was processed.")

            for i, size in enumerate(sizes):
                if size != verify_file_record_count[i]:
                    raise ValueError(f"Incorrect record count for {size:,}-record sample.\nExpected: {size:,}\nActual: {verify_file_record_count[i]:,}")

    return verify_file_record_count

def get_sample_output_file(size, output_dir):
    if size == 1000000:
        file_name = "COVID_1M"
    elif size == 5000000:
        file_name = "COVID_5M"
    elif size == 10000000:
        file_name = "COVID_10M"
    elif size == 25000000:
        file_name = "COVID_25M"
    elif size == 50000000:
        file_name = "COVID_50M"
    elif size == 75000000:
        file_name = "COVID_75M"
    else:
        raise ValueError("Enter a valid file size.")

    output_path = pathlib.Path(output_dir) / f"{file_name}.csv"

    return output_path

def display_sample_summary(total_records, sizes, verified_file_counts, output_dir, elapsed_time):
    print("CREATED SAMPLES SUMMARY\n\n")
    print(f"Total Records: {total_records}")

    print("File\t\tExpected\tActual\t\t\tStatus")

    for i, size in enumerate(sizes):
        file_name = get_sample_output_file(size, output_dir)

        print(f"{file_name}\t{sizes[i]}\t{verified_file_counts[i]}\t{output_dir}\tPASS")

    print(f"Output Directory: {output_dir}")

    hours, remainder = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"Generated Samples Execution Time: {int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}")

def main():
    #Command Line of the form: python -m src.preprocessing.create_samples --input "data/raw/COVID-19_Case_Surveillance_Public_Use_Data_with_Geography.zip" --chunksize n
    if len(sys.argv) != 5:
        print(f"Command line input is of the form:\n\npython -m src.preprocessing.create_samples --input \".zip\" --chunksize n\n\nThe entire command line input is required.")
        sys.exit(1)

    if sys.argv[1] != "--input":
        raise ValueError("Enter --input in the command line, followed by the ZIP file path.")
    else:
        file_path = sys.argv[2]

    if sys.argv[3].lower() != "--chunksize":
        raise ValueError("Enter --chunksize in the command line, followed by a chunk size.")

    #Default chunk size
    chunk_size = 256_000

    if int(sys.argv[4]) > 0:
        chunk_size = int(sys.argv[4])
    else:
        raise ValueError("The chunk size must be a postive nonzero integer.")

    #Set the default seed
    seed = 42

    #Specify file sizes for sample generation
    file_sizes = [1_000_000, 5_000_000, 10_000_000, 25_000_000, 50_000_000, 75_000_000]

    #Route for generated sample files
    final_directory = "data/processed"

    #Creating samples
    sample_config = validate_sample_config(file_path, file_sizes, chunk_size, seed, final_directory)
    inspected_data_summary = inspect_dataset(file_path, sample_config["csv_name"] , chunk_size)
    sample_plan_lookup = generate_sampling_plan(inspected_data_summary["total_records"], sample_config["sizes"], seed)
    start_time = time.perf_counter()
    actual_counts = create_samples(file_path, sample_config["csv_name"], sample_config["sizes"], chunk_size, sample_plan_lookup, final_directory)
    end_time = time.perf_counter()

    execution_time = end_time - start_time

    display_sample_summary(inspected_data_summary["total_records"], sample_config["sizes"], actual_counts, final_directory, execution_time)

if __name__ == "__main__":
    main()
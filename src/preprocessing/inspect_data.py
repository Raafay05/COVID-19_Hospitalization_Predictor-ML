"""
Verify the dataset, count records, identify missing/null values
and target distribution.

The CDC dataset contains strings such as "Unknown", "Missing", and "NA"

Command Line Input Examples:

python -m src.preprocessing.inspect_data --input "data/raw/covid_original.zip"

python -m src.preprocessing.inspect_data --input "C:/Users/Username/VSCODE/Projects/COVID-19_Hospitalization-Prediction-ML/data/raw/covid_original.zip"
"""

import sys              #For command line arguyments and exit()
import pathlib          #For opening and checking entered file path
import zipfile          #For opening ZIP file
import collections      #For keeping count of data for each column
import datetime         #For naming dump file in the format DF_<date>-<time>.txt
import time             #Timing how long code takes to run
import pandas as pd     #For reading CSV file into DataFrame and inspecting data

def validate_zip(file_path):
    #Convert the entered file path into a Path object
    file_path = pathlib.Path(file_path)

    #Check whether the path exists
    if not file_path.exists():
        raise FileNotFoundError("The entered file path does not exist. Please enter a valid CSV file_path.")

    #Check whether the entered file_path contains a file
    if not file_path.is_file():
        raise ValueError()

    #Check whether the file_path contains a valid ZIP file
    if not zipfile.is_zipfile(file_path):
        raise zipfile.BadZipFile(f"The zip file is either corrupeted, incomplete, or not a valid ZIP archive.")

    #Open the ZIP archive in read mode
    with zipfile.ZipFile(file_path, "r") as file:

        #Get the ZIP files contents
        file_contents = file.namelist()
        csv_files = []

        #Iterate through the ZIP and look for the CSV file
        for name in file_contents:
            if name.lower().endswith(".csv"):
                csv_files.append(name)

        #Check if the list is empty
        if len(csv_files) == 0 :
            raise ValueError("No CSV file found")
        elif len(csv_files) > 1:
            raise ValueError("The entered file path contains multiple CSV files. Only one CSV file is expected.")
        else:
            csv_name = csv_files[0]

        with file.open(csv_name) as csv_file:
            csv_file.read(1024)

    print("The ZIP & CSV files opened successfully!")

    return csv_name

def inspect_dataset(file_path, csv_name, chunk_size):
    #Metric counts
    total_records = 0
    hospitalization_counts = collections.Counter()
    #Create a dictionary automatically for every new column
    missing_counts = collections.defaultdict(collections.Counter)

    #Open the ZIP file, then the CSV file
    with zipfile.ZipFile(file_path, "r") as file:
        with file.open(csv_name) as csv_file:
            #Process the file in specified chunk_size (256,000 or 512,000)
            csv_chunk_iterator = pd.read_csv(csv_file, chunksize=chunk_size, keep_default_na=False)

            for chunk in csv_chunk_iterator:
                #Count the total_records. At the end, the total should be 106M
                total_records += len(chunk)
                #Select the hospitalization column, count every category, convert to a dictionary, and add the frequencies to the cumulative Counter.
                hospitalization_counts.update(chunk["hosp_yn"].value_counts(dropna=False).to_dict())

                """
                For each column count:

                - Actual null values using .isna().
                - Empty strings ("").
                - Literal Unknown.
                - Literal Missing.
                - Literal NA.

                Update the corresponding column's Counter with the results from that chunk

                keep_default_na=False preserves empty strings as text, so an empty field won't automatically register as a pandas nul
                """
                for column in chunk.columns:
                    for row in chunk[column]:
                        #Check for Unknown value
                        if row == "Unknown":
                            missing_counts[column]["Unknown"] += 1
                        #Check for Missing value
                        elif row == "Missing":
                            missing_counts[column]["Missing"] += 1
                        #Check for NA value
                        elif row == "NA":
                            missing_counts[column]["NA"] += 1
                        #Check for NULL value
                        elif pd.isna(row):
                            missing_counts[column]["NULL"] += 1
                        #Check for missing value
                        elif row == "":
                            missing_counts[column]["Empty"] += 1

                    """
                    #List containing all values for the current column
                    values = chunk[column]

                    #Check what the value is, let pandas get the count, and update counters
                    missing_count[column]["Unknown"] += values.eq("Unknown").sum()
                    missing_count[column]["Missing"] += values.eq("Missing").sum()
                    missing_count[column]["NA"] ++ values.eq("NA").sum()
                    missing_count[column]["NULL"] += values.isna().sum
                    missing_count[column]["Empty"] ++ values.eq("").sum()
                    """

    #Return a summary (dictionary) containing the counts
    return {"total_records":total_records, "hosp_counts":hospitalization_counts, "missing_counts":missing_counts}

def display_summary(summary):
    #Print the counts if --dump flag is entered
    print(format_summary(summary))

def write_dump_file(summary, output_path):
    with open(output_path, "w", encoding="utf-8") as DumpFile:
        DumpFile.write(format_summary(summary))

def format_summary(summary):
    data_statistics_formatted = []

    data_statistics_formatted.append("DATASET INSPECTION REPORT")

    data_statistics_formatted.append(f"Total Records: {summary["total_records"]:,}\n")

    data_statistics_formatted.append("Hospitalization Distribution:\n")
    data_statistics_formatted.append(f"Hospital Counts:\n\n{summary["hosp_counts"]}\n")

    yes_count = summary["hosp_counts"]["Yes"]
    no_count = summary["hosp_counts"]["No"]

    known_total = yes_count + no_count

    class_1_percentage = 0
    class_0_percentage = 0

    if known_total > 0:
        class_1_percentage = (yes_count/known_total)*100
        class_0_percentage = (no_count/known_total)*100

    if summary["total_records"] > 0:
        yes_percentage = (yes_count/summary["total_records"])*100
        no_percentage = (no_count/summary["total_records"])*100
        unknown_percentage = (summary["hosp_counts"]["Unknown"]/summary["total_records"])*100
        missing_percentage = (summary["hosp_counts"]["Missing"]/summary["total_records"])*100
        na_percentage = (summary["hosp_counts"]["NA"]/summary["total_records"])*100
        null_percentage = (summary["hosp_counts"]["NULL"]/summary["total_records"])*100
        empty_percentage = (summary["hosp_counts"]["Empty"]/summary["total_records"])*100

    data_statistics_formatted.append(f"Percentage of Yes Hospital Records: {yes_percentage:.2f}%")
    data_statistics_formatted.append(f"Percentage of No Hospital Records: {no_percentage:.2f}%")
    data_statistics_formatted.append(f"Class 1 (Yes) Percentage: {class_1_percentage}%")
    data_statistics_formatted.append(f"Class 0 (No) Percentage: {class_0_percentage}%")
    data_statistics_formatted.append(f"Percentage of Unknown Hospital Records: {unknown_percentage:.2f}%")
    data_statistics_formatted.append(f"Percentage of Missing Hospital Records: {missing_percentage:.2f}%")
    data_statistics_formatted.append(f"Percentage of NA Hospital Records: {na_percentage:.2f}%")
    data_statistics_formatted.append(f"Percentage of Null Hospital Records: {null_percentage:.2f}%")
    data_statistics_formatted.append(f"Percentage of Empty Hospital Records: {empty_percentage:.2f}%")
    data_statistics_formatted.append("")

    data_statistics_formatted.append("Missing Counts Distribution\n")

    for column in summary["missing_counts"]:
        data_statistics_formatted.append(f"Column: {column}\n\n")
        data_statistics_formatted.append(f"Unknown Count: {summary["missing_counts"][column]["Unknown"]}/{summary["total_records"]}")
        data_statistics_formatted.append(f"Missing Count: {summary["missing_counts"][column]["Missing"]}/{summary["total_records"]}")
        data_statistics_formatted.append(f"NA Count: {summary["missing_counts"][column]["NA"]}/{summary["total_records"]}")
        data_statistics_formatted.append(f"Null Count: {summary["missing_counts"][column]["NULL"]}/{summary["total_records"]}")
        data_statistics_formatted.append(f"Empty Count: {summary["missing_counts"][column]["Empty"]}/{summary["total_records"]}\n")

    return "\n".join(data_statistics_formatted)

def main():
    #Command line input is of the form:
    #python -m src.preprocessing.inspect_data --input "data/raw/COVID-19_Case_Surveillance_Public_Use_Data_with_Geography.zip" --chunk_size 256000 --display --dump

    if len(sys.argv) < 3:
        print(f"Command line input is of the form:\n\npython -m src.preprocessing.inspect_data --input \".zip\" --chunk_size xxxxxx --display --dump\n\nThe ZIP file path is required.")
        sys.exit(1)

    #Get the ZIP file_path as a parameter from the command line
    if len(sys.argv) >= 3 and sys.argv[1].lower() == "--input" :
        file_path = sys.argv[2]
    else:
        raise ValueError("The --input flag is required. Enter the ZIP file path after the --input flag.")

    #Set a default chunksize
    chunk_size = 256000

    if len(sys.argv) >= 5 and sys.argv[3].lower() == "--chunk_size":
        #Use the entered chunk_size
        chunk_size = int(sys.argv[4])

        if int(sys.argv[4]) <= 0:
            raise ValueError("Invalid chunksize entered, please enter a postive, nonzero integer.")

    csv_file = validate_zip(file_path)
    start_time = time.perf_counter()
    count_summary = inspect_dataset(file_path, csv_file, chunk_size)
    end_time =  time.perf_counter()

    elapsed_time = end_time-start_time
    hours, remainder = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)

    #For --display and --dump, use argparse's action="store_true" so they act as switches without requiring True or False afterward.

    if len(sys.argv) >= 6 and sys.argv[5] == "--display":
        display_summary(count_summary)

    if "--dump" in sys.argv[1:]:
        #Write a dump file with the date and timestamp. Route it to be saved in the correct directory
        now = datetime.datetime.now()
        datestamp = now.strftime("%Y-%m-%d")
        timestamp = now.strftime("%H-%M-%S")

        root_directory = pathlib.Path(__file__).resolve().parents[2]
        path = root_directory / "logs" / "preprocessing" / "inspect_data"
        path.mkdir(parents=True, exist_ok=True)

        dump_file_name = f"DF_{datestamp}_{timestamp}.txt"

        output_path = path / dump_file_name

        write_dump_file(count_summary, output_path)

    print(f"Data Inspection Execution Time: {int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}")

if __name__ == "__main__":
    main()
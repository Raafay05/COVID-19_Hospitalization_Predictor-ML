# Dataset

Describe the dataset briefly.

Below is a link to the dataset used for this project. 

[COVID-19 Case Surveillance Public Use Data with Geography
](https://data.cdc.gov/Case-Surveillance/COVID-19-Case-Surveillance-Public-Use-Data-with-Ge/n8mc-b4w4/about_data)


## Features

| *#* | Variable | Description | Data Type |
| --- |   ---    |     ---     |    ---    |
| 1 | case_month | Month the case was recorded | string |
| 2 | res_state | State of residence | string |
| 3 | state_fips_code | State identification code | string |
| 4 | res_county | County of residence | string |
| 5 | county_fips_code | County identification code | string |
| 6 | age_group | Patients age range | string |
| 7 | sex | Patients reported sex | string |
| 8 | race | Patients reported race | string |
| 9 | ethnicity | Patients reported ethnicity | string |
| 10 | case_positive_specimen | Weeks before earlies case data and positive specimen collection | int |
| 11 | case_onset_interval | Weeks before earlies case data and symptom onset | int |
| 12 | process | How the case was first identified | string |
| 13 | exposure_yn | Whether a known exposure was reported | string |
| 14 | current_status | Labratory-confirmed or probable cause | string |
| 15 | symptom_status | Whether the patient was symptomatic | string |
| 16 | hosp_yn | Whether the patient was hospitalized | string |
| 17 | icu_yn | Whether the patient was admitted to extensive care | string |
| 18 | death_yn | Whether the patient died from the illness | string |
| 19 | underlying_conditions_yn | Whether underlying medical conditions were reported | string |

The target variable is `hosp_yn`.

Binary Classification:
* Class 0 means not hospitalized (No)
* Class 1 means hospitalized (Yes)

## Testing Files

Include information about the dataset and explanations, etc. Maybe how files are grouped, design decisions, etc.

1M File
5M File
10M File
25M File
50M File
75M File
106M File

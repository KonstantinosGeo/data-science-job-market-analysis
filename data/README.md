# Data

## How to get the data
This project uses the Glassdoor **Data Scientist Jobs** dataset.
Download the two CSV files and place them in `data/raw/`:

- `Uncleaned_DS_jobs.csv`
- `Cleaned_DS_Jobs.csv`

`data/processed/` is generated automatically when you run the pipeline.

## Columns we use (after cleaning)
job_role, seniority, company_name, rating, job_state,
min_salary, max_salary, avg_salary, industry, sector, size,
revenue, company_age, job_description, + 25 skill flags (0/1).

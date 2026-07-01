# Lead Scoring Prediction System

## Project Overview

This project is a machine learning web application that predicts whether a lead is likely to convert into a customer or not.

Many companies receive a large number of leads from websites, advertisements, and online platforms. However, not all leads become paying customers. This project helps identify high-potential leads so the sales team can focus on the most promising customers.

## Dataset Description

The dataset used in this project is the Lead Scoring Dataset from Kaggle.

The dataset contains information about leads collected by an education company. It includes features such as:

- Lead Origin
- Lead Source
- Do Not Email
- Total Visits
- Total Time Spent on Website
- Page Views Per Visit
- Last Activity
- Current Occupation
- Free copy of Mastering The Interview

The target variable is:

- Converted

Where:

- 1 means the lead converted.
- 0 means the lead did not convert.

## Project Structure

```text
lead-scoring-project/
│
├── app.py
├── Lead Scoring.csv
├── lead_scoring_model.pkl
├── project.ipynb
├── requirements.txt
└── README.md
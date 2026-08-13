# SmartDelivery ETA Prediction

## Week 1 - Data Engineering

This project builds an end-to-end machine learning system for predicting delivery ETA.

### Week 1 Objectives

- Generate realistic synthetic delivery data
- Validate incoming delivery data
- Detect missing GPS coordinates
- Detect invalid timestamps
- Detect duplicate delivery records
- Validate distance and ETA values
- Engineer temporal features
- Engineer location-based features
- Version datasets using DVC

### Dataset

The Week 1 dataset contains synthetic delivery records representing a delivery platform.

Each record contains:

- Pickup and drop-off coordinates
- Delivery timestamp
- Distance
- Traffic condition
- Weather condition
- Vehicle type
- Actual delivery ETA

### Data Quality

The raw dataset intentionally contains data-quality issues to simulate real-world production data.

Examples include:

- Missing GPS coordinates
- Invalid timestamps
- Negative distances
- Duplicate delivery records

The validation pipeline identifies and removes invalid records before feature engineering.

### Feature Engineering

The following features are generated:

- Hour
- Day of week
- Weekend indicator
- Rush-hour indicator
- Time of day
- Latitude difference
- Longitude difference
- Log-transformed distance

### Week 1 Pipeline

Raw Data

↓

Data Validation

↓

Valid Delivery Dataset

↓

Feature Engineering

↓

Model-Ready Dataset

↓

DVC Dataset Versioning
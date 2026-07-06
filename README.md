# AI-Driven Ghost Workload Detection and Energy Optimization Using a Sustainable Framework for Cloud Datacenters

## Project Overview
This project focuses on identifying ghost workloads in cloud datacenters using machine learning and optimizing energy consumption through intelligent workload management.

Ghost workloads are virtual machine tasks that consume system resources without performing useful computational work, resulting in unnecessary power consumption and reduced energy efficiency.

This project detects such workloads and estimates potential energy savings by removing or optimizing them.

---

## Objectives
- Detect ghost workloads in cloud environments
- Improve resource utilization
- Reduce unnecessary power consumption
- Simulate energy savings after workload optimization
- Deploy the solution using containerized cloud infrastructure

---

## Dataset
The project uses a cloud computing performance metrics dataset containing VM resource usage statistics.

Features include:
- VM ID
- Timestamp
- CPU Usage
- Memory Usage
- Power Consumption
- Energy Efficiency
- Task Status

Due to GitHub file size limitations, the full dataset is hosted externally.

Dataset Link: https://drive.google.com/file/d/1Jy9Xg7dyhCcxVMPgHc0l4OfComqkfx-v/view?usp=drive_link

---

## Data Preprocessing
Data preprocessing involved:
- Handling missing values
- Selecting relevant features
- Label generation for ghost workload classification
- Feature cleaning and transformation

Ghost workload rule:
- CPU Usage < 15%
- Memory Usage < 20%
- Task not completed

---

## Machine Learning Models Used
Models evaluated:
- Decision Tree
- Random Forest
- XGBoost

Best performing model:
### XGBoost Classifier

Performance:
- Accuracy: 98.97%
- Precision: 66.39%
- Recall: 97.93%
- F1 Score: 79.13%

---

## Energy Optimization Results
Simulation results showed:

- Total energy consumption: 239,043,346 units
- Ghost workload energy: 4,746,593 units
- Potential energy savings: 1.99%

---

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Docker
- Kubernetes

---

## Project Structure
```bash
app.py                  # Streamlit dashboard
requirements.txt        # Python dependencies
Dockerfile              # Container setup
ghost_detector.pkl      # Trained ML model
ghost-deployment.yaml   # Kubernetes deployment
ghost-service.yaml      # Kubernetes service
```

---

## Installation

Clone repository:

```bash
git clone <your-repo-link>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run application:

```bash
streamlit run app.py
```

---

## Deployment
The application supports:
- Docker containerization
- Kubernetes deployment
- Streamlit dashboard interface

---

## Future Improvements
- Real-time cloud monitoring
- Auto-scaling recommendations
- Deep learning-based anomaly detection
- Multi-cloud workload optimization

---

## Author
P Sai Vaishnav Reddy 
Mayank Tiwari
B.Tech CSE (AI)

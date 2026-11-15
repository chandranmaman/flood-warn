# 🌊 Flood Risk Information and Early Warning System

A real-time, multi-region flood prediction web application built with **Streamlit** and a **Scikit-Learn Random Forest Classifier**. The system uses historical sensor data across multiple monitored rivers and regions to deliver live flood probability estimations and early warnings.

---
## 🛠️ Prerequisites

* Python 3.8 or higher
* `pip` package manager

---

## 📦 Build & Installation Instructions

Follow these simple steps to set up and run the project locally:

1. **Clone or Download the Repository**
Ensure all project files (`app.py`, `generator.py`, and `requirements.txt`) are in your working directory.
2. **Install Dependencies**
Install the required Python packages using `pip`:
```bash
pip install -r requirements.txt
```
3. **Generate Regional Dataset Files**
The application requires historical CSV sensor datasets inside a `data/` folder. Run the data generator script to populate these files:
```bash
python generator.py
```
4. **Run the Streamlit Application**
Launch the web dashboard using Streamlit:
```bash
streamlit run app.py
```


**Access the App**

Open your browser and navigate to the local URL provided in your terminal (typically `http://localhost:8501`).
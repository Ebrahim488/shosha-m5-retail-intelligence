\# SHOSHA ANALYTICS – M5 RETAIL INTELLIGENCE



\*\*An Interactive Retail Demand Forecasting and Business Intelligence Platform\*\*



Developed by \*\*Ibrahim Mohamed Shosha\*\*



\---



\## Project Overview



SHOSHA ANALYTICS is an interactive retail intelligence platform built around the M5 Forecasting dataset. It combines demand forecasting outputs with business-oriented analytics to support retail planning, product analysis, inventory decisions, and demand monitoring.



The platform is developed using Python and Streamlit, with interactive visualizations powered by Plotly.



The application is designed to transform forecasting outputs into actionable business insights through an intuitive analytical dashboard.



\## Key Features



The application currently includes the following analytical sections:



1\. \*\*Executive Command Center\*\* – High-level overview of retail performance and forecast insights.

2\. \*\*Forecast Studio\*\* – Interactive exploration of forecast results.

3\. \*\*Category Intelligence\*\* – Demand analysis across product categories.

4\. \*\*Store \& State Intelligence\*\* – Geographic and store-level forecast analysis.

5\. \*\*Product Intelligence\*\* – Product-level demand exploration.

6\. \*\*Product Deep Dive\*\* – Detailed product-level analytical investigation.

7\. \*\*Demand Anomaly Detection\*\* – Identification and exploration of unusual demand patterns.

8\. \*\*Smart Inventory Intelligence\*\* – Forecast-based inventory planning scenarios.

9\. \*\*AI Business Insights\*\* – Rule-based business insights derived from analytical results.

10\. \*\*Model \& Methodology\*\* – Overview of the forecasting methodology and model information.



\## Forecasting Approach



The project uses a LightGBM production forecasting model and precomputed forecast outputs.



The current production forecast covers a 28-day horizon, from `d\_1942` to `d\_1969`.



The application consumes forecast outputs and supporting metadata rather than retraining the production model when the dashboard starts.



\*\*Important:\*\* Forecast values represent model predictions, not observed future sales.



\## Technology Stack



\- Python

\- Streamlit

\- Pandas

\- NumPy

\- Plotly

\- PyArrow

\- LightGBM (production forecasting model)



\## Project Structure



```text

M5\_Full\_Retail\_Forecasting/

│

├── dashboard/

│   ├── app.py

│   ├── requirements.txt

│   ├── assets/

│   │   ├── shosha\_logo\_full.png

│   │   └── shosha\_logo\_mark.png

│   └── backups/

│

├── data/

│   ├── raw/

│   └── processed/

│

├── models/

├── notebooks/

├── reports/

├── src/

├── .gitignore

└── README.md

```



Large datasets, generated artifacts, and model files are maintained separately and are not included in the public Git repository.



\## Installation



Clone the repository:



```bash

git clone https://github.com/YOUR\_USERNAME/shosha-m5-retail-intelligence.git

cd shosha-m5-retail-intelligence

```



Install the required dependencies:



```bash

pip install -r dashboard/requirements.txt

```



\## Data and Forecast Artifacts



The dashboard requires the production forecast output and its corresponding metadata.



Expected local files:



```text

data/

└── processed/

&#x20;   ├── evaluation/

&#x20;   │   └── production\_forecast\_v1/

&#x20;   │       └── lightgbm\_production\_recursive\_d1942\_d1969.parquet

&#x20;   │

&#x20;   └── modeling/

&#x20;       └── lightgbm\_production\_v1/

&#x20;           └── production\_model\_metadata.json

```



These files are excluded from the public repository because of their size and generated-artifact nature.



The original M5 dataset must also be obtained separately and placed in the expected local project directories when needed.



\## Run the Dashboard



From the project root directory, execute:



```bash

streamlit run dashboard/app.py

```



Streamlit will start the application and provide a local browser URL.



\## Important Notes



\- The dashboard uses precomputed production forecast outputs.

\- The production forecasting model is not retrained during dashboard startup.

\- Inventory planning outputs are scenario-based and should not be interpreted as actual recorded inventory.

\- AI Business Insights are generated using transparent analytical rules, not an external generative AI service.

\- Forecasts are predictions and should be evaluated against actual observations when those observations become available.



\## Project Objective



The main objective is to bridge the gap between machine learning forecasts and practical retail decision-making by providing an interactive environment for demand analysis, product intelligence, inventory planning, and business reporting.



\---



\*\*SHOSHA ANALYTICS\*\*

\*Turning Retail Forecasts into Business Intelligence.\*

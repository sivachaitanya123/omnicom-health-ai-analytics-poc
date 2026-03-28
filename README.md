# Healthcare Analytics POC — LLM-Assisted Statistical Analysis Pipeline

An end-to-end healthcare analytics pipeline that combines LLM-assisted analysis with classical statistical modeling for pharmaceutical market research.

## Features

- **Statistical Analysis Engine**: Regression, K-Means clustering, factor analysis, and customer segmentation on healthcare survey data
- **LLM-Assisted Insights**: Automated research summarization and insight extraction using OpenAI-compatible LLM APIs
- **Synthetic Respondent Generation**: LLM-powered generation of synthetic survey respondents for validation studies
- **Interactive Visualizations**: Segmentation plots, correlation heatmaps, and factor loading charts
- **Pharma Market Research Pipeline**: End-to-end workflow from raw survey data to client-ready analytical deliverables

## Architecture

```
survey_data (CSV/JSON)
    |
    v
[Data Preprocessing] --> clean, impute, encode
    |
    v
[Statistical Analysis]         [LLM Analysis]
  - Regression                   - Research summarization
  - K-Means clustering           - Insight extraction
  - Factor analysis              - Synthetic respondent gen
  - Conjoint simulation
    |                               |
    v                               v
[Visualization Engine]    [Combined Report]
  - Segment profiles         - Statistical + LLM insights
  - Factor loadings          - Client deliverable format
  - Prediction plots
```

## Quick Start

```bash
pip install -r requirements.txt
python pipeline.py --demo
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## Tech Stack

- Python, pandas, scikit-learn, scipy, statsmodels
- matplotlib, seaborn
- OpenAI API (or compatible LLM endpoint)
- pytest for testing

# Digital Footprint: A Privacy Disclosure Scoring System

A Python-based project that analyzes selected information from an
Instagram data export to identify potential privacy disclosures.

## Tech Stack

-   Python
-   FastAPI
-   spaCy
-   HTML, CSS, JavaScript

## Project Structure

-   `app.py` --- Application entry point
-   `digital_footprint/` --- Core processing and analysis
-   `templates/` --- HTML templates
-   `static/` --- Frontend assets
-   `scripts/` --- Utility scripts
-   `tests/` --- Tests
-   `requirements.txt` --- Python dependencies

## Setup

``` bash
git clone <repository-url>
cd <repository-folder>
python -m venv venv
```

Activate the virtual environment, then install dependencies:

``` bash
pip install -r requirements.txt
```

## Run

If `app.py` exposes a FastAPI instance named `app`:

``` bash
uvicorn app:app --reload
```

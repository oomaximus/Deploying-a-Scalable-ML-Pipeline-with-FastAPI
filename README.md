# Deploying a Scalable ML Pipeline with FastAPI

**GitHub repository:** https://github.com/oomaximus/Deploying-a-Scalable-ML-Pipeline-with-FastAPI

A random forest classifier that predicts whether income is >50K or <=50K from census data, served with FastAPI and checked by GitHub Actions (flake8 + pytest) on every push.

## Quick start

```
python -m venv fastapi
source fastapi/bin/activate        # Windows: fastapi\Scripts\activate
pip install -r requirements.txt

python train_model.py              # trains, saves model/ artifacts, writes slice_output.txt
pytest test_ml.py -v               # unit tests
flake8 .                           # lint

uvicorn main:app --reload          # start the API
python local_api.py                # in a second terminal: GET + POST against the API
```

## Project files

* `ml/model.py` - train, inference, save/load, metrics, and slice performance functions
* `train_model.py` - the training pipeline
* `test_ml.py` - unit tests
* `main.py` - FastAPI app with `GET /` (welcome message) and `POST /data/` (model inference)
* `local_api.py` - sends a GET and a POST to the running API
* `model/model.pkl`, `model/encoder.pkl` - saved model and encoder
* `slice_output.txt` - model performance on every categorical slice of the test data
* `model_card.md` - model card
* `screenshots/` - `continuous_integration.png`, `unit_test.png`, `local_api.png`

---

Working in a command line environment is recommended for ease of use with git and dvc. If on Windows, WSL1 or 2 is recommended.

# Environment Set up (pip or conda)
* Option 1: use the supplied file `environment.yml` to create a new environment with conda
* Option 2: use the supplied file `requirements.txt` to create a new environment with pip
    
## Repositories
* Create a directory for the project and initialize git.
    * As you work on the code, continually commit changes. Trained models you want to use in production must be committed to GitHub.
* Connect your local git repo to GitHub.
* Setup GitHub Actions on your repo. You can use one of the pre-made GitHub Actions if at a minimum it runs pytest and flake8 on push and requires both to pass without error.
    * Make sure you set up the GitHub Action to have the same version of Python as you used in development.

# Data
* Download census.csv and commit it to dvc.
* This data is messy, try to open it in pandas and see what you get.
* To clean it, use your favorite text editor to remove all spaces.

# Model
* Using the starter code, write a machine learning model that trains on the clean data and saves the model. Complete any function that has been started.
* Write unit tests for at least 3 functions in the model code.
* Write a function that outputs the performance of the model on slices of the data.
    * Suggestion: for simplicity, the function can just output the performance on slices of just the categorical features.
* Write a model card using the provided template.

# API Creation
*  Create a RESTful API using FastAPI this must implement:
    * GET on the root giving a welcome message.
    * POST that does model inference.

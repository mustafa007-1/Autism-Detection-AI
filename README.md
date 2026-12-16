# Autism Trait Screening (AQ-10)

**A screening web app for ages 12 and up, built on the AQ-10 questionnaire and an age-group machine-learning ensemble**

Answer ten questions, see the AQ-10 score, and find out whether it reaches the level at which a full autism assessment is recommended.

[![tests](https://github.com/mustafa007-1/Autism-Detection-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/mustafa007-1/Autism-Detection-AI/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12%20to%203.14-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/Model-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

> **This is a screening aid, not a diagnostic tool.** It cannot tell anyone whether they are autistic. Anyone with concerns should talk to a doctor, whatever the score.

---

## Contents

- [What it does](#what-it-does)
- [Key results](#key-results)
- [App features](#app-features)
- [System architecture](#system-architecture)
- [The questionnaires](#the-questionnaires)
- [The model](#the-model)
- [How a result is produced](#how-a-result-is-produced)
- [Tech stack](#tech-stack)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Reproducing the results](#reproducing-the-results)
- [Testing](#testing)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Author](#author)
- [Data sources and acknowledgements](#data-sources-and-acknowledgements)
- [References](#references)

---

## What it does

The AQ-10 is a ten-question screening questionnaire for autistic traits. It helps decide who should be offered a full assessment by a specialist. This app answers three questions:

| # | Question | How the app answers it |
|---|---|---|
| 1 | **Which** questionnaire fits this person? | Ages 12 to 16 get the AQ-10 Adolescent, filled in by a parent or carer. Ages 17 and up get the AQ-10 Adult, filled in by the person |
| 2 | **What** is the score? | Each answer is scored with the published key, for a total out of 10 |
| 3 | **What does it mean?** | A total of **6 or above** reaches the referral cutoff. A machine-learning model gives a second estimate next to it |

| The form | The result |
|---|---|
| ![Start of the screening form](docs/form.png) | ![Result page for a score of 6 out of 10](docs/result.png) |

---

## Key results

| Topic | Result |
|---|---|
| **Corrected cutoff** | The dataset labels people only when they score *above* 6, a rule NICE corrected to *6 or above* in June 2021. The app and the model now use the corrected rule. It changes the result for everyone who scores exactly 6: **86 of the 808 people** in the data |
| **Model** (held-out test, 159 people) | 100% accuracy for adults (139) and adolescents (20), and 100% in 5-fold cross-validation |
| **Simple rule** (score of 6 or above) | Also 100% |
| **Tests** | 49 tests pass on Python 3.12, 3.13 and 3.14 |

**Why 100% is not impressive here.** The labels in this dataset are the questionnaire's own cutoff, not diagnoses made by a clinician. Any model trained on them can only learn to add up ten answers and compare the total with 6. The result shows that the model learned the questionnaire. It does **not** show that it detects autism.

![Number of people at each AQ-10 score, with the cutoff at 6](graphs/aq10_score_distribution.png)

---

## App features

| Feature | Details |
|---|---|
| Two questionnaires | Chosen by age, each with its own wording and scoring key |
| Clear result | The score, the cutoff, and what to do next. The published cutoff decides the advice, not the model |
| Careful wording | A low score is never presented as "not autistic", and the model never shows 0% or 100% |
| Missing answers | The app lists exactly which questions still need an answer |
| Privacy | Answers are not saved, and ethnicity can be left out with "Prefer not to say" |

---

## System architecture

```mermaid
flowchart LR
    subgraph TRAIN["Training (train_model.py)"]
        CSV["UCI data<br/>808 people"] --> CLEAN["Clean and check<br/>correct the labels"]
        CLEAN --> FIT["Train one ensemble<br/>per age group"]
        FIT --> FILE[("Saved model<br/>and metrics")]
    end

    subgraph APP["Screening app (app.py)"]
        FORM["Form<br/>age, 10 answers, background"] --> SCORE["Score the answers<br/>0 to 10"]
        SCORE --> CUT["Referral cutoff<br/>6 or above"]
        SCORE --> MODEL["Model estimate"]
        CUT --> RESULT["Result and advice"]
        MODEL --> RESULT
    end

    FILE --> MODEL
```

---

## The questionnaires

Each question has four possible answers, from "Definitely agree" to "Definitely disagree". It scores 1 point when the answer is on the autistic-trait side. That side is *agree* for some questions and *disagree* for others.

| Version | Ages in this app | Filled in by | Questions where agreeing scores | Questions where disagreeing scores |
|---|---|---|---|---|
| **AQ-10 Adult** | 17 and up | The person | 1, 7, 8, 10 | 2, 3, 4, 5, 6, 9 |
| **AQ-10 Adolescent** | 12 to 16 | A parent or carer | 1, 5, 8, 10 | 2, 3, 4, 6, 7, 9 |

The age limits follow the training data. The published versions are for ages 16 and up, and 12 to 15. The data has nobody under 12, so the app does not accept younger ages.

---

## The model

Adults and adolescents answer different questions, so each group has its own model. A router picks one from the person's age.

| Part | Details |
|---|---|
| Ensemble | Logistic regression, random forest (300 trees) and gradient boosting, with their probabilities averaged |
| Inputs | The 10 item scores, their total, age, gender, ethnicity, jaundice at birth, autism in the family, earlier use of a screening app |
| Labels | 1 when the AQ-10 total is 6 or above, recomputed from the answers |
| Split | 80% training, 20% test, with the same mix of age groups and labels. The 15 repeated rows are removed first, so nobody is in both sets |

The background answers hardly matter. In a check of 1,200 answer patterns, changing only those answers never moved the result across the cutoff.

| Confusion matrix | What the model uses |
|---|---|
| ![Confusion matrix on the test set](graphs/confusion_matrix.png) | ![Feature importance on the test set](graphs/feature_importance.png) |

---

## How a result is produced

```mermaid
flowchart TD
    A(["Person opens the app"]) --> B{"Age?"}
    B -- "12 to 16" --> C["AQ-10 Adolescent<br/>parent or carer answers"]
    B -- "17 and up" --> D["AQ-10 Adult<br/>person answers"]
    C --> E{"Everything<br/>answered?"}
    D --> E
    E -- No --> F["List what is missing"]
    F --> E
    E -- Yes --> G["Add up the score<br/>and ask the model"]
    G --> H{"Score of<br/>6 or above?"}
    H -- Yes --> I(["At or above the cutoff:<br/>consider a full assessment"])
    H -- No --> J(["Below the cutoff:<br/>does not rule autism out"])
```

---

## Tech stack

| Layer | Tools |
|---|---|
| Web app | Streamlit |
| Machine learning | scikit-learn, pandas, NumPy, joblib |
| Graphs | Matplotlib |
| Testing | pytest, Streamlit `AppTest`, GitHub Actions |

---

## Repository structure

```text
Autism-Detection-AI/
├── app.py                         # the screening app
├── asd/
│   ├── aq10.py                    # both questionnaires, scoring keys, referral cutoff
│   ├── data.py                    # loads, checks and cleans the data; builds model inputs
│   ├── model.py                   # the age-group ensemble
│   └── config.py                  # file paths and training settings
├── train_model.py                 # trains and evaluates the model
├── graphs.py                      # draws the graphs
├── autism_final_processed.csv     # the data (808 people)
├── models/                        # saved model and metrics.json
├── graphs/                        # evaluation graphs
├── docs/                          # screenshots
├── tests/                         # pytest suite (49 tests)
├── requirements.txt
└── .github/workflows/tests.yml    # runs the tests on every push
```

---

## Getting started

**Requirements:** Python 3.12 to 3.14.

```bash
git clone https://github.com/mustafa007-1/Autism-Detection-AI.git
cd Autism-Detection-AI
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. The trained model is included, so there is nothing to train first.

---

## Reproducing the results

```bash
python train_model.py    # trains, evaluates, and saves models/asd_model.joblib and models/metrics.json
python graphs.py         # redraws the graphs
```

The random seed is fixed, so the split is the same every time. Train again after changing the scikit-learn version; the app warns you if the versions differ.

---

## Testing

```bash
pytest
```

| Suite | What it checks | Tests |
|---|---|---|
| `test_aq10.py` | Scoring keys, scoring direction, age limits | 18 |
| `test_app.py` | The whole app, including scores of 5, 6 and 7 for both age groups | 15 |
| `test_model.py` | Choosing the model by age, input checks | 8 |
| `test_data.py` | Cleaning, and the corrected labels | 5 |
| `test_training.py` | The saved model uses the current cutoff, and nobody is in both training and test data | 3 |
| **Total** | | **49** |

---

## Limitations and roadmap

**Limitations**

- The model has never seen a real diagnosis. Its estimate says how likely the answers are to reach the cutoff, not how likely the person is to be autistic.
- The AQ-10 itself misses people. In one study of adults referred to a specialist clinic, 64% of those below the cutoff turned out to be autistic (Ashwood et al., 2016).
- There are only 104 adolescents in the data, and 20 in the test set.
- The questionnaires are in English only.

**Roadmap**

- Train on data labelled by clinical diagnosis, so the model can add something the questionnaire does not
- Urdu versions of the questionnaires, using validated translations

---

## Author

**Mustafa Waheed** · [@mustafa007-1](https://github.com/mustafa007-1) · BS Artificial Intelligence, Bahria University

---

## Data sources and acknowledgements

`autism_final_processed.csv` combines two public datasets from the UCI Machine Learning Repository, both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

| Dataset | People |
|---|---|
| Thabtah, F. (2017) [*Autism Screening Adult*](https://doi.org/10.24432/C5F019) | 704 |
| Thabtah, F. (2017) [*Autistic Spectrum Disorder Screening Data for Adolescent*](https://doi.org/10.24432/C5V89T) | 104 |

**Changes from the originals:** the two datasets are merged into one file with a `dataset_source` column and an `engineered_score` column, columns are renamed, the label is stored as 0 or 1, and missing values are filled. The file keeps the original labels; the corrected cutoff is applied when the data is loaded.

The code is released under the [MIT License](LICENSE). The data is not covered by it and stays under CC BY 4.0.

---

## References

1. Allison, C., Auyeung, B. and Baron-Cohen, S. (2012) Toward brief "Red Flags" for autism screening. *Journal of the American Academy of Child and Adolescent Psychiatry*, 51(2), 202–212.
2. NICE (2012, updated June 2021) [Autism spectrum disorder in adults: diagnosis and management (CG142)](https://www.nice.org.uk/guidance/cg142), recommendation 1.2.3.
3. Waldren, L. H. et al. (2021) [Erroneous NICE guidance on autism screening](https://doi.org/10.1016/S2215-0366(21)00065-1). *The Lancet Psychiatry*.
4. Ashwood, K. L. et al. (2016) [Predicting the diagnosis of autism in adults using the Autism-Spectrum Quotient (AQ) questionnaire](https://doi.org/10.1017/S0033291716001082). *Psychological Medicine*.

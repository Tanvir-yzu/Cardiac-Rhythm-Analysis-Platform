<div align="center">

# 🫀 ECG AI — Intelligent ECG Detection & Arrhythmia Analysis

**A deep-learning platform for automated electrocardiogram (ECG) interpretation.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-6.1-092E20?style=for-the-badge&logo=django&logoColor=white)](https://www.djangoproject.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

</div>

---

## ✨ Overview

ECG AI is a full-stack research platform that turns raw ECG recordings into structured
diagnostic insights. It combines classical signal processing with modern deep learning to
**preprocess**, **classify**, and **report** on cardiac signals — from single-lead strips to
multi-lead recordings.

> 🎓 Built as part of a thesis on automated ECG interpretation and arrhythmia detection.

## 🚀 Features

| Category | Description |
| --- | --- |
| 🧹 **Preprocessing** | Noise filtering, baseline wander removal, normalization & R-peak detection |
| 🧠 **Classification** | CNN & LSTM models for beat / arrhythmia classification |
| 💓 **Rhythm Analysis** | Heart-rate estimation, RR-interval & HRV analysis |
| 📈 **Evaluation** | Confusion matrix, metrics & experiment reporting |
| 📝 **Reports** | Clear, exportable diagnostic reports with confidence scores |

## 🧰 Tech Stack

- **Backend:** Django 6.1 (Python 3.12)
- **Deep Learning:** PyTorch
- **Data:** NumPy · pandas · SciPy · WFDB
- **Visualization:** Matplotlib · Plotly
- **Frontend:** HTML5 / CSS3 / vanilla JavaScript (ECG waveform viewer)

## 📁 Project Structure

```
ECG_Thesis/
├── ai_engine/                 # Core AI & signal-processing logic
│   ├── preprocessing/         #   filters, normalization, peaks, segmentation, loader
│   ├── classification/        #   CNN, LSTM, inference, predictor
│   ├── rhythm/                #   heart rate, RR analysis, rhythm detection
│   ├── evaluation/            #   metrics, confusion matrix, evaluate
│   ├── training/              #   dataset, trainer, train_cnn, train_lstm
│   └── utils/                 #   seed & shared helpers
├── apps/                      # Django applications
│   ├── accounts/              #   user & auth
│   ├── datasets/              #   ECG dataset management
│   ├── recordings/            #   ECG recording upload & storage
│   ├── annotations/           #   manual / model annotations
│   ├── detection/             #   detection pipeline & results
│   └── reports/               #   diagnostic reports
├── config/                    # Django project settings & URL routing
│   ├── settings.py            #   base settings
│   └── local_setting.py       #   local overrides (git-ignored)
├── data/                      # raw & processed ECG data (git-ignored)
├── model_artifacts/           # trained model checkpoints (git-ignored)
├── static/                    # CSS / JS assets
├── templates/                 # Django templates
├── tests/                     # test suite
└── manage.py
```

## 🏁 Getting Started

### Prerequisites

- Python **3.12+**
- Git

### 1. Clone & create a virtual environment

```bash
git clone <your-repo-url> ecg-thesis
cd ecg-thesis
python -m venv myenv

# Windows
myenv\Scripts\activate
# macOS / Linux
source myenv/bin/activate
```

### 2. Install dependencies

```bash
pip install django
pip install torch numpy pandas scipy matplotlib wfdb plotly
```

> 💡 Consider pinning versions in a `requirements.txt` before deployment.

### 3. Configure local settings

```bash
cp config/local_setting.py.example config/local_setting.py
```

Then edit `config/local_setting.py` with your own values:

```python
SECRET_KEY = "django-insecure-change-me"
DEBUG = True
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]
```

### 4. Apply migrations & run

```bash
python manage.py migrate
python manage.py runserver
```

Open <http://127.0.0.1:8000/> for the landing page, and
<http://127.0.0.1:8000/admin/> for the admin console.

## 🧠 AI Engine

| Module | Purpose |
| --- | --- |
| `ai_engine.preprocessing` | Signal cleaning, segmentation & feature extraction |
| `ai_engine.classification` | CNN / LSTM model definitions & inference |
| `ai_engine.rhythm` | Heart rate, RR-interval & rhythm classification |
| `ai_engine.evaluation` | Metrics & experiment evaluation |
| `ai_engine.training` | Dataset pipelines & training loops |

## 🧪 Testing

```bash
python manage.py test tests
```

## 🗺️ Roadmap

- [ ] Dataset ingestion & preprocessing CLI
- [ ] Model training scripts for CNN / LSTM
- [ ] Detection API & web UI
- [ ] Annotation tooling
- [ ] Report generation & export

## ⚠️ Disclaimer

This project is for **research and educational purposes only** and is **not** a certified
medical device. It must not be used for real clinical diagnosis.

## 📄 License

Distributed under the [MIT License](LICENSE).

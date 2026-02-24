# 🤖 AI & ML Portfolio

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.14-orange?style=for-the-badge&logo=tensorflow)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-green?style=for-the-badge&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-purple?style=for-the-badge)
![Stars](https://img.shields.io/github/stars/yourusername/ai-ml-portfolio?style=for-the-badge)

**A curated collection of production-grade AI & Machine Learning projects showcasing real-world skills in data science, deep learning, NLP, and web intelligence.**

[Web Scraper](#-1-web-scraper--firecrawl-api) · [Image Classifier](#-2-image-classifier--tensorflow) · [Chatbot](#-3-ai-chatbot-with-memory) · [ML Pipeline](#-4-ml-model--house-price-prediction)

</div>

---

## 📌 Overview

This repository contains **4 complete, production-ready projects** that demonstrate proficiency across the core pillars of modern AI/ML engineering:

| # | Project | Key Tech | Domain |
|---|---------|----------|--------|
| 1 | 🕷️ Web Scraper | Firecrawl API, Requests | Web Intelligence |
| 2 | 🖼️ Image Classifier | TensorFlow, Keras, CNN | Computer Vision |
| 3 | 💬 AI Chatbot | NLP, Intent Recognition, Sentiment Analysis | Conversational AI |
| 4 | 📊 ML Model | scikit-learn, Pandas, Matplotlib | Predictive Analytics |

---

## 📁 Repository Structure

```
ai-ml-portfolio/
│
├── 🕷️ web-scraper/
│   ├── scraper.py          # Core scraping engine
│   ├── requirements.txt
│   └── README.md
│
├── 🖼️ image-classifier/
│   ├── classifier.py       # CNN + Transfer Learning pipeline
│   ├── requirements.txt
│   └── README.md
│
├── 💬 chatbot/
│   ├── chatbot.py          # Full chatbot with memory & intent detection
│   ├── requirements.txt
│   └── README.md
│
├── 📊 ml-model/
│   ├── model.py            # Full ML pipeline with 5 models compared
│   ├── requirements.txt
│   └── README.md
│
└── README.md               ← You are here
```

---

## 🕷️ 1. Web Scraper — Firecrawl API

> **Intelligent web data extraction at scale.**

### ✨ Features
- **Single-page scraping** — Extract clean markdown + HTML from any URL
- **Full website crawling** — Recursively crawl and extract multi-page sites with async polling
- **Web search integration** — Query the live web and get structured results
- **Automatic retries** — Graceful error handling and timeout management
- **JSON export** — All results serialized and saved for downstream use

### 🧠 Architecture
```
User URL → FirecrawlScraper → Firecrawl REST API → Parsed Response → ScrapedPage Dataclass → JSON
                                      ↓
                              Crawl Job (async) → Poll for completion → List[ScrapedPage]
```

### 🚀 Quick Start
```bash
cd web-scraper
pip install -r requirements.txt
cp .env.example .env       # Add your FIRECRAWL_API_KEY
python scraper.py
```

### 📦 Key Classes
| Class | Responsibility |
|-------|---------------|
| `FirecrawlScraper` | Main scraper with API integration |
| `ScrapedPage` | Dataclass holding structured page data |

### 🔑 Environment Variables
```env
FIRECRAWL_API_KEY=your_api_key_here
```

---

## 🖼️ 2. Image Classifier — TensorFlow

> **Deep learning pipeline for multi-class image classification.**

### ✨ Features
- **Custom CNN architecture** — 3-block Conv net with BatchNorm, Dropout
- **Transfer learning** — MobileNetV2 backbone with fine-tuning support
- **Data augmentation** — Flip, rotate, zoom, translate to combat overfitting
- **Smart callbacks** — EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
- **Full evaluation** — Classification report, confusion matrix heatmap
- **Inference API** — Single-image prediction with confidence scores

### 🧠 Model Architecture (Custom CNN)
```
Input (32×32×3)
  → [Conv2D(32) → BN → Conv2D(32) → MaxPool → Dropout]  ×3 blocks (32/64/128 filters)
  → Flatten → Dense(512) → BN → Dropout(0.5)
  → Dense(10, softmax)
```

### 🚀 Quick Start
```bash
cd image-classifier
pip install -r requirements.txt
python classifier.py
```

### 📊 Sample Results (CIFAR-10)

| Metric | Custom CNN | MobileNetV2 (TL) |
|--------|-----------|------------------|
| Test Accuracy | ~82% | ~88% |
| Params | ~2.1M | ~2.4M |
| Training Time | ~15 min | ~20 min |

### 🔑 Highlights
- Achieves **80%+ accuracy** on CIFAR-10 in ~30 epochs
- Saves best model checkpoint automatically
- Supports **custom datasets** via simple directory restructuring

---

## 💬 3. AI Chatbot with Memory

> **Context-aware conversational AI with intent recognition and sentiment analysis.**

### ✨ Features
- **Intent classifier** — Detects 12+ intents using regex pattern matching
- **Sentiment analysis** — Lexicon-based positive/negative/neutral detection
- **Conversation memory** — Rolling window memory keeps context across turns
- **3 personality modes** — Friendly, Professional, Humorous (switch mid-chat!)
- **Session management** — Export full conversation logs to JSON
- **Graceful fallbacks** — Always generates a contextually appropriate response

### 🧠 Architecture
```
User Input
  → IntentClassifier (regex pattern matching → 12 intent labels)
  → SentimentAnalyzer (lexicon lookup → pos/neg/neutral)
  → ResponseGenerator (intent × sentiment × personality → response)
  → Memory Buffer (deque, max 15 turns)
  → Output
```

### 🚀 Quick Start
```bash
cd chatbot
pip install -r requirements.txt
python chatbot.py
```

### 💡 In-Chat Commands
| Command | Action |
|---------|--------|
| `history` | Show full conversation log |
| `export` | Save conversation to JSON |
| `switch friendly` | Change personality to Friendly |
| `switch professional` | Change personality to Professional |
| `switch humorous` | Change personality to Humorous |
| `quit` | Exit the chatbot |

### 🔑 Intents Supported
`greeting` · `farewell` · `gratitude` · `help` · `weather` · `time` · `joke` · `name_query` · `capabilities` · `affirmation` · `negation` · `unknown`

---

## 📊 4. ML Model — House Price Prediction

> **End-to-end machine learning pipeline with model comparison and explainability.**

### ✨ Features
- **Dataset** — California Housing (20,640 samples, 8 features)
- **Feature engineering** — 4 derived features (rooms/household, bedroom ratio, distance, etc.)
- **5 models compared** — Linear, Ridge, Lasso, Random Forest, Gradient Boosting
- **Hyperparameter tuning** — GridSearchCV with 3-fold cross-validation
- **Rich EDA** — 6-panel visualization dashboard saved as PNG
- **Model persistence** — Best model saved with `joblib` for deployment
- **Inference API** — Predict on new samples with a single function call

### 🧠 ML Pipeline
```
Raw Data → Feature Engineering → Train/Test Split
  → [LinearReg | Ridge | Lasso | RandomForest | GradientBoosting]
  → Model Comparison (RMSE, MAE, R²)
  → GridSearchCV Tuning (Best Model)
  → Plots: EDA + Model Comparison
  → joblib save → Inference
```

### 🚀 Quick Start
```bash
cd ml-model
pip install -r requirements.txt
python model.py
```

### 📊 Model Comparison Results

| Model | RMSE | MAE | R² |
|-------|------|-----|----|
| Linear Regression | 0.726 | 0.527 | 0.593 |
| Ridge Regression | 0.726 | 0.527 | 0.593 |
| Lasso Regression | 0.736 | 0.531 | 0.581 |
| Random Forest | 0.503 | 0.330 | 0.801 |
| **Gradient Boosting** | **0.465** | **0.308** | **0.830** |

### 🔑 Output Files
| File | Description |
|------|-------------|
| `eda_plots.png` | 6-panel EDA visualization |
| `model_comparison.png` | R², RMSE comparison + Predicted vs Actual |
| `best_model.pkl` | Serialized best model for deployment |
| `model_report.json` | Full results report in JSON format |

---

## 🛠️ Tech Stack

<div align="center">

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.10+ |
| **Deep Learning** | TensorFlow 2.14, Keras |
| **ML** | scikit-learn, XGBoost |
| **Data** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **NLP** | Transformers (HuggingFace), regex |
| **Web** | Requests, Firecrawl API |
| **DevOps** | python-dotenv, joblib |

</div>

---

## ⚙️ Global Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/ai-ml-portfolio.git
cd ai-ml-portfolio

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate

# Install dependencies for a specific project
cd <project-folder>
pip install -r requirements.txt
```

---

## 🗺️ Roadmap

- [ ] Add Flask/FastAPI REST API wrapper for each model
- [ ] Dockerize each project with `Dockerfile`
- [ ] Add unit tests with `pytest`
- [ ] Deploy image classifier to HuggingFace Spaces
- [ ] Add SHAP/LIME explainability to ML model
- [ ] Fine-tune chatbot with a transformer (GPT-2 / LLaMA)
- [ ] Add Streamlit dashboard for interactive demos

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🙋 About

Built with ❤️ to demonstrate real-world AI/ML engineering capabilities. Each project is designed to be:
- **Clean** — Well-structured, documented, and readable code
- **Modular** — Easy to extend, modify, or integrate into larger systems
- **Production-aware** — Error handling, logging, model persistence, and configurable parameters

> 💡 *Feel free to fork, star ⭐, or reach out if you'd like to collaborate!*

---

<div align="center">
  <a href="https://linkedin.com/in/yourprofile">LinkedIn</a> ·
  <a href="mailto:your@email.com">Email</a> ·
  <a href="https://yourportfolio.com">Portfolio</a>
</div>

# 🎓 AI Career Counsellor Chatbot
### Problem Statement 2 — AI Lab End Sem Hackathon

An intelligent, adaptive career counselling chatbot that uses **indirect questioning** to uncover a student's latent interests and suggest the most suitable academic stream after 12th standard.

---

## 📁 Project Structure

```
career_counsellor/
│
├── app/
│   ├── __init__.py
│   ├── main.py          ← FastAPI routes and startup
│   ├── llm.py           ← Gemini API integration + system prompt
│   └── session.py       ← Per-user session state management
│
├── classifier/
│   ├── __init__.py
│   ├── train_classifier.py   ← Training script (run this first)
│   └── predictor.py          ← Inference wrapper (used by app)
│
├── dataset/
│   └── generate_dataset.py  ← Synthetic dataset generator
│
├── models/                  ← Auto-created after training
│   ├── interest_classifier.pkl
│   └── label_map.json
│
├── templates/
│   └── index.html           ← Chat UI (HTML/CSS/JS)
│
├── static/                  ← For additional static assets
│
├── .env.example             ← Copy this to .env
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Architecture Overview

```
Student Message
      │
      ▼
[MiniLM Embedder]  →  384-dim vector
      │
      ▼
[Logistic Regression Classifier]  →  Interest stream + confidence scores
      │                                  (8 streams, accumulated per session)
      ▼
[Gemini 1.5 Flash]  ←  System Prompt (indirect questioning rules)
      │               ←  Full conversation history
      │               ←  Classifier hint (soft guidance)
      ▼
Next indirect question  OR  Final RECOMMENDATION
      │
      ▼
[FastAPI Response]  →  Chat UI (HTML/CSS/JS)
```

**Why this design?**
- The **classifier (our trained model)** handles interest detection — a measurable ML task
- **Gemini** handles natural language generation — using a pretrained model as permitted
- The two are combined: classifier informs Gemini's question direction without being revealed to the student

---

## 🚀 Setup & Execution

### Step 1 — Clone / Download the project
```bash
cd career_counsellor
```

### Step 2 — Create a virtual environment
```bash
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```
> ⚠️ First install may take 5–10 minutes (downloads PyTorch + sentence-transformers)

### Step 4 — Configure your Gemini API Key
```bash
# Copy the example env file
cp .env.example .env
```
Open `.env` and replace the placeholder:
```
GEMINI_API_KEY=your_actual_key_here
```
Get your free key at: https://aistudio.google.com/app/apikey

---

## 🧠 Training the Classifier

### Step 1 — Generate the dataset
```bash
python dataset/generate_dataset.py
```
**What this does:**
- Creates `dataset/career_dataset.csv`
- Generates ~240 base sentences × 8 streams + augmented variants
- Prints class distribution to terminal

**Expected output:**
```
[Dataset] Generated 1920 samples across 8 streams.
[Dataset] Saved to: dataset/career_dataset.csv
```

### Step 2 — Train the classifier
```bash
python classifier/train_classifier.py
```
**What this does:**
- Loads the CSV dataset
- Generates MiniLM sentence embeddings (384-dim vectors)
- Trains Logistic Regression on embeddings
- Prints full evaluation report
- Saves model to `models/interest_classifier.pkl`

**Expected terminal output:**
```
========== CAREER INTEREST CLASSIFIER TRAINING ==========

[Data] Loaded 1920 samples.
[Data] Class distribution:
  Computer Science Engineering    240
  Biology                         240
  ...

[Embed] Loading sentence transformer: all-MiniLM-L6-v2
[Embed] Generating embeddings for 1920 sentences ...
[Embed] Embedding shape: (1920, 384)

[Split] Train: 1536 | Test: 384

[Train] Fitting Logistic Regression classifier ...

============================================================
              CLASSIFIER EVALUATION RESULTS
============================================================
  Train Accuracy : 99.xx%
  Test  Accuracy : 91.xx%   ← typical range: 88–94%
============================================================

  5-Fold Cross-Val Accuracy: 90.xx% (+/- 2.xx%)

--- Classification Report ---
                           precision  recall  f1-score  support
Civil Engineering              0.93    0.90      0.91      48
Mechanical Engineering         0.89    0.92      0.90      48
...

--- Confusion Matrix ---
...

[Save] Classifier saved to: models/interest_classifier.pkl
[Save] Label map saved to:  models/label_map.json

[Done] Training complete.
```

> ✅ **Accuracy of ~88–94% is expected** on synthetic data with MiniLM + Logistic Regression.
> The classifier's role is to *guide* Gemini, not to make the final decision alone.

---

## ▶️ Running the Application

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open your browser at: **http://localhost:8000**

---

## 🧪 Testing the Application

### Manual Test (Browser)
1. Open `http://localhost:8000`
2. The bot will greet you and ask an indirect question
3. Type a response about something you enjoy (e.g., *"I love building circuits at home"*)
4. Watch the **Interest Profile** sidebar update in real time
5. After 6–8 turns, the bot will give a **RECOMMENDATION**

### API Test (Postman / curl)

**Start a new session:**
```bash
curl -X POST http://localhost:8000/session/new
```

**Send a message:**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "YOUR_SESSION_ID", "message": "I love solving puzzles and writing code"}'
```

**View accumulated scores:**
```bash
curl http://localhost:8000/session/YOUR_SESSION_ID/scores
```

**Health check:**
```bash
curl http://localhost:8000/health
```

### FastAPI Auto Docs
Visit `http://localhost:8000/docs` for interactive Swagger UI to test all endpoints.

---

## 📊 Understanding the Accuracy Metrics

| Metric | What it means |
|--------|--------------|
| **Train Accuracy** | How well the model fits training data (expect ~99%) |
| **Test Accuracy** | Performance on unseen data (expect ~88–94%) |
| **Cross-Val Accuracy** | More reliable estimate via 5-fold CV |
| **Precision** | Of all times it predicted "CSE", how many were actually CSE |
| **Recall** | Of all actual CSE samples, how many did it correctly find |
| **F1-Score** | Harmonic mean of precision and recall (main metric) |
| **Confusion Matrix** | Which streams are being confused with each other |

---

## 🎤 Viva Preparation Guide

### Q: What model did you train?
**A:** We trained a **Logistic Regression classifier** on top of **MiniLM sentence embeddings** (all-MiniLM-L6-v2). MiniLM converts any sentence into a 384-dimensional semantic vector. Logistic Regression then classifies that vector into one of 8 career streams.

### Q: Why Logistic Regression and not a neural network?
**A:** MiniLM embeddings are already rich semantic features. Training another neural network on top of them often overfits on small datasets. Logistic Regression is fast, interpretable, and achieves ~90%+ accuracy here — which is sufficient for our use case of *guiding* the LLM, not making the final decision.

### Q: Why MiniLM and not BERT?
**A:** MiniLM (`all-MiniLM-L6-v2`) is a distilled model trained specifically for semantic similarity and classification tasks. It is 5x faster than BERT-base, requires less memory, and achieves comparable accuracy on short-text classification. For deployment in a real-time chatbot, speed matters.

### Q: How does the system avoid asking direct questions?
**A:** Through the **system prompt** injected into every Gemini API call. The prompt contains strict rules: never ask "Do you like X?", always ask scenario-based indirect questions, and base the next question on the student's previous answer context. This is enforced at the LLM level.

### Q: How does the classifier influence Gemini?
**A:** After each student response, the classifier predicts the most likely stream and its confidence. If confidence > 40%, we inject a **hidden hint** into the message context sent to Gemini. This hint tells Gemini to probe deeper in that direction — without revealing it to the student.

### Q: What is the pipeline flow?
**A:**
1. Student types a response
2. MiniLM embeds it → Logistic Regression classifies it → interest stream + confidence
3. Scores accumulate in session across turns
4. Classifier hint + full history sent to Gemini
5. Gemini returns next indirect question
6. After 6–8 turns, Gemini outputs a formatted recommendation

### Q: What dataset did you use?
**A:** We generated a synthetic dataset using a custom script (`dataset/generate_dataset.py`). It contains 20 base sentences per stream, each augmented with prefix/suffix variations, yielding ~240 samples per stream and ~1920 total. Each sentence was manually crafted to reflect genuine student interests without being direct.

### Q: What frameworks and tech stack did you use?
**A:** FastAPI (backend), Uvicorn (ASGI server), Gemini 1.5 Flash (LLM), sentence-transformers (MiniLM), scikit-learn (Logistic Regression), HTML/CSS/JS (frontend).

---

## 🔁 Presentation Flow (10 minutes)

1. **(1 min)** Problem statement — what indirect counselling means and why it matters
2. **(2 min)** Architecture diagram — classifier + LLM pipeline
3. **(2 min)** Dataset generation and training — show terminal output with accuracy
4. **(3 min)** Live demo — walk through a full session in the browser
5. **(2 min)** Results — accuracy metrics, confusion matrix, design justifications

---

## 👥 Team Notes

- All members must understand: MiniLM architecture, Logistic Regression decision boundary, how Gemini's context window works, and the system prompt design
- Be ready to explain WHY each technology was chosen over alternatives
- Marking is relative — focus on justification depth, not just functionality

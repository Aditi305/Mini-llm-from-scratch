# Mini LLM from Scratch 🧠✨

This project is a **character-level Transformer-based Language Model** built completely from scratch using **PyTorch**, without using pretrained models.

## 🚀 Features
- Custom character tokenizer
- Autoregressive language modeling
- Self-attention mechanism (GPT-style)
- Positional embeddings
- Text generation
- Trained on a custom text dataset

## 🏗️ Architecture
- Embedding Layer
- Positional Encoding
- Self-Attention
- Feed Forward Network
- Layer Normalization
- Linear Output Head

## 📂 Project Structure
My_LLM/
│
├── data/
│ └── text.txt
├── model/
│ └── mini_llm.py
├── train/
│ └── train_mini.py
├── chat/
│ └── chat.py
└── README.md


## ▶️ How to Run

### Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
pip install torch


python -m train.train_mini

python -m chat.chat

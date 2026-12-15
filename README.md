# LEX·ITE Studio (Versi Ringan & Cepat)

Aplikasi web berbasis Python (Flask) untuk evaluasi komparatif model leksikal (**TF-IDF**, **Okapi BM25**) dan **IndoBERT + Adaptive Query Expansion (Word2Vec/FastText)** pada korpus dokumen hukum **JDIH Komdigi & UU ITE Indonesia** (`jdih_komdigi.csv`).

## Cara Menjalankan di Terminal VS Code
```bash
python -m venv venv
# Aktifkan virtual environment:
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Windows CMD: venv\Scripts\activate.bat
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
python app.py
```
Buka browser pada `http://127.0.0.1:5000`.

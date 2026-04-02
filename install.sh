#!/bin/bash
# ForecastIQ Pro — Installation
set -e

echo "═══════════════════════════════════════════"
echo "   ForecastIQ Pro — Installation"
echo "═══════════════════════════════════════════"

# Python check
python3 --version || { echo "Python 3 requis"; exit 1; }

# Virtual env
if [ ! -d "venv" ]; then
    echo "→ Création de l'environnement virtuel..."
    python3 -m venv venv
fi

source venv/bin/activate

echo "→ Installation des dépendances..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

# Copy .env if not exists
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "→ Fichier .env créé. Renseignez ANTHROPIC_API_KEY pour activer le Copilot IA."
fi

echo ""
echo "✅ Installation terminée!"
echo ""
echo "Pour lancer l'application:"
echo "   source venv/bin/activate"
echo "   streamlit run app.py"
echo ""
echo "URL: http://localhost:8501"

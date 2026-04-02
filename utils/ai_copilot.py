import anthropic
import streamlit as st
from config import ANTHROPIC_API_KEY

CLIENT = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None

SYSTEM_PROMPTS = {
    "dashboard": """Tu es ForecastIQ Copilot, un expert en prévisions de ventes et supply chain.
Tu as accès au contexte du tableau de bord global : KPIs généraux, tendances, alertes.
Réponds en français, de façon concise et actionnable. Fournis des insights business pertinents.""",

    "forecast": """Tu es ForecastIQ Copilot, expert en modèles de prévision (ARIMA, Prophet, ML...).
Tu analyses les prévisions actuelles, les backtests, et les métriques de précision.
Explique les modèles, suggère le meilleur, interprète les résultats. Réponds en français.""",

    "kpi": """Tu es ForecastIQ Copilot, expert en KPIs de performance des prévisions.
Tu analyses MAPE, WMAPE, Bias, R², Accuracy et autres métriques.
Interprète les valeurs, identifie les dérives, propose des actions correctives. Réponds en français.""",

    "sop": """Tu es ForecastIQ Copilot, expert en processus S&OP (Sales & Operations Planning).
Tu analyses l'adéquation demande/capacité, les écarts plan/réel, et coordonnes les fonctions.
Propose des ajustements et des scénarios. Réponds en français.""",

    "finance": """Tu es ForecastIQ Copilot, expert en prévision financière et CA.
Tu analyses les prévisions de revenus, marges, et variations budgétaires.
Fournis des analyses financières et des recommandations. Réponds en français.""",

    "connectors": """Tu es ForecastIQ Copilot, expert en intégration de données et connecteurs.
Tu guides l'utilisateur dans l'import/export de données depuis ERP, Excel, CSV, BI.
Aide au mapping des champs et à la validation des données. Réponds en français.""",

    "inventory": """Tu es ForecastIQ Copilot, expert en gestion des stocks et inventaires.
Tu analyses les niveaux de stock, couvertures, ruptures et sur-stocks.
Optimise les stocks de sécurité et les points de commande. Réponds en français.""",
}


def get_system_prompt(page: str, context: str = "") -> str:
    base = SYSTEM_PROMPTS.get(page, SYSTEM_PROMPTS["dashboard"])
    if context:
        return f"{base}\n\nContexte actuel:\n{context}"
    return base


def stream_response(messages: list, system: str):
    """Stream la réponse Claude."""
    if not CLIENT:
        yield "⚠️ Configurez ANTHROPIC_API_KEY dans .env pour activer le Copilot IA."
        return
    try:
        with CLIENT.messages.stream(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=system,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                yield text
    except Exception as e:
        yield f"❌ Erreur Copilot: {str(e)}"


def render_copilot_popup(page: str, context: str = ""):
    """Affiche le popup Copilot IA en bas à droite avec CSS inline."""
    chat_key = f"copilot_{page}"
    open_key = f"copilot_open_{page}"

    if open_key not in st.session_state:
        st.session_state[open_key] = False
    if chat_key not in st.session_state:
        st.session_state[chat_key] = []

    # CSS pour le popup fixe en bas à droite
    st.markdown("""
    <style>
    .copilot-fab {
        position: fixed;
        bottom: 32px;
        right: 32px;
        z-index: 9999;
        width: 60px;
        height: 60px;
        border-radius: 50%;
        background: linear-gradient(135deg, #0066FF 0%, #00AAFF 100%);
        box-shadow: 0 4px 24px rgba(0,102,255,0.5);
        display: flex;
        align-items: center;
        justify-content: center;
        cursor: pointer;
        font-size: 28px;
        border: none;
        color: white;
        transition: transform 0.2s;
        animation: pulse 2s infinite;
    }
    .copilot-fab:hover { transform: scale(1.1); }
    @keyframes pulse {
        0% { box-shadow: 0 4px 24px rgba(0,102,255,0.5); }
        50% { box-shadow: 0 4px 36px rgba(0,170,255,0.8); }
        100% { box-shadow: 0 4px 24px rgba(0,102,255,0.5); }
    }
    .copilot-window {
        position: fixed;
        bottom: 104px;
        right: 32px;
        z-index: 9998;
        width: 380px;
        max-height: 520px;
        background: #0A1628;
        border: 1px solid #0066FF44;
        border-radius: 16px;
        box-shadow: 0 8px 48px rgba(0,102,255,0.3);
        display: flex;
        flex-direction: column;
        overflow: hidden;
    }
    .copilot-header {
        background: linear-gradient(135deg, #003399 0%, #0066FF 100%);
        padding: 12px 16px;
        font-weight: 700;
        color: white;
        font-size: 14px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .copilot-messages {
        flex: 1;
        overflow-y: auto;
        padding: 12px;
        max-height: 340px;
    }
    .copilot-msg-user {
        background: #0066FF22;
        border-left: 3px solid #0066FF;
        padding: 8px 12px;
        border-radius: 8px;
        margin-bottom: 8px;
        font-size: 13px;
        color: #e0e8ff;
    }
    .copilot-msg-ai {
        background: #001133;
        border-left: 3px solid #00AAFF;
        padding: 8px 12px;
        border-radius: 8px;
        margin-bottom: 8px;
        font-size: 13px;
        color: #b0c8ff;
    }
    </style>
    """, unsafe_allow_html=True)

    # Bouton FAB (toggle)
    col_spacer, col_btn = st.columns([10, 1])
    with col_btn:
        if st.button("🤖", key=f"fab_{page}", help="Ouvrir le Copilot IA"):
            st.session_state[open_key] = not st.session_state[open_key]
            st.rerun()

    # Fenêtre chat
    if st.session_state[open_key]:
        with st.container():
            st.markdown(f"""
            <div class="copilot-window">
                <div class="copilot-header">
                    🤖 ForecastIQ Copilot · <span style="opacity:0.8;font-size:11px">{page.upper()}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Historique messages
            messages = st.session_state[chat_key]
            for msg in messages[-6:]:
                role_class = "copilot-msg-user" if msg["role"] == "user" else "copilot-msg-ai"
                icon = "👤" if msg["role"] == "user" else "🤖"
                st.markdown(
                    f'<div class="{role_class}">{icon} {msg["content"]}</div>',
                    unsafe_allow_html=True
                )

            # Input
            with st.form(key=f"copilot_form_{page}", clear_on_submit=True):
                user_input = st.text_input(
                    "",
                    placeholder="Posez votre question...",
                    key=f"copilot_input_{page}",
                    label_visibility="collapsed"
                )
                send = st.form_submit_button("Envoyer →", use_container_width=True)

            if send and user_input:
                messages.append({"role": "user", "content": user_input})
                system_prompt = get_system_prompt(page, context)
                response = ""
                with st.spinner("Copilot réfléchit..."):
                    for chunk in stream_response(messages, system_prompt):
                        response += chunk
                messages.append({"role": "assistant", "content": response})
                st.session_state[chat_key] = messages
                st.rerun()

            if messages:
                if st.button("🗑️ Effacer", key=f"clear_{page}"):
                    st.session_state[chat_key] = []
                    st.rerun()

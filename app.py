import streamlit as st
import tensorflow as tf
import numpy as np
import json
import re
from pathlib import Path

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

@st.cache_resource
def cargar_modelo():
    modelo = tf.keras.models.load_model(
        BASE / "modelo.keras", compile=False
    )
    with open(BASE / "categorias.json", encoding="utf-8") as f:
        categorias = json.load(f)
    return modelo, categorias

model, categorias = cargar_modelo()

def limpiar_texto(texto):
    texto = texto.lower()
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()

def gestionar_ticket(categoria):
    if any(p in categoria for p in [
        "lost_or_stolen", "not_recognised", "compromised"
    ]):
        return (
            "Seguridad bancaria",
            "Urgente",
            "For your security, please contact the bank immediately "
            "through its official channels to secure your account "
            "and review the reported incident."
        )

    if "charged_twice" in categoria:
        return (
            "Facturación y reclamos",
            "Alta",
            "We are sorry about the duplicate charge. "
            "Our billing team can review the transaction "
            "and determine the appropriate resolution."
        )

    if categoria == "card_arrival":
        return (
            "Gestión de tarjetas",
            "Media",
            "Thank you for contacting us. Our card services "
            "team can check the delivery status of your card."
        )

    if any(p in categoria for p in [
        "refund", "charge", "fee", "reverted"
    ]):
        departamento = "Facturación y reclamos"
        prioridad = "Alta"

    elif any(p in categoria for p in [
        "transfer", "payment", "cash", "top_up"
    ]):
        departamento = "Operaciones bancarias"
        prioridad = "Media"

    elif any(p in categoria for p in [
        "card", "pin", "atm"
    ]):
        departamento = "Gestión de tarjetas"
        prioridad = "Media"

    elif any(p in categoria for p in [
        "verify", "verification", "identity", "passcode"
    ]):
        departamento = "Soporte técnico y verificación"
        prioridad = "Media"

    else:
        departamento = "Atención al cliente"
        prioridad = "Normal"

    asunto = categoria.replace("_", " ")

    respuesta = (
        f"Thank you for contacting our support team regarding "
        f"{asunto}. Your request requires review by the "
        f"appropriate department. Please use our official "
        f"support channels for further assistance."
    )

    return departamento, prioridad, respuesta


st.sidebar.title("🎧 HelpDesk AI")
st.sidebar.markdown("**Universidad Tecnológica de Honduras**")
st.sidebar.write("Estudiante: Waldina Aguilar Vásquez")
st.sidebar.write("Computación en la Nube")
st.sidebar.write("Docente: Ing. Asalia Zavala")
st.sidebar.divider()
st.sidebar.success("Modelo neuronal cargado")
st.sidebar.write("Dataset: Banking77")
st.sidebar.write("Categorías: 77")
st.sidebar.write("Entrenamiento: 5 epochs")

st.title("🎧 HelpDesk AI")
st.subheader("Enrutador inteligente de tickets bancarios")

st.write(
    "Clasifica solicitudes de clientes, identifica el "
    "departamento responsable y genera respuestas sugeridas."
)

c1, c2, c3 = st.columns(3)
c1.metric("Categorías", 77)
c2.metric("Registros originales", "13,083")
c3.metric("Epochs", 5)

st.divider()

ejemplos = [
    "Escribir mi propio ticket",
    "My bank card has not arrived yet.",
    "I lost my card and need to block it immediately.",
    "I was charged twice for the same payment."
]

ejemplo = st.selectbox("Seleccionar un ejemplo", ejemplos)

ticket = st.text_area(
    "Ingrese el ticket en inglés",
    value="" if ejemplo == ejemplos[0] else ejemplo,
    height=150,
    placeholder="Describe your banking issue..."
)

if st.button("🔍 Analizar ticket", type="primary"):

    texto = limpiar_texto(ticket)

    if not texto:
        st.warning("Ingrese una solicitud válida.")

    else:
        with st.spinner("Analizando solicitud..."):
            pred = model.predict(
                tf.constant([texto]), verbose=0
            )[0]

        indice = int(np.argmax(pred))
        categoria = categorias[indice]
        confianza = float(pred[indice])

        departamento, prioridad, respuesta = gestionar_ticket(
            categoria
        )

        st.success("Ticket analizado correctamente")

        a, b = st.columns(2)

        a.metric("Confianza", f"{confianza:.2%}")
        b.metric("Prioridad sugerida", prioridad)

        st.progress(confianza)

        st.markdown("### Resultado de clasificación")
        st.write("**Categoría:**", categoria.replace("_", " "))
        st.write("**Departamento:**", departamento)

        if confianza < 0.60:
            st.warning(
                "Confianza baja. Se recomienda revisión humana."
            )

        st.markdown("### Respuesta sugerida al cliente")
        st.code(respuesta, language=None)

        st.download_button(
            "📥 Descargar respuesta",
            data=respuesta,
            file_name="respuesta_ticket.txt",
            mime="text/plain"
        )

st.divider()
st.caption(
    "Proyecto académico UTH | Waldina Aguilar Vásquez | "
    "HelpDesk AI 2026"
)

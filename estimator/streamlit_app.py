import os
import time
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# Cargar variables de entorno desde .env (usado en el repositorio)
load_dotenv()

# Configuración de la página
st.set_page_config(
    page_title="Estimador de Software CAG",
    page_icon="💻",
    layout="wide"
)

st.title("💻 Estimador de Esfuerzo de Software (CAG)")
st.caption("Pega la transcripción de una reunión para obtener una estimación técnica detallada.")

# ==============================================================================
# 1. CONFIGURACIÓN DE PROMPTS Y CONTEXTO ESTÁTICO (CAG)
# Sustituye estas constantes por las que tienes en tu carpeta ai-service/
# ==============================================================================
SYSTEM_PROMPT = """Eres un arquitecto de software senior experto en estimación de proyectos.
Tu tarea es analizar transcripciones de reuniones con clientes y generar una estimación de esfuerzo realista.
Debes desglosar la estimación en:
1. Resumen de requisitos funcionales y no funcionales.
2. Desglose de tareas técnicas (Backend, Frontend, Base de datos, Infraestructura/QA).
3. Estimación en horas o puntos de historia por bloque.
4. Riesgos identificados y supuestos."""

CAG_STATIC_CONTEXT = """### Historial de Estimaciones de Referencia (Contexto CAG)
- **Proyecto A (API REST + Autenticación JWT + CRUD básico):** 40 horas (Backend: 24h, DB: 8h, Testing/Deploy: 8h).
- **Proyecto B (Integración con pasarela de pagos Stripe + Webhooks):** 32 horas (Backend: 20h, Seguridad/Pruebas: 12h).
- **Proyecto C (Dashboard analítico en tiempo real):** 60 horas (Frontend: 35h, Backend/Queries: 25h)."""

MODEL_NAME = "gpt-4o-mini"

# ==============================================================================
# 2. GESTIÓN DE API KEY (Compatible con .env y st.secrets)
# ==============================================================================
api_key = os.getenv("OPENAI_API_KEY")
if not api_key and "OPENAI_API_KEY" in st.secrets:
    api_key = st.secrets["OPENAI_API_KEY"]

if not api_key:
    st.error("⚠️ No se encontró `OPENAI_API_KEY`. Configúrala en tu archivo `.env` o en `.streamlit/secrets.toml`.")
    st.stop()

client = OpenAI(api_key=api_key)

# ==============================================================================
# 3. INICIALIZACIÓN DEL ESTADO DE SESIÓN (Nivel 1 y Nivel 3)
# ==============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_metrics" not in st.session_state:
    st.session_state.last_metrics = {
        "model": MODEL_NAME,
        "input_tokens": 0,
        "output_tokens": 0,
        "latency": 0.0
    }

# ==============================================================================
# 4. PANEL LATERAL — CONTEXTO CAG Y MÉTRICAS (Nivel 3)
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Panel de Control CAG")
    
    st.subheader("📊 Métricas de la última llamada")
    col1, col2 = st.columns(2)
    col1.metric("Modelo", st.session_state.last_metrics["model"])
    col2.metric("Tiempo", f"{st.session_state.last_metrics['latency']:.2f} s")
    
    col3, col4 = st.columns(2)
    col3.metric("Tokens Entrada", st.session_state.last_metrics["input_tokens"])
    col4.metric("Tokens Salida", st.session_state.last_metrics["output_tokens"])

    st.divider()
    
    st.subheader("🧠 System Prompt Activo")
    st.text_area(
        label="Instrucciones del sistema (solo lectura)",
        value=SYSTEM_PROMPT,
        height=180,
        disabled=True
    )
    
    st.subheader("📚 Contexto Estático (CAG)")
    st.text_area(
        label="Estimaciones de ejemplo inyectadas (solo lectura)",
        value=CAG_STATIC_CONTEXT,
        height=180,
        disabled=True
    )

# ==============================================================================
# 5. INTERFAZ DE CHAT Y STREAMING (Nivel 1 y Nivel 2)
# ==============================================================================
# Renderizar el historial de mensajes existente
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input del usuario
if prompt := st.chat_input("Pega aquí la transcripción de la reunión o haz una pregunta de seguimiento..."):
    # 1. Guardar y mostrar el mensaje del usuario
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Preparar los mensajes combinando System Prompt + Contexto CAG + Historial
    full_system_instruction = f"{SYSTEM_PROMPT}\n\n{CAG_STATIC_CONTEXT}"
    api_messages = [{"role": "system", "content": full_system_instruction}] + [
        {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
    ]

    # 3. Generador para hacer streaming y capturar métricas de uso al final
    def stream_llm_response():
        start_time = time.time()
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=api_messages,
            stream=True,
            stream_options={"include_usage": True}  # Permite obtener tokens en modo streaming
        )
        for chunk in stream:
            # Si el chunk trae métricas finales de uso (último evento del stream)
            if chunk.usage is not None:
                st.session_state.last_metrics = {
                    "model": MODEL_NAME,
                    "input_tokens": chunk.usage.prompt_tokens,
                    "output_tokens": chunk.usage.completion_tokens,
                    "latency": time.time() - start_time
                }
            # Si el chunk trae texto generado
            if chunk.choices and chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content

    # 4. Mostrar respuesta en tiempo real con st.write_stream
    with st.chat_message("assistant"):
        response = st.write_stream(stream_llm_response())

    # 5. Guardar respuesta en el historial y recargar para actualizar métricas del sidebar
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()

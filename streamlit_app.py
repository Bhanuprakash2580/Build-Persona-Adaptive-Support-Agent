import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.classifier import classify_customer_persona
from src.rag_pipeline import LocalRAGPipeline
from src.generator import generate_adaptive_response


@st.cache_resource
def get_pipeline():
    pipeline = LocalRAGPipeline()
    pipeline.ingest_directory('data')
    return pipeline


def render_sidebar():
    st.sidebar.title('Agent controls')
    st.sidebar.markdown(
        'Use this interface to submit customer support questions, review the detected persona, and see the retrieved knowledge base sources.'
    )
    return st.sidebar.slider('Number of retrieved sources', min_value=1, max_value=5, value=3)


def render_response(persona_result, retrieved_context, response):
    persona = persona_result.get('persona')
    confidence = persona_result.get('confidence')

    st.subheader('Conversation summary')
    col1, col2 = st.columns([2, 1])
    col1.metric('Detected Persona', persona)
    col2.metric('Confidence', f"{confidence:.2f}")

    with st.expander('Retrieved knowledge sources', expanded=True):
        for item in retrieved_context:
            st.write(f"- **{item.get('source')}** — score: {item.get('score'):.2f}")
            st.caption(item.get('text'))

    st.subheader('Agent response')
    st.write(response.get('response'))

    if response.get('escalated'):
        st.warning('Escalation triggered — human handoff generated')
        with st.expander('Handoff summary', expanded=True):
            st.code(response.get('handoff_summary'))


def main():
    st.set_page_config(page_title='Persona-Adaptive Support Agent', layout='wide')
    st.title('Persona-Adaptive Support Agent')
    st.write('Enter a user message below and press **Send** to get a persona-aware support response.')

    top_k = render_sidebar()

    pipeline = get_pipeline()
    user_input = st.text_area('User message', height=160, placeholder='Ask about login, billing, API integration, or account recovery...')

    if st.button('Send'):
        if not user_input.strip():
            st.error('Please enter a message before submitting.')
            return

        with st.spinner('Analyzing message and retrieving context...'):
            persona_result = classify_customer_persona(user_input)
            retrieved_context = pipeline.retrieve_context(user_input, top_k=top_k)
            response = generate_adaptive_response(user_input, persona_result.get('persona'), retrieved_context)

        with st.container():
            render_response(persona_result, retrieved_context, response)


if __name__ == '__main__':
    main()

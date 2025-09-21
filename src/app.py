# app.py
import streamlit as st
import json
import pandas as pd
from query_agent import QueryAgent
from config import COMPANY_MAPPING
import time

# Page configuration
st.set_page_config(
    page_title="Financial Q&A System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2ca02c;
        margin-bottom: 1rem;
    }
    .result-box {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        border-left: 5px solid #1f77b4;
    }
    .source-box {
        background-color: #e9ecef;
        border-radius: 5px;
        padding: 10px;
        margin: 5px 0;
        font-size: 0.9em;
    }
    .company-badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 12px;
        background-color: #1f77b4;
        color: white;
        font-size: 0.8em;
        margin-right: 5px;
    }
    .year-badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 12px;
        background-color: #2ca02c;
        color: white;
        font-size: 0.8em;
        margin-right: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'agent' not in st.session_state:
    st.session_state.agent = None
if 'query_history' not in st.session_state:
    st.session_state.query_history = []
if 'current_result' not in st.session_state:
    st.session_state.current_result = None

# Initialize query agent
@st.cache_resource
def initialize_agent():
    try:
        agent = QueryAgent()
        return agent
    except Exception as e:
        st.error(f"Error initializing agent: {e}")
        return None

# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">📊 Financial Q&A System</h1>', unsafe_allow_html=True)
    st.markdown("""
    **Ask questions about Google, Microsoft, and NVIDIA using their SEC 10-K filings (2022-2024)**
    
    This system uses RAG (Retrieval Augmented Generation) with agent capabilities to answer financial questions.
    """)
    
    # Initialize agent
    if st.session_state.agent is None:
        with st.spinner("🔄 Loading AI agent and vector store..."):
            st.session_state.agent = initialize_agent()
    
    # Sidebar
    with st.sidebar:
        st.header("🏢 Company Information")
        st.info("""
        **Available Companies:**
        - Google (GOOGL)
        - Microsoft (MSFT) 
        - NVIDIA (NVDA)
        
        **Years:** 2022, 2023, 2024
        """)
        
        st.header("📋 Query Examples")
        example_queries = [
            "What was Microsoft's total revenue in 2023?",
            "How did NVIDIA's data center revenue grow from 2022 to 2023?",
            "Which company had the highest operating margin in 2023?",
            "What percentage of Google's revenue came from advertising in 2023?",
            "Compare AI investments mentioned by all three companies"
        ]
        
        for i, example in enumerate(example_queries):
            if st.button(f"Example {i+1}: {example[:30]}...", key=f"example_{i}"):
                st.session_state.query_input = example
        
        st.header("📊 Query History")
        if st.session_state.query_history:
            for i, (query, timestamp) in enumerate(st.session_state.query_history[-5:]):
                st.caption(f"{timestamp}: {query[:50]}...")
                if st.button(f"🔁 Repeat", key=f"repeat_{i}"):
                    st.session_state.query_input = query
        else:
            st.caption("No queries yet")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Query input
        query_input = st.text_input(
            "💬 Ask a financial question:",
            placeholder="e.g., What was Microsoft's revenue in 2023?",
            key="query_input",
            label_visibility="collapsed"
        )
        
        if st.button("🚀 Submit Query", type="primary", use_container_width=True):
            if query_input and st.session_state.agent:
                with st.spinner("🔍 Analyzing your question..."):
                    try:
                        start_time = time.time()
                        result = st.session_state.agent.answer_query(query_input)
                        processing_time = time.time() - start_time
                        
                        st.session_state.current_result = result
                        st.session_state.query_history.append((query_input, time.strftime("%H:%M:%S")))
                        
                        # Store processing time
                        st.session_state.current_result['processing_time'] = f"{processing_time:.2f}s"
                        
                    except Exception as e:
                        st.error(f"Error processing query: {e}")
                        st.session_state.current_result = {
                            "query": query_input,
                            "error": str(e),
                            "answer": "Unable to process query due to an error"
                        }
            elif not query_input:
                st.warning("Please enter a question")
            else:
                st.error("Agent not initialized properly")
    
    with col2:
        st.markdown('<h3 class="sub-header">📈 Quick Stats</h3>', unsafe_allow_html=True)
        if st.session_state.current_result:
            result = st.session_state.current_result
            st.metric("Processing Time", result.get('processing_time', 'N/A'))
            st.metric("Sub-queries", len(result.get('sub_queries', [])))
            st.metric("Sources Found", len(result.get('sources', [])))
        else:
            st.info("Submit a query to see stats")
    
    # Display results
    if st.session_state.current_result:
        result = st.session_state.current_result
        
        st.markdown("---")
        st.markdown(f'<h3 class="sub-header">📋 Results for: "{result["query"]}"</h3>', unsafe_allow_html=True)
        
        # Answer section
        with st.expander("💡 Answer", expanded=True):
            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                st.markdown(f'<div class="result-box">{result["answer"]}</div>', unsafe_allow_html=True)
                
                if "reasoning" in result:
                    with st.expander("🤔 Reasoning"):
                        st.write(result["reasoning"])
        
        # Sources section
        if result.get('sources'):
            with st.expander("📚 Sources", expanded=True):
                for i, source in enumerate(result['sources']):
                    st.markdown(f"""
                    <div class="source-box">
                        <b>Source {i+1}:</b><br>
                        <span class="company-badge">{source.get('company', 'N/A')}</span>
                        <span class="year-badge">{source.get('year', 'N/A')}</span><br>
                        {source.get('excerpt', 'No excerpt available')}
                    </div>
                    """, unsafe_allow_html=True)
        
        # Sub-queries section
        if result.get('sub_queries'):
            with st.expander("🔍 Query Decomposition"):
                st.write("The agent broke down your question into these sub-queries:")
                for i, sub_query in enumerate(result['sub_queries']):
                    st.code(f"{i+1}. {sub_query}")
        
        # Raw JSON (for debugging)
        with st.expander("📄 Raw JSON Response"):
            st.json(result)
    
    # Sample queries section
    st.markdown("---")
    st.markdown('<h3 class="sub-header">🎯 Try These Sample Queries</h3>', unsafe_allow_html=True)
    
    sample_cols = st.columns(5)
    sample_queries = [
        ("Revenue 2023", "What was Microsoft's total revenue in 2023?"),
        ("Revenue Growth", "How did NVIDIA's data center revenue grow from 2022 to 2023?"),
        ("Operating Margin", "Which company had the highest operating margin in 2023?"),
        ("Revenue Percentage", "What percentage of Google's revenue came from advertising in 2023?"),
        ("AI Investments", "Compare AI investments mentioned by all three companies")
    ]
    
    for i, (title, query) in enumerate(sample_queries):
        with sample_cols[i]:
            if st.button(f"**{title}**\n\n{query[:50]}...", help=query, use_container_width=True):
                st.session_state.query_input = query
                st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Built with ❤️ using Streamlit, ChromaDB, and Sentence Transformers</p>
    <p>Data Source: SEC EDGAR 10-K Filings (2022-2024)</p>
</div>
""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
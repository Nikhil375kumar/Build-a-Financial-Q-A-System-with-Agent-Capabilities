# query_agent.py
import groq
import json
import re
from config import GROQ_API_KEY, LLM_MODEL, COMPANY_MAPPING
from vector_store import VectorStore
from sentence_transformers import SentenceTransformer
import numpy as np

class QueryAgent:
    def __init__(self):
        self.groq_client = groq.Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY and GROQ_API_KEY != "your_groq_api_key_here" else None
        self.vector_store = VectorStore()
        
        # Initialize embedding model for query encoding
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize the vector store collection
        self.collection = self.vector_store.client.get_collection("sec_filings")
        self.system_prompt = """You are a financial analyst AI. Your task is to:
        1. Decompose complex financial questions about Google, Microsoft, and NVIDIA
        2. Retrieve relevant information from SEC 10-K filings
        3. Synthesize accurate answers with proper sources
        4. Always respond in the specified JSON format"""
    
    def get_query_embedding(self, query: str):
        """Get embedding for a query using the local model"""
        try:
            embedding = self.embedding_model.encode([query], convert_to_numpy=True)
            return embedding[0].tolist()
        except Exception as e:
            print(f"❌ Error getting query embedding: {e}")
            raise
    
    def decompose_query(self, query: str):
        """Use LLM to decompose complex queries into sub-queries"""
        if not self.groq_client:
            # Fallback: simple decomposition without LLM
            return self.simple_decomposition(query)
        
        prompt = f"""
        Analyze this financial query about SEC 10-K filings and break it down into 2-5 simple search queries.
        Focus on extracting key financial metrics, company names, and years.

        Query: {query}

        Guidelines:
        1. Each sub-query should be a simple natural language question or keyword search
        2. Include company names and years when mentioned
        3. Focus on financial metrics like revenue, margin, growth, etc.
        4. Keep queries concise and searchable

        Examples:
        - Input: "What was Microsoft's revenue in 2023?"
          Output: ["Microsoft revenue 2023"]

        - Input: "Compare NVIDIA's data center revenue growth 2022 to 2023"
          Output: ["NVIDIA data center revenue 2022", "NVIDIA data center revenue 2023"]

        Return JSON format: {{"sub_queries": ["query1", "query2", ...], "companies": ["company1", ...], "years": ["year1", ...]}}
        """
        
        try:
            response = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=LLM_MODEL,
                response_format={"type": "json_object"},
                temperature=0.1  # Lower temperature for more deterministic results
            )
            
            result = json.loads(response.choices[0].message.content)
            
            # Extract just the query strings if they're complex objects
            sub_queries = result.get("sub_queries", [])
            cleaned_sub_queries = []
            
            for sub_query in sub_queries:
                if isinstance(sub_query, dict):
                    # Extract query from complex objects
                    if "query" in sub_query:
                        cleaned_sub_queries.append(sub_query["query"])
                    elif "text" in sub_query:
                        cleaned_sub_queries.append(sub_query["text"])
                    else:
                        # Use the first string value found
                        for value in sub_query.values():
                            if isinstance(value, str):
                                cleaned_sub_queries.append(value)
                                break
                elif isinstance(sub_query, str):
                    cleaned_sub_queries.append(sub_query)
                else:
                    # Fallback: use the string representation
                    cleaned_sub_queries.append(str(sub_query))
            
            # Ensure we have at least one sub-query
            if not cleaned_sub_queries:
                cleaned_sub_queries = [query]
            
            result["sub_queries"] = cleaned_sub_queries
            
            # Extract companies and years more reliably
            companies = result.get("companies", [])
            if not companies:
                # Try to extract companies from the query
                for name, code in COMPANY_MAPPING.items():
                    if name in query.lower():
                        companies.append(code)
            
            years = result.get("years", [])
            if not years:
                # Extract years from query
                years = re.findall(r'\b(20[0-9]{2})\b', query)
            
            result["companies"] = companies
            result["years"] = years
            
            return result
            
        except Exception as e:
            print(f"❌ Error in query decomposition: {e}")
            return self.simple_decomposition(query)
    
    def simple_decomposition(self, query: str):
        """Simple fallback decomposition without LLM"""
        # Extract companies
        companies = []
        for name, code in COMPANY_MAPPING.items():
            if name in query.lower():
                companies.append(code)
        
        # Extract years
        years = re.findall(r'\b(20[0-9]{2})\b', query)
        
        # Create simple sub-queries based on query type
        query_lower = query.lower()
        
        if "compare" in query_lower or "growth" in query_lower:
            # Comparative queries
            sub_queries = []
            for company in companies:
                for year in years:
                    sub_queries.append(f"{company} revenue {year}")
        elif "percentage" in query_lower or "%" in query_lower:
            # Percentage queries
            sub_queries = [f"{' '.join(companies)} revenue breakdown {''.join(years)}"]
        else:
            # Simple queries
            sub_queries = [f"{' '.join(companies)} {' '.join(years)} {query}"]
        
        # Fallback if no good decomposition
        if not sub_queries:
            sub_queries = [query]
        
        return {
            "sub_queries": sub_queries,
            "companies": companies,
            "years": years
        }
    
    def execute_sub_query(self, query: str, filters: dict = None):
        """Execute a single search query against the vector store"""
        # Get query embedding using local model
        query_embedding = self.get_query_embedding(query)
        
        # Build the where clause for ChromaDB
        where_clause = {}
        if filters:
            # ChromaDB requires AND conditions to be nested with $and
            and_conditions = []
            if "company" in filters and filters["company"]:
                and_conditions.append({"company": {"$in": filters["company"]}})
            if "year" in filters and filters["year"]:
                and_conditions.append({"year": {"$in": filters["year"]}})
            
            if and_conditions:
                if len(and_conditions) == 1:
                    where_clause = and_conditions[0]
                else:
                    where_clause = {"$and": and_conditions}
        
        # Search the collection
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=5,
                where=where_clause,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results for easier processing
            formatted_results = []
            if results['documents'] and results['documents'][0]:
                for i in range(len(results['documents'][0])):
                    formatted_results.append({
                        "document": results['documents'][0][i],
                        "metadata": results['metadatas'][0][i],
                        "distance": results['distances'][0][i] if results['distances'] and results['distances'][0] else 0
                    })
            
            return formatted_results
        except Exception as e:
            print(f"❌ Error searching vector store: {e}")
            return []
    
    def synthesize_answer(self, query: str, all_results: list):
        """Synthesize final answer from all retrieved results"""
        if not self.groq_client:
            return self.simple_synthesis(query, all_results)
        
        # Flatten the results list
        flat_results = []
        for result_group in all_results:
            flat_results.extend(result_group)
        
        # Sort by distance (lower is better) and take top 5
        flat_results.sort(key=lambda x: x['distance'])
        top_results = flat_results[:5]
        
        if not top_results:
            return {
                "answer": "No relevant information found in the SEC filings.",
                "reasoning": "The search did not return any relevant documents for this query.",
                "sources": []
            }
        
        context = "\n\n".join([
            f"Source: {res['metadata']['company']} {res['metadata']['year']} (Score: {res['distance']:.3f})\nContent: {res['document'][:500]}..."
            for res in top_results
        ])
        
        prompt = f"""
        Based EXCLUSIVELY on the following context from SEC 10-K filings, answer the query accurately.
        Provide specific numbers and comparisons where available.
        If information is not found in the context, clearly state that.
        Include sources for your information.
        
        Query: {query}
        
        Context from SEC filings:
        {context}
        
        Return JSON format: {{
            "answer": "comprehensive answer with specific numbers if available",
            "reasoning": "brief explanation of how you arrived at the answer based on the context",
            "sources": [
                {{
                    "company": "XXX", 
                    "year": "YYYY", 
                    "excerpt": "relevant text excerpt from the filing"
                }}
            ]
        }}
        """
        
        try:
            response = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=LLM_MODEL,
                response_format={"type": "json_object"},
                temperature=0.1  # Lower temperature for more factual responses
            )
            
            result = json.loads(response.choices[0].message.content)
            
            # Ensure sources array exists
            if "sources" not in result:
                result["sources"] = []
            
            return result
        except Exception as e:
            print(f"❌ Error in synthesis: {e}")
            return self.simple_synthesis(query, all_results)
    
    def simple_synthesis(self, query: str, all_results: list):
        """Simple fallback synthesis without LLM"""
        flat_results = []
        for result_group in all_results:
            flat_results.extend(result_group)
        
        flat_results.sort(key=lambda x: x['distance'])
        top_results = flat_results[:3]
        
        if not top_results:
            return {
                "answer": "No relevant information found for this query in the SEC filings.",
                "reasoning": "The search returned no results from the available filings.",
                "sources": []
            }
        
        # Create a simple answer from the top results
        answer_parts = []
        sources = []
        
        for result in top_results:
            company = result['metadata']['company']
            year = result['metadata']['year']
            excerpt = result['document'][:300] + "..."
            
            answer_parts.append(f"{company} {year}: {excerpt}")
            sources.append({
                "company": company,
                "year": year,
                "excerpt": excerpt
            })
        
        answer = "Based on SEC filings: " + " | ".join(answer_parts)
        
        return {
            "answer": answer,
            "reasoning": "Compiled information from the most relevant search results.",
            "sources": sources
        }
    
    def answer_query(self, query: str):
        """Main method to answer any query"""
        print(f"🤔 Processing query: {query}")
        
        try:
            # Step 1: Decompose complex query
            decomposition = self.decompose_query(query)
            sub_queries = decomposition.get("sub_queries", [query])
            companies = decomposition.get("companies", [])
            years = decomposition.get("years", [])
            
            print(f"🔍 Sub-queries: {sub_queries}")
            if companies: print(f"🏢 Companies: {companies}")
            if years: print(f"📅 Years: {years}")
            
            # Step 2: Execute all sub-queries
            all_results = []
            for sub_query in sub_queries:
                filters = {}
                if companies:
                    # Convert company names to uppercase codes
                    company_codes = [COMPANY_MAPPING.get(comp.lower(), comp.upper()) for comp in companies]
                    filters["company"] = company_codes
                if years:
                    # Ensure years are strings
                    year_strs = [str(year) for year in years]
                    filters["year"] = year_strs
                
                results = self.execute_sub_query(sub_query, filters)
                all_results.append(results)
                print(f"✅ Found {len(results)} results for: '{sub_query}'")
            
            # Step 3: Synthesize final answer
            final_answer = self.synthesize_answer(query, all_results)
            
            return {
                "query": query,
                "sub_queries": sub_queries,
                **final_answer
            }
            
        except Exception as e:
            print(f"❌ Error processing query: {e}")
            import traceback
            traceback.print_exc()
            return {
                "query": query,
                "error": str(e),
                "answer": "Unable to process query due to an error",
                "sources": []
            }

# Test function with all required query types
def test_all_queries():
    """Test the agent with all 5 required query types from the assignment"""
    agent = QueryAgent()
    
    test_queries = [
        # 1. Basic Metrics
        "What was Microsoft's total revenue in 2023?",
        
        # 2. YoY Comparison
        "How did NVIDIA's data center revenue grow from 2022 to 2023?",
        
        # 3. Cross-Company
        "Which company had the highest operating margin in 2023?",
        
        # 4. Segment Analysis
        "What percentage of Google's revenue came from advertising in 2023?",
        
        # 5. AI Strategy
        "Compare AI investments mentioned by Microsoft, Google, and NVIDIA in their 2023 10-Ks"
    ]
    
    results = []
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*80}")
        print(f"TEST {i}/5: {query}")
        print(f"{'='*80}")
        
        result = agent.answer_query(query)
        results.append(result)
        
        print(f"\n📋 RESULT:")
        print(json.dumps(result, indent=2))
        print(f"{'='*80}")
    
    return results

if __name__ == "__main__":
    print("🚀 Starting Query Agent Tests")
    print("Testing all 5 required query types from the assignment...")
    
    results = test_all_queries()
    
    print("\n🎯 TEST SUMMARY:")
    print("=" * 50)
    for i, result in enumerate(results, 1):
        status = "✅" if "error" not in result else "❌"
        print(f"{i}. {status} {result['query'][:50]}...")
    
    print("\n✨ Test completed! Check individual results for details.")
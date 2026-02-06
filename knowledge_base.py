import faiss
import json
import numpy as np
import os
import cohere
from pathlib import Path
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.agents import AssistantAgent
from agent import answer_agent_prompt, client, KB_REPHRASE_PROMPT
import asyncio


def extract_answer(response):
    """Extract text answer from agent response - handles multiple response types"""
    try:
        # Method 1: Check for chat_message
        if hasattr(response, "chat_message") and response.chat_message:
            if hasattr(response.chat_message, "content"):
                return response.chat_message.content.strip()
        
        # Method 2: Check for inner_messages (autogen common pattern)
        if hasattr(response, "inner_messages") and response.inner_messages:
            last_message = response.inner_messages[-1]
            if hasattr(last_message, "content"):
                return last_message.content.strip()
        
        # Method 3: Direct content attribute
        if hasattr(response, "content"):
            return response.content.strip()
        
        # Method 4: Message attribute
        if hasattr(response, "message"):
            if isinstance(response.message, str):
                return response.message.strip()
            elif hasattr(response.message, "content"):
                return response.message.content.strip()
        
        # Fallback: Convert to string
        result = str(response).strip()
        print(f"Warning: Using string fallback for response extraction: {result[:100]}")
        return result
        
    except Exception as e:
        print(f"Error extracting answer: {e}")
        return "I'm having trouble formulating an answer."


class PDFKnowledgeBase:
    """Cohere-powered multilingual vector search"""
    
    def __init__(self, store_path="vector_store"):
        self.store_path = Path(store_path)
        
        # Validate paths
        if not self.store_path.exists():
            raise FileNotFoundError(f"Vector store not found: {self.store_path}")
        if not (self.store_path / "index.faiss").exists():
            raise FileNotFoundError(f"FAISS index not found")
        if not (self.store_path / "metadata.json").exists():
            raise FileNotFoundError(f"Metadata not found")
        
        # Initialize Cohere
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError("COHERE_API_KEY not in environment")
        
        print("Initializing Cohere...")
        self.co = cohere.Client(api_key)
        self.model_name = "embed-multilingual-v3.0"

        # Load FAISS
        print("Loading FAISS index...")
        self.index = faiss.read_index(str(self.store_path / "index.faiss"))

        # Load metadata
        print("Loading metadata...")
        with open(self.store_path / "metadata.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        self.text_chunks = data["chunks"]
        self.metadata = data["metadata"]
        self.config = data.get("config", {})
        
        print(f"✓ Loaded {len(self.text_chunks)} chunks")

    def search(self, question, k=4, max_distance=1.5):
        """Search using Cohere multilingual embeddings"""
        try:
            # Embed question
            response = self.co.embed(
                texts=[question],
                model=self.model_name,
                input_type="search_query",
                embedding_types=['float']
            )
            q_embedding = np.array(response.embeddings.float).astype("float32")
            
            # Search
            distances, indices = self.index.search(q_embedding, k)
            
            # Filter results
            results = []
            for i, d in zip(indices[0], distances[0]):
                if i != -1 and d < max_distance:
                    results.append({
                        "text": self.text_chunks[i],
                        "metadata": self.metadata[i] if i < len(self.metadata) else {},
                        "distance": float(d)
                    })
            
            return results
            
        except Exception as e:
            print(f"Search error: {e}")
            return []


class PDFRAGKnowledgeBase:
    """RAG with multilingual support"""
    
    def __init__(self, vector_store):
        self.vector_store = vector_store

    async def ask(self, question: str, language: str = "en", k=4):
        """Ask question and get answer in specified language"""      
        try:
            try:
                print(f"Searching question ({language}): {question}")
                results = self.vector_store.search(question, k=k)
    
    
                # Build context
                context = "\n\n".join([f"[{r['metadata'].get('source', 'PDF')}]\n{r['text']}" for r in results])
                print(f"Found {len(results)} chunks")
    
                # Create agent
                rephrase_agent = AssistantAgent(
                    name="rephrase_agent",
                    system_message=KB_REPHRASE_PROMPT,
                    model_client=client,
                )
                if language == "hi":
                    prompt = f"""दस्तावेज़:
                        {context}
                        
                        प्रश्न: {question}
                        """
                else:
                    prompt = f"""Context:
                        {context}
                        
                        Question: {question}
                        Only answer rephrased question not
                        """
    
                # Get answer
                print("Calling rephrase_agent...")
                response = await rephrase_agent.on_messages(
                    messages=[TextMessage(source="user", content=prompt)],
                    cancellation_token=None,
                )
                
                rephrase_answer = extract_answer(response)
                print(f"✓ Got answer: {rephrase_answer[:50]}...")
                rephrase_question = rephrase_answer
            except Exception as e:
                print(f"❌ Error: {e}")
                import traceback
                traceback.print_exc()
                return "क्षमा करें, त्रुटि हुई।" if language == "hi" else "Sorry, an error occurred."
            # Search
            print(f"Searching rephrase question ({language}): {rephrase_question}")
            results = self.vector_store.search(rephrase_question, k=k)


            # Build context
            context = "\n\n".join([f"[{r['metadata'].get('source', 'PDF')}]\n{r['text']}" for r in results])
            print(f"Found {len(results)} chunks")

            # Create agent
            agent = AssistantAgent(
                name="answer_agent",
                system_message=answer_agent_prompt,
                model_client=client,
            )

            # Build prompt
            if language == "hi":
                prompt = f"""दस्तावेज़:
{context}

प्रश्न: {rephrase_question}

हिंदी में उत्तर दें। केवल दस्तावेज़ का उपयोग करें।"""
            else:
                prompt = f"""Context:
{context}

Question: {rephrase_question}

Answer in English using only the context."""

            # Get answer
            print("Calling answer_agent...")
            response = await agent.on_messages(
                messages=[TextMessage(source="user", content=prompt)],
                cancellation_token=None,
            )
            
            answer = extract_answer(response)
            print(f"✓ Got answer: {answer[:50]}...")
            return answer
            
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            return "क्षमा करें, त्रुटि हुई।" if language == "hi" else "Sorry, an error occurred."


# Sync wrapper for Flask
class PDFRAGKnowledgeBaseSync:
    """Thread-safe synchronous wrapper"""
    
    def __init__(self, vector_store):
        self.rag = PDFRAGKnowledgeBase(vector_store)
    
    def ask_sync(self, question: str, language: str = "en", k=4):
        """Call async ask() synchronously - safe for Flask"""
        try:
            # Try to use existing loop
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # Running loop - use thread pool
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        future = pool.submit(asyncio.run, self.rag.ask(question, language, k))
                        return future.result(timeout=30)
                else:
                    # Loop exists but idle
                    return loop.run_until_complete(self.rag.ask(question, language, k))
            except RuntimeError:
                # No loop - create new
                return asyncio.run(self.rag.ask(question, language, k))
                
        except Exception as e:
            print(f"Sync wrapper error: {e}")
            import traceback
            traceback.print_exc()
            return "तकनीकी समस्या।" if language == "hi" else "Technical issue."


# Test
async def main():
    kb = PDFKnowledgeBase()
    rag = PDFRAGKnowledgeBase(kb)
    
    ans_en = await rag.ask("What is the main topic?", "en")
    print(f"\nEN: {ans_en}\n")
    
    ans_hi = await rag.ask("मुख्य विषय क्या है?", "hi")
    print(f"\nHI: {ans_hi}")


if __name__ == "__main__":
    asyncio.run(main())

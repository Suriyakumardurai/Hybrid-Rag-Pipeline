import re
import os
from semantic_router import Route, SemanticRouter
from semantic_router.encoders import HuggingFaceEncoder # Local open-source routing
from dotenv import load_dotenv

load_dotenv()

# We define route structures with dynamic metadata that we will use in our retrieval later
fact_route = Route(
    name="fact_troubleshooting",
    utterances=[
        "my password is not working",
        "how do i restart the vpn router",
        "I'm locked out of active directory",
        "the building b switch is down",
        "what steps should be taken for packet loss",
        "firmware upgrade on the edge firewall",
        "internal resources are disconnected",
        "mouse request for new hire",
        "fix login issues"
    ]
)

summary_route = Route(
    name="summarization_broad_concepts",
    utterances=[
        "what is the company vision for 2025",
        "summarize the hr onboarding policy",
        "what are the main goals for ai over the next year",
        "tell me about the automated ticket processes",
        "how are we improving customer support broadly",
        "what changes are coming to MTTR reduction",
        "explain the general network ticket lifecycle"
    ]
)

out_of_domain_route = Route(
    name="out_of_domain",
    utterances=[
        "what is the capital of france",
        "hello",
        "how are you",
        "who won the super bowl",
        "tell me a joke",
        "what is the weather like today",
        "who is the president",
        "give me a recipe for pancakes",
        "what is the meaning of life"
    ]
)

# Route Layer using local HuggingFace embeddings for fast intent classification
encoder = HuggingFaceEncoder(name="sentence-transformers/all-MiniLM-L6-v2")
rl = SemanticRouter(encoder=encoder, routes=[fact_route, summary_route, out_of_domain_route], auto_sync="local")

def route_query(query: str) -> dict:
    """
    Takes a query, checks for instant regex bypass.
    If no bypass, relies on semantic router to categorize.
    Returns a dict containing retrieval instructions (alpha and top_k or direct metadata filter).
    """
    
    # 1. Instant Bypass Logic
    ticket_match = re.search(r"TCK-?\d+", query, re.IGNORECASE)
    if ticket_match:
        # Standardize format to TCK-1234
        matched_id = ticket_match.group(0).upper().replace("TCK", "TCK-").replace("--", "-")
        return {
            "strategy": "instant_bypass",
            "filter": {"ticket_ids": {"$in": [matched_id]}},
            "alpha": 0.5,
            "top_k": 5
        }
        
    emp_match = re.search(r"EMP-?\d+", query, re.IGNORECASE)
    if emp_match:
        matched_id = emp_match.group(0).upper().replace("EMP", "EMP-").replace("--", "-")
        return {
            "strategy": "instant_bypass",
            "filter": {"employee_ids": {"$in": [matched_id]}},
            "alpha": 0.5,
            "top_k": 5
        }
        
    # 2. Semantic Routing
    route_result = rl(query)
    
    if route_result.name == "fact_troubleshooting":
        # Precision focused, Keyword heavy
        return {
            "strategy": "vector_search",
            "route_name": route_result.name,
            "alpha": 0.3,
            "top_k": 20,
            "filter": None
        }
    elif route_result.name == "summarization_broad_concepts":
        # Context focused, Semantic heavy
        return {
            "strategy": "vector_search",
            "route_name": route_result.name,
            "alpha": 0.8,
            "top_k": 40,
            "filter": None
        }
    elif route_result.name == "out_of_domain":
        # Out-of-scope worldly queries, skip vector search entirely
        return {
            "strategy": "direct_response",
            "route_name": route_result.name,
            "message": "I am an internal knowledge assistant. I cannot answer general world knowledge or out-of-scope questions."
        }
    else:
        # Default safety net
        return {
            "strategy": "vector_search",
            "route_name": "default",
            "alpha": 0.5,
            "top_k": 20,
            "filter": None
        }

if __name__ == "__main__":
    # Test Bypass
    print("Testing Bypass:", route_query("What is the status of TCK-9942?"))
    print("Testing Bypass EMP:", route_query("Can you look up EMP-1234 records?"))
    
    # Test Intent 1
    print("Testing Fact Query:", route_query("how to fix the building router?"))
    
    # Test Intent 2
    print("Testing Broad Query:", route_query("what are the overall goals for 2025?"))

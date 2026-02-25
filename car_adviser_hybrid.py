import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import pickle
import requests
import networkx as nx
import json
import re
from collections import defaultdict
from math import nan
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Set, Optional

class CarAdviserHybrid:
    """
    A hybrid car recommendation system that combines:
    1. Vector similarity (semantic search)
    2. Graph-based relationships (attribute-based connections)
    3. Knowledge graph for car attributes and relationships
    """
    
    def __init__(self):
        """Initialize the hybrid car adviser system."""
        self.model = None
        self.embeddings = None
        self.car_graph = nx.Graph()
        self.car_data = {}
        self.attribute_nodes = set()
        self.car_nodes = set()
        self.brand_clusters = defaultdict(list)
        self.price_ranges = defaultdict(list)
        self.body_style_clusters = defaultdict(list)
        
    def load_data(self):
        """Load all necessary data and build the knowledge graph."""
        print("Loading sentence transformer model...")
        self.model = SentenceTransformer('saved_model')
        
        print("Loading embeddings...")
        with open("embeddings.npy", "rb") as f:
            self.embeddings = np.load(f)
        
        print("Loading car data...")
        with open("texts.pkl", "rb") as f:
            data = pickle.load(f)
        
        self.car_data = {
            'texts': data['texts'],
            'urls': data['urls']
        }
        
        print("Building knowledge graph...")
        self._build_knowledge_graph()
        
        print("Creating attribute clusters...")
        self._create_attribute_clusters()
        
        print("System ready!")
    
    def _extract_car_attributes(self, text: str) -> Dict:
        """Extract car attributes from text using regex patterns."""
        attributes = {}
        
        # Year pattern
        year_match = re.search(r'Year\s+(\d{4})', text)
        if year_match:
            attributes['year'] = int(year_match.group(1))
        
        # Brand pattern
        brand_match = re.search(r'Brand\s+([A-Za-z]+)', text)
        if brand_match:
            attributes['brand'] = brand_match.group(1)
        
        # Model pattern
        model_match = re.search(r'Model\s+([A-Za-z0-9\s]+?)(?=\s+(?:Price|Mileage|Body|Engine))', text)
        if model_match:
            attributes['model'] = model_match.group(1).strip()
        
        # Price pattern
        price_match = re.search(r'Price\s+([0-9,\s]+)\s*\$', text)
        if price_match:
            price_str = price_match.group(1).replace(' ', '').replace(',', '')
            try:
                attributes['price'] = float(price_str)
            except:
                attributes['price'] = price_str
        
        # Mileage pattern
        mileage_match = re.search(r'Mileage\s+([0-9,\s]+)\s*(km|miles?)', text)
        if mileage_match:
            mileage_str = mileage_match.group(1).replace(' ', '').replace(',', '')
            try:
                attributes['mileage'] = float(mileage_str)
                attributes['mileage_unit'] = mileage_match.group(2)
            except:
                attributes['mileage'] = mileage_str
        
        # Body style pattern
        body_match = re.search(r'Body Style\s+([A-Za-z]+)', text)
        if body_match:
            attributes['body_style'] = body_match.group(1)
        
        # Engine type pattern
        engine_match = re.search(r'Engine\s+([A-Za-z]+)', text)
        if engine_match:
            attributes['engine_type'] = engine_match.group(1)
        
        # Gearbox pattern
        gearbox_match = re.search(r'Gearbox\s+([A-Za-z]+)', text)
        if gearbox_match:
            attributes['gearbox'] = gearbox_match.group(1)
        
        # Color pattern
        color_match = re.search(r'Color\s+([A-Za-z]+)', text)
        if color_match:
            attributes['color'] = color_match.group(1)
        
        # Drive train pattern
        drive_match = re.search(r'Drive train\s+([A-Za-z]+)', text)
        if drive_match:
            attributes['drive_train'] = drive_match.group(1)
        
        # Condition pattern
        condition_match = re.search(r'Condition\s+([A-Za-z]+)', text)
        if condition_match:
            attributes['condition'] = condition_match.group(1)
        
        return attributes
    
    def _build_knowledge_graph(self):
        """Build a knowledge graph connecting cars and their attributes."""
        for i, (text, url) in enumerate(zip(self.car_data['texts'], self.car_data['urls'])):
            car_id = f"car_{i}"
            self.car_nodes.add(car_id)
            
            # Add car node
            self.car_graph.add_node(car_id, type='car', text=text, url=url)
            
            # Extract and add attributes
            attributes = self._extract_car_attributes(text)
            
            for attr_name, attr_value in attributes.items():
                if attr_value is not None:
                    attr_node = f"{attr_name}_{attr_value}"
                    self.attribute_nodes.add(attr_node)
                    
                    # Add attribute node
                    self.car_graph.add_node(attr_node, type='attribute', 
                                          attribute=attr_name, value=attr_value)
                    
                    # Connect car to attribute
                    self.car_graph.add_edge(car_id, attr_node, weight=1.0)
        
        print(f"Knowledge graph built with {len(self.car_nodes)} cars and {len(self.attribute_nodes)} attributes")
    
    def _create_attribute_clusters(self):
        """Create clusters based on car attributes for faster retrieval."""
        for car_id in self.car_nodes:
            car_data = self.car_graph.nodes[car_id]
            text = car_data['text']
            attributes = self._extract_car_attributes(text)
            
            # Brand clusters
            if 'brand' in attributes:
                self.brand_clusters[attributes['brand']].append(car_id)
            
            # Price range clusters
            if 'price' in attributes and isinstance(attributes['price'], (int, float)):
                price = attributes['price']
                if price < 10000:
                    self.price_ranges['budget'].append(car_id)
                elif price < 30000:
                    self.price_ranges['mid_range'].append(car_id)
                elif price < 60000:
                    self.price_ranges['luxury'].append(car_id)
                else:
                    self.price_ranges['ultra_luxury'].append(car_id)
            
            # Body style clusters
            if 'body_style' in attributes:
                self.body_style_clusters[attributes['body_style']].append(car_id)
    
    def _vector_search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Perform vector-based semantic search."""
        query_embedding = self.model.encode([query])
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            car_id = f"car_{idx}"
            results.append((car_id, similarities[idx]))
        
        return results
    
    def _graph_search(self, query_attributes: Dict) -> List[Tuple[str, float]]:
        """Perform graph-based search using attribute relationships."""
        results = []
        
        for car_id in self.car_nodes:
            score = 0.0
            car_attributes = self._extract_car_attributes(self.car_graph.nodes[car_id]['text'])
            
            # Calculate attribute matching score
            for attr_name, attr_value in query_attributes.items():
                if attr_name in car_attributes:
                    if attr_name == 'price' and isinstance(attr_value, (int, float)) and isinstance(car_attributes[attr_name], (int, float)):
                        # Price similarity (closer prices get higher scores)
                        price_diff = abs(attr_value - car_attributes[attr_name])
                        if price_diff < 5000:
                            score += 0.8
                        elif price_diff < 10000:
                            score += 0.6
                        elif price_diff < 20000:
                            score += 0.4
                    elif attr_name == 'year' and isinstance(attr_value, int) and isinstance(car_attributes[attr_name], int):
                        # Year similarity
                        year_diff = abs(attr_value - car_attributes[attr_name])
                        if year_diff <= 1:
                            score += 0.9
                        elif year_diff <= 3:
                            score += 0.7
                        elif year_diff <= 5:
                            score += 0.5
                    elif str(attr_value).lower() == str(car_attributes[attr_name]).lower():
                        # Exact match
                        score += 1.0
                    elif str(attr_value).lower() in str(car_attributes[attr_name]).lower():
                        # Partial match
                        score += 0.6
            
            if score > 0:
                results.append((car_id, score))
        
        # Sort by score and return top results
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:10]
    
    def _extract_query_attributes(self, query: str) -> Dict:
        """Extract car attributes from user query."""
        # Use the existing NER function or implement a simpler version
        try:
            ner_result = self.ner(query)
            if ner_result and ner_result != 0:
                # Try to parse JSON result
                if isinstance(ner_result, str):
                    try:
                        return json.loads(ner_result)
                    except:
                        pass
        except:
            pass
        
        # Fallback to simple keyword extraction
        attributes = {}
        query_lower = query.lower()
        
        # Extract brand
        brands = ['bmw', 'mercedes', 'audi', 'toyota', 'honda', 'ford', 'chevrolet', 'nissan', 'volkswagen', 'hyundai', 'kia']
        for brand in brands:
            if brand in query_lower:
                attributes['brand'] = brand.title()
                break
        
        # Extract price range
        price_patterns = [
            (r'under\s+\$?(\d+)', lambda x: float(x) * 0.8),
            (r'over\s+\$?(\d+)', lambda x: float(x) * 1.2),
            (r'\$?(\d+)[k]', lambda x: float(x) * 1000),
            (r'\$?(\d+)', lambda x: float(x))
        ]
        
        for pattern, transform in price_patterns:
            match = re.search(pattern, query_lower)
            if match:
                try:
                    attributes['price'] = transform(match.group(1))
                    break
                except:
                    continue
        
        # Extract year
        year_match = re.search(r'(\d{4})', query)
        if year_match:
            year = int(year_match.group(1))
            if 1990 <= year <= 2030:
                attributes['year'] = year
        
        # Extract body style
        body_styles = ['sedan', 'suv', 'hatchback', 'wagon', 'coupe', 'convertible', 'truck', 'van']
        for style in body_styles:
            if style in query_lower:
                attributes['body_style'] = style.title()
                break
        
        return attributes
    
    def get_hybrid_recommendations(self, query: str, top_k: int = 5) -> List[Tuple[str, str, float]]:
        """
        Get hybrid recommendations combining vector and graph search.
        
        Args:
            query: User's search query
            top_k: Number of recommendations to return
            
        Returns:
            List of tuples (url, text, score)
        """
        # Vector search
        vector_results = self._vector_search(query, top_k=top_k*2)
        
        # Graph search
        query_attributes = self._extract_query_attributes(query)
        graph_results = self._graph_search(query_attributes)
        
        # Combine and rank results
        combined_scores = defaultdict(float)
        
        # Add vector scores
        for car_id, score in vector_results:
            combined_scores[car_id] += score * 0.3  # Vector weight
        
        # Add graph scores
        for car_id, score in graph_results:
            combined_scores[car_id] += score * 0.7  # Graph weight
        
        # Get top results
        sorted_results = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        
        final_results = []
        for car_id, score in sorted_results[:top_k]:
            car_data = self.car_graph.nodes[car_id]
            final_results.append((car_data['url'], car_data['text'], score))
        
        return final_results
    
    def get_similar_cars(self, car_id: str, top_k: int = 5) -> List[Tuple[str, str, float]]:
        """Find similar cars based on graph relationships."""
        if car_id not in self.car_graph:
            return []
        
        car_attributes = self._extract_car_attributes(self.car_graph.nodes[car_id]['text'])
        similar_cars = self._graph_search(car_attributes)
        
        results = []
        for similar_car_id, score in similar_cars[:top_k]:
            if similar_car_id != car_id:
                car_data = self.car_graph.nodes[similar_car_id]
                results.append((car_data['url'], car_data['text'], score))
        
        return results
    
    def get_recommendations_by_attribute(self, attribute: str, value: str, top_k: int = 5) -> List[Tuple[str, str, float]]:
        """Get recommendations based on specific attribute."""
        attr_node = f"{attribute}_{value}"
        
        if attr_node not in self.car_graph:
            return []
        
        # Find cars connected to this attribute
        connected_cars = list(self.car_graph.neighbors(attr_node))
        
        results = []
        for car_id in connected_cars[:top_k]:
            car_data = self.car_graph.nodes[car_id]
            results.append((car_data['url'], car_data['text'], 1.0))
        
        return results
    
    def visualize_graph(self, max_nodes: int = 50):
        """Visualize a subset of the knowledge graph."""
        if len(self.car_graph.nodes()) > max_nodes:
            # Sample a subset of nodes
            sample_nodes = list(self.car_nodes)[:max_nodes//2]
            sample_attrs = list(self.attribute_nodes)[:max_nodes//2]
            subgraph = self.car_graph.subgraph(sample_nodes + sample_attrs)
        else:
            subgraph = self.car_graph
        
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(subgraph, k=1, iterations=50)
        
        # Draw nodes
        car_nodes = [n for n in subgraph.nodes() if subgraph.nodes[n]['type'] == 'car']
        attr_nodes = [n for n in subgraph.nodes() if subgraph.nodes[n]['type'] == 'attribute']
        
        nx.draw_networkx_nodes(subgraph, pos, nodelist=car_nodes, node_color='lightblue', 
                             node_size=300, alpha=0.7)
        nx.draw_networkx_nodes(subgraph, pos, nodelist=attr_nodes, node_color='lightgreen', 
                             node_size=200, alpha=0.7)
        
        # Draw edges
        nx.draw_networkx_edges(subgraph, pos, alpha=0.3)
        
        # Draw labels
        labels = {node: node.split('_')[-1] for node in subgraph.nodes()}
        nx.draw_networkx_labels(subgraph, pos, labels, font_size=8)
        
        plt.title("Car Knowledge Graph (Sample)")
        plt.axis('off')
        plt.tight_layout()
        plt.savefig('car_knowledge_graph.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_graph_statistics(self) -> Dict:
        """Get statistics about the knowledge graph."""
        return {
            'total_nodes': self.car_graph.number_of_nodes(),
            'total_edges': self.car_graph.number_of_edges(),
            'car_nodes': len(self.car_nodes),
            'attribute_nodes': len(self.attribute_nodes),
            'brands': len(self.brand_clusters),
            'price_ranges': len(self.price_ranges),
            'body_styles': len(self.body_style_clusters),
            'avg_degree': sum(dict(self.car_graph.degree()).values()) / self.car_graph.number_of_nodes()
        }
    
    # Keep the existing API functions for compatibility
    def ner(self, prompt):
        """Named Entity Recognition function (same as original)."""
        prompt_text = '''Act as a highly accurate entity extractor. Your task is to extract specific attributes about a car from the given text and format them into a JSON object.

        The attributes you must extract are:

        year (as an integer)

        brand (as a string)

        model (as a string)

        price (as a float or integer, with currency symbol if present)

        mileage (as a float or integer, with unit if present)

        body_style (as a string)

        engine_type (e.g., "Gasoline", "Diesel", "Electric")

        gearbox (as a string)

        hand_drive (as a string, e.g., "Left", "Right")

        color (as a string)

        drive_train (as a string, e.g., "RWD", "FWD", "AWD")

        condition (as a string, e.g., "New", "Excellent", "Good")

        Any other key-value pair you can identify (e.g., horsepower, battery_capacity).

        If an attribute is not present in the text, do not include it in the JSON output.

        Example Input and Output:

        Input Text:
        Year 2009 Brand Ford Model Transit Price 11 700 $ Mileage 154000 km Body Style Van Engine Diesel Gearbox Manual Hand Drive Left Color White Drive train FWD Condition Excellent

        Expected JSON Output:
        {
        "year": 2009,
        "brand": "Ford",
        "model": "Transit",
        "price": "11 700 $",
        "mileage": "154000 km",
        "body_style": "Van",
        "engine_type": "Diesel",
        "gearbox": "Manual",
        "hand_drive": "Left",
        "color": "White",
        "drive_train": "FWD",
        "condition": "Excellent"
        }
        Don't return anything else.
        Now, please extract the information from the following text and provide a single JSON object.
        ''' + prompt

        api_key = "gsk_...."
        api_url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        data = {
            "model": "compound-beta-mini",
            "messages": [
                {"role": "system", "content": "you are a question classifier"},
                {"role": "user", "content": prompt_text}
            ],
            "max_tokens": 500,
            "temperature": 0.7
        }

        try:
            response = requests.post(api_url, headers=headers, json=data)
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                print(f"Error: {response.status_code}, {response.text}")
                return 0
        except Exception as e:
            print(f"Request failed: {e}")
            return 0
    
    def query_classifier(self, text):
        """Query classifier function (same as original)."""
        prompt = f"""
        You are a strict text classifier. Your task is to classify user input into **exactly one** of the following two categories:

        ### CATEGORY DESCRIPTIONS:

        1. **CAR_QUERY**:
          Classify as CAR_QUERY **only if** the user's question is clearly about cars and involves **specific car-related details**, such as:
          - Car **model** (e.g., Toyota Camry, BMW X5)
          - Car **year** (e.g., 2020, 2022 model)
          - Car **price** or budget (e.g., under $30,000, best deals)
          - Car **color** (e.g., red, black, white)
          - **Buying intent** (e.g., where to buy, suggestions, recommendations)
          The user might also ask for comparisons, reviews, or links to listings.

        2. **GENERAL_QUERY**:
          Classify as GENERAL_QUERY if the user's question is about **anything else**, including:
          - Travel, tech, entertainment, or any non-car topic
          - Vague or generic automotive questions (without specific models, years, etc.)
          - Conversations that are informational or unrelated to car purchases

        ### IMPORTANT INSTRUCTIONS:
        - Your response must be **one of the two labels only**: `CAR_QUERY` or `GENERAL_QUERY`.
        - Do **not** explain your choice.
        - Do **not** add any extra text, punctuation, or formatting.

        ### USER INPUT:
        {text}
        """

        api_key = "..."
        api_url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        data = {
            "model": "openai/gpt-oss-20b",
            "messages": [
                {"role": "system", "content": "you are a question classifier"},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 500,
            "temperature": 0.7
        }

        try:
            response = requests.post(api_url, headers=headers, json=data)
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                print(f"Error: {response.status_code}, {response.text}")
                return "GENERAL_QUERY"  # Default fallback
        except Exception as e:
            print(f"Request failed: {e}")
            return "GENERAL_QUERY"  # Default fallback
    
    def request_to_gemma(self, conversation):
        """Request to Gemma function (same as original)."""
        api_key = ""
        api_url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        data = {
            "model": "gemma2-9b-it",
            "messages": conversation,
            "max_tokens": 500,
            "temperature": 0.7
        }

        try:
            response = requests.post(api_url, headers=headers, json=data)
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                print(f"Error: {response.status_code}, {response.text}")
                return nan
        except Exception as e:
            print(f"Request failed: {e}")
            return nan


def main():
    """Main function to run the hybrid car adviser."""
    print("Initializing Hybrid Car Adviser...")
    adviser = CarAdviserHybrid()
    adviser.load_data()
    
    # Print statistics
    stats = adviser.get_graph_statistics()
    print("\nKnowledge Graph Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    conversation = [
        {"role": "system", "content": "You are a car advisor."},
        {"role": "user", "content": """You are an expert car advisor. Your goal is to analyze a user's car request and evaluate the list of provided vehicles against that request.
        Instructions for your response:

        1. Start with a brief, friendly acknowledgment of the user's question.
        2. Give **factual, actionable advice** relevant to their query.
        3. Break down complex steps into simple explanations or numbered/bulleted lists.
        4. Avoid overly technical jargon unless the user shows technical knowledge.
        5. Give links from given car information.
        6. End by offering to help with follow-up questions or more detailed advice.
        """},
        {"role": "assistant", "content": "OK"}
    ]
    
    while True:
        query = input("\nEnter your query (or 'quit' to exit): ")
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if adviser.query_classifier(query) == 'GENERAL_QUERY':
            conversation.append({"role": "user", "content": f"""The user's request is: "{query}" """})
        else:
            # Use hybrid recommendations
            top_results = adviser.get_hybrid_recommendations(query, top_k=15)
            
            if top_results:
                result_text = "\n".join([f"{i+1}. {text} - {url} (Score: {score:.3f})" 
                                       for i, (url, text, score) in enumerate(top_results)])

                prompt = f"""
                The user's request is: "{query}"

                Here are the vehicle listings to evaluate (ranked by hybrid similarity):
                {result_text}
                """
                conversation.append({"role": "user", "content": f"""The user's request is: "{prompt}" """})
            else:
                # If no car results found, treat as general query
                conversation.append({"role": "user", "content": f"""The user's request is: "{query}" """})

        answer = adviser.request_to_gemma(conversation)
        if answer is nan:
            return 1
        conversation.append({"role": "assistant", "content": answer})
        print(answer)


if __name__ == "__main__":
    main()

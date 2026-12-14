import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import os
import time
import difflib
import pickle
import requests
from dotenv import load_dotenv
import networkx as nx
import json
import re
from collections import defaultdict
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Set, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, '.env'))

# Local copy of the embedding model; if it is missing, the same model is downloaded from Hugging Face
LOCAL_MODEL_DIR = os.path.join(BASE_DIR, 'saved_model', 'saved_model')
HF_MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

# Groq models (check https://console.groq.com/docs/models for what your key can use)
GROQ_CHAT_MODEL = "openai/gpt-oss-120b"   # conversation / advice
GROQ_FAST_MODEL = "openai/gpt-oss-20b"    # query classifier and attribute extraction

# How far above an "under X" budget a car may still be shown (ranked lower):
# 12% of the budget, but never less than $500 or more than $5000
PRICE_OVERSHOOT_RATIO = 0.12
PRICE_OVERSHOOT_MIN = 500
PRICE_OVERSHOOT_MAX = 5000


# Number of recommendations when the user doesn't ask for one, and the most they can ask for
DEFAULT_RESULTS = 10
MAX_RESULTS = 50


def price_overshoot(budget: float) -> float:
    return min(max(budget * PRICE_OVERSHOOT_RATIO, PRICE_OVERSHOOT_MIN), PRICE_OVERSHOOT_MAX)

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
        if os.path.isfile(os.path.join(LOCAL_MODEL_DIR, 'model.safetensors')):
            self.model = SentenceTransformer(LOCAL_MODEL_DIR)
        else:
            print(f"Local model not found, downloading {HF_MODEL_NAME}...")
            self.model = SentenceTransformer(HF_MODEL_NAME)

        print("Loading embeddings...")
        with open(os.path.join(BASE_DIR, "embeddings.npy"), "rb") as f:
            self.embeddings = np.load(f)

        print("Loading car data...")
        with open(os.path.join(BASE_DIR, "texts.pkl"), "rb") as f:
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
        model_match = re.search(r'Model\s+([A-Za-z0-9\s\-\(\)\./]+?)(?=\s+(?:Price|Mileage|Body|Engine))', text)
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
    
    def _get_car_attributes(self, car_id: str) -> Dict:
        """Return (cached) parsed attributes of a car node."""
        cache = self.__dict__.setdefault('_attr_cache', {})
        if car_id not in cache:
            cache[car_id] = self._extract_car_attributes(self.car_graph.nodes[car_id]['text'])
        return cache[car_id]

    @staticmethod
    def _parse_price_number(num: str, k: Optional[str]) -> float:
        value = float(re.sub(r'[ ,]', '', num))
        return value * 1000 if k else value

    def _parse_constraints(self, query: str) -> Dict:
        """Extract hard filters (brand, min/max price) from the user query."""
        constraints = {}
        query_lower = query.lower()

        # Brand: match any brand that exists in the data
        for brand in self.brand_clusters:
            if re.search(r'\b' + re.escape(brand.lower()) + r'\b', query_lower):
                constraints['brand'] = brand
                break
        if 'brand' not in constraints:
            # Tolerate typos, e.g. "hyndai" -> Hyundai
            brand_map = {b.lower(): b for b in self.brand_clusters}
            for word in re.findall(r'[a-z]{5,}', query_lower):
                close = difflib.get_close_matches(word, brand_map, n=1, cutoff=0.8)
                if close:
                    constraints['brand'] = brand_map[close[0]]
                    break

        # Model: tokens of model names that exist in the data (e.g. "niva", "x5", "camry")
        model_vocab = self._model_vocab()
        known_words = {b.lower() for b in self.brand_clusters}
        for attr in self.FILTER_ATTRIBUTES:
            known_words |= self._attribute_values(attr)
        has_only_cue = bool(re.search(r'\b(?:only|just)\b', query_lower))
        matched_models = set()
        for word in set(re.findall(r'[a-z0-9]+', query_lower)):
            brands = model_vocab.get(word)
            if not brands or word == 'model' or word in known_words:
                continue
            mixed = bool(re.search(r'[a-z]', word) and re.search(r'\d', word))
            if not (mixed or (word.isalpha() and len(word) >= 4)):
                continue
            # Plain words like "city" only count with "only/just" or when the brand is named too
            if mixed or has_only_cue or ('brand' in constraints and constraints['brand'].lower() in brands):
                matched_models.add(word)
        if matched_models:
            constraints['model'] = matched_models

        # If the query gives several bounds, the strictest one wins
        number = r'(\d{1,3}(?:[ ,]\d{3})+|\d+(?:\.\d+)?)\s*(k\b)?'
        range_match = re.search(r'(?:between|from)\s*\$?\s*' + number + r'\s*(?:and|to|-|–)\s*\$?\s*' + number, query_lower)
        if not range_match:
            # bare "5k-10k" / "5000-10000" (only when both ends look like prices)
            bare = re.search(number + r'\s*[-–]\s*\$?\s*' + number, query_lower)
            if bare and all(self._parse_price_number(n, k) >= 500 for n, k in ((bare.group(1), bare.group(2) or bare.group(4)), (bare.group(3), bare.group(4)))):
                range_match = bare
        if range_match:
            low = self._parse_price_number(range_match.group(1), range_match.group(2) or (range_match.group(4) and 'k'))
            high = self._parse_price_number(range_match.group(3), range_match.group(4))
            constraints['min_price'], constraints['max_price'] = min(low, high), max(low, high)
            constraints['overshoot'] = price_overshoot(constraints['max_price'])
        else:
            max_values = [self._parse_price_number(m.group(1), m.group(2)) for m in
                          re.finditer(r'(?:under|below|less than|up to|within|max(?:imum)?|<)\s*\$?\s*' + number, query_lower)]
            if max_values:
                constraints['max_price'] = min(max_values)
                constraints['overshoot'] = price_overshoot(constraints['max_price'])
            min_values = [self._parse_price_number(m.group(1), m.group(2)) for m in
                          re.finditer(r'(?:over|above|more than|at least|min(?:imum)?|>)\s*\$?\s*' + number, query_lower)]
            if min_values:
                constraints['min_price'] = max(min_values)

        # Year: "from 2015", "after 2015", "2015 or newer", "before 2010", "2005-2010", or a bare "2019"
        year = r'((?:19[89]\d|20[0-3]\d))'
        if range_match and '$' not in range_match.group(0):
            low, high = constraints['min_price'], constraints['max_price']
            if 1990 <= low <= 2030 and 1990 <= high <= 2030:   # "between 2005 and 2010" means years
                constraints['min_year'], constraints['max_year'] = int(low), int(high)
                for key in ('min_price', 'max_price', 'overshoot'):
                    constraints.pop(key, None)
        m = re.search(r'(?:from|since|after|newer than)\s+' + year + r'\b(?!\s*(?:\$|k\b))', query_lower) or \
            re.search(year + r'\s+(?:or|and)\s+(?:newer|later|above)', query_lower)
        if m:
            constraints['min_year'] = int(m.group(1))
        m = re.search(r'(?:before|older than|until)\s+' + year + r'\b', query_lower) or \
            re.search(year + r'\s+(?:or|and)\s+(?:older|earlier|below)', query_lower)
        if m:
            constraints['max_year'] = int(m.group(1))
        if 'min_year' not in constraints and 'max_year' not in constraints:
            price_values = {constraints.get('min_price'), constraints.get('max_price')}
            m = re.search(r'(?<![\d,.])' + year + r'\b(?!\s*(?:\$|k\b|,\d))', query_lower)
            if m and float(m.group(1)) not in price_values:
                constraints['min_year'] = constraints['max_year'] = int(m.group(1))

        # Color, gearbox, engine and body style: match values that exist in the data
        aliases = {'petrol': 'gasoline', 'automat': 'automatic'}
        words = {aliases.get(w, w) for w in re.findall(r'[a-z]+', query_lower)}
        for attr in self.FILTER_ATTRIBUTES:
            wanted = words & self._attribute_values(attr)
            if wanted:
                constraints[attr] = wanted

        return constraints

    FILTER_ATTRIBUTES = ('color', 'gearbox', 'engine_type', 'body_style')
    REFINEMENT_CUES = re.compile(r'\b(?:only|just|among|also|same|from (?:these|them|those))\b')

    def _model_vocab(self) -> Dict[str, Set[str]]:
        """Map each model-name token to the (lowercase) brands that have it."""
        if '_model_vocab_cache' not in self.__dict__:
            vocab = defaultdict(set)
            for car_id in self._ordered_car_ids():
                attrs = self._get_car_attributes(car_id)
                for token in re.findall(r'[a-z0-9]+', str(attrs.get('model', '')).lower()):
                    vocab[token].add(str(attrs.get('brand', '')).lower())
            self._model_vocab_cache = vocab
        return self._model_vocab_cache

    def _merge_with_previous(self, query: str, constraints: Dict) -> Dict:
        """Follow-ups like "give me only Hyundai" refine the previous search instead of replacing it."""
        previous = self.__dict__.get('last_constraints') or {}
        if previous and self.REFINEMENT_CUES.search(query.lower()):
            merged = {**previous, **constraints}
            if 'model' in constraints and 'brand' not in constraints:
                merged.pop('brand', None)
            if 'brand' in constraints and 'model' not in constraints:
                merged.pop('model', None)
        else:
            merged = constraints
        self.last_constraints = merged
        return merged

    def describe_constraints(self, constraints: Optional[Dict] = None) -> str:
        """Human-readable list of the filters (default: those used by the last chat search)."""
        c = constraints if constraints is not None else (self.__dict__.get('last_constraints') or {})
        parts = []
        if 'min_year' in c and c.get('min_year') == c.get('max_year'):
            parts.append(f"year: {c['min_year']}")
        elif 'min_year' in c or 'max_year' in c:
            parts.append(f"year: {c.get('min_year', '…')}–{c.get('max_year', '…')}")
        if 'brand' in c:
            parts.append(f"brand: {c['brand']}")
        if 'model' in c:
            parts.append("model: " + "/".join(sorted(c['model'])))
        if 'min_price' in c:
            parts.append(f"price from ${c['min_price']:,.0f}")
        if 'max_price' in c:
            parts.append(f"price up to ${c['max_price']:,.0f} (+${c.get('overshoot', 0):,.0f} tolerance)")
        for attr in self.FILTER_ATTRIBUTES:
            if attr in c:
                parts.append(f"{attr.replace('_', ' ')}: {', '.join(sorted(c[attr]))}")
        return ", ".join(parts)

    def _attribute_values(self, attr: str) -> Set[str]:
        """All (lowercase) values an attribute takes in the data."""
        vocab = self.__dict__.setdefault('_vocab_cache', {})
        if attr not in vocab:
            values = {str(self._get_car_attributes(car_id).get(attr, '')).lower() for car_id in self.car_nodes}
            vocab[attr] = values - {'', 'other'}
        return vocab[attr]

    def _ordered_car_ids(self) -> List[str]:
        """Car ids in a fixed order, so equal scores always rank the same way."""
        if '_car_order' not in self.__dict__:
            self._car_order = sorted(self.car_nodes, key=lambda c: int(c.split('_')[1]))
        return self._car_order

    @staticmethod
    def _matches_constraints(attributes: Dict, constraints: Optional[Dict]) -> bool:
        """Check a car's attributes against hard filters."""
        if not constraints:
            return True
        if 'brand' in constraints and str(attributes.get('brand', '')).lower() != constraints['brand'].lower():
            return False
        for attr in CarAdviserHybrid.FILTER_ATTRIBUTES:
            if attr in constraints and str(attributes.get(attr, '')).lower() not in constraints[attr]:
                return False
        if 'model' in constraints:
            model_tokens = set(re.findall(r'[a-z0-9]+', str(attributes.get('model', '')).lower()))
            if not model_tokens & constraints['model']:
                return False
        if 'min_year' in constraints or 'max_year' in constraints:
            year = attributes.get('year')
            if not isinstance(year, int):
                return False
            if year < constraints.get('min_year', 0) or year > constraints.get('max_year', 9999):
                return False
        if 'max_price' in constraints or 'min_price' in constraints:
            price = attributes.get('price')
            if not isinstance(price, (int, float)):
                return False  # unknown price (e.g. "Negotiable") can't satisfy a price filter
            if 'max_price' in constraints and price > constraints['max_price'] + constraints.get('overshoot', 0):
                return False
            if 'min_price' in constraints and price < constraints['min_price']:
                return False
        return True

    def _vector_search(self, query: str, top_k: int = 10, constraints: Optional[Dict] = None) -> List[Tuple[str, float]]:
        """Perform vector-based semantic search."""
        query_embedding = self.model.encode([query])
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]

        results = []
        for idx in np.argsort(similarities)[::-1]:
            car_id = f"car_{idx}"
            if constraints and not self._matches_constraints(self._get_car_attributes(car_id), constraints):
                continue
            results.append((car_id, similarities[idx]))
            if len(results) >= top_k:
                break

        return results

    def _graph_search(self, query_attributes: Dict, constraints: Optional[Dict] = None, limit: int = 10) -> List[Tuple[str, float]]:
        """Perform graph-based search using attribute relationships."""
        results = []

        for car_id in self._ordered_car_ids():
            score = 0.0
            car_attributes = self._get_car_attributes(car_id)
            if not self._matches_constraints(car_attributes, constraints):
                continue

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
        return results[:limit]
    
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
    
    COUNT_PATTERNS = (
        re.compile(r'\b(?:top|first)\s+(\d{1,3})\b'),
        # "just 5", "only 8", "show 3" (1-2 digits, not a price like "5k" or "5$")
        re.compile(r'\b(?:just|only|show|give me|list)\s+(\d{1,2})\b(?!\s*(?:k\b|\$|,\d))'),
        re.compile(r'\b(\d{1,3})\s+(?:[^\W\d_]+\s+){0,2}?'
                   r'(?:cars?|options?|variants?|results?|suggestions?|recommendations?|offers?|models?|listings?'
                   r'|տարբերակ\w*|մեքենա\w*)\b'),
    )

    def _extract_count(self, query: str) -> Tuple[Optional[int], str]:
        """Find how many results the user asked for ("5 options", "top 8"); return (count, query without it)."""
        for pattern in self.COUNT_PATTERNS:
            match = pattern.search(query.lower())
            if match:
                count = max(1, min(int(match.group(1)), MAX_RESULTS))
                return count, query[:match.start(1)] + query[match.end(1):]
        return None, query

    def get_hybrid_recommendations(self, query: str, top_k: Optional[int] = None) -> List[Tuple[str, str, float]]:
        """
        Get hybrid recommendations combining vector and graph search.

        Args:
            query: User's search query
            top_k: Number of recommendations to return if the query doesn't ask for a number
                   (default DEFAULT_RESULTS). A number in the query ("show 5 cars") wins.

        Returns:
            List of tuples (url, text, score)
        """
        count, query = self._extract_count(query)
        top_k = count or top_k or DEFAULT_RESULTS
        constraints = self._merge_with_previous(query, self._parse_constraints(query))
        return self._recommend(query, constraints, top_k, self._extract_query_attributes(query))

    def search_by_constraints(self, query: str, constraints: Dict, query_attributes: Optional[Dict] = None,
                              top_k: Optional[int] = None) -> List[Tuple[str, str, float]]:
        """Search with explicit filters (e.g. from the UI form); doesn't touch the chat's remembered filters."""
        return self._recommend(query, constraints, top_k or DEFAULT_RESULTS, query_attributes or {})

    def _recommend(self, query: str, constraints: Dict, top_k: int, query_attributes: Dict) -> List[Tuple[str, str, float]]:
        # Vector search
        vector_results = self._vector_search(query, top_k=top_k*2, constraints=constraints)

        # Graph search
        graph_results = self._graph_search(query_attributes, constraints=constraints, limit=max(10, top_k*2))

        # Combine and rank results
        combined_scores = defaultdict(float)
        
        # Add vector scores
        for car_id, score in vector_results:
            combined_scores[car_id] += score * 0.3  # Vector weight
        
        # Add graph scores
        for car_id, score in graph_results:
            combined_scores[car_id] += score * 0.7  # Graph weight
        
        # Cars slightly above the budget are allowed, but ranked lower the further they overshoot
        if 'max_price' in constraints and constraints.get('overshoot'):
            for car_id in combined_scores:
                price = self._get_car_attributes(car_id).get('price')
                if isinstance(price, (int, float)) and price > constraints['max_price']:
                    over = (price - constraints['max_price']) / constraints['overshoot']
                    combined_scores[car_id] -= 0.3 * min(over, 1.0)

        # Get top results
        sorted_results = sorted(combined_scores.items(), key=lambda x: (-x[1], int(x[0].split('_')[1])))
        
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
    @staticmethod
    def _groq_post(api_url, headers, data, retries=2):
        """POST to Groq; if the per-minute rate limit (429) is hit, wait as long as Groq asks and retry."""
        for attempt in range(retries + 1):
            response = requests.post(api_url, headers=headers, json=data, timeout=60)
            if response.status_code != 429 or attempt == retries:
                return response
            try:
                delay = float(response.headers.get("retry-after"))
            except (TypeError, ValueError):
                delay = 5.0
            time.sleep(min(delay, 20.0) + 0.5)
        return response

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

        api_key = GROQ_API_KEY
        api_url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        data = {
            "model": GROQ_FAST_MODEL,
            "messages": [
                {"role": "system", "content": "you are a question classifier"},
                {"role": "user", "content": prompt_text}
            ],
            "max_tokens": 1500,
            "reasoning_effort": "low",
            "temperature": 0
        }

        try:
            response = self._groq_post(api_url, headers, data)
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
          Classify as CAR_QUERY **only if** the user is making a NEW request to find, search for, buy, recommend or compare cars, and the request involves **specific car-related details**, such as:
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
          - Complaints, follow-up questions or comments about the assistant's previous answers or results
            (e.g. "why did you show me a Tesla?", "that is too expensive", "explain the first one"),
            even if they mention a car brand or model
          - Greetings, thanks and small talk

        ### EXAMPLES:
        - "i want a BMW under 15000$" -> CAR_QUERY
        - "show me red Toyota Camry 2020" -> CAR_QUERY
        - "but why do you advice tesla when i want BMW" -> GENERAL_QUERY
        - "why is the first one so expensive?" -> GENERAL_QUERY
        - "thanks, that helps" -> GENERAL_QUERY
        - "give me only Hyundai" -> CAR_QUERY
        - "show only black ones" -> CAR_QUERY
        - "top 3 toyota" -> CAR_QUERY
        - "5 BMW options" -> CAR_QUERY
        - "audi over 20k" -> CAR_QUERY
        - "what is the difference between SUV and sedan?" -> GENERAL_QUERY
        Short requests that name a brand or model and ask to show, list or rank cars are CAR_QUERY,
        even without a price or year.

        ### IMPORTANT INSTRUCTIONS:
        - Your response must be **one of the two labels only**: `CAR_QUERY` or `GENERAL_QUERY`.
        - Do **not** explain your choice.
        - Do **not** add any extra text, punctuation, or formatting.

        ### USER INPUT:
        {text}
        """

        api_key = GROQ_API_KEY
        api_url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        data = {
            "model": GROQ_FAST_MODEL,
            "messages": [
                {"role": "system", "content": "you are a question classifier"},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 1500,
            "reasoning_effort": "low",
            "temperature": 0
        }

        try:
            response = self._groq_post(api_url, headers, data)
            if response.status_code == 200:
                result = response.json()
                label = (result["choices"][0]["message"]["content"] or "").upper()
                # Normalise: anything that isn't clearly CAR_QUERY is treated as general chat
                if "CAR_QUERY" in label and "GENERAL_QUERY" not in label:
                    return "CAR_QUERY"
                return "GENERAL_QUERY"
            else:
                print(f"Error: {response.status_code}, {response.text}")
                return "GENERAL_QUERY"  # Default fallback
        except Exception as e:
            print(f"Request failed: {e}")
            return "GENERAL_QUERY"  # Default fallback
    
    def request_to_gemma(self, conversation):
        """Request to Gemma function (same as original)."""
        api_key = GROQ_API_KEY
        api_url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        # Keep the request small: the first message plus the latest ones, each truncated
        messages = conversation if len(conversation) <= 7 else [conversation[0]] + conversation[-6:]
        messages = [{**m, "content": str(m.get("content", ""))[:6000]} for m in messages]

        data = {
            "model": GROQ_CHAT_MODEL,
            "messages": messages,
            "max_tokens": 2000,
            "reasoning_effort": "low",
            "temperature": 0.7
        }

        try:
            response = self._groq_post(api_url, headers, data)
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                print(f"Error: {response.status_code}, {response.text}")
                return None
        except Exception as e:
            print(f"Request failed: {e}")
            return None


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
        if answer is None:
            return 1
        conversation.append({"role": "assistant", "content": answer})
        print(answer)


if __name__ == "__main__":
    main()

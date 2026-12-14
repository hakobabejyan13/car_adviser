import gradio as gr
import sys
import os
import json
from typing import List, Tuple
import time
import datetime

# Add the current directory to the path so we can import car_adviser_hybrid
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from car_adviser_hybrid import CarAdviserHybrid

class CarAdviserGradioInterface:
    """
    Gradio-based chat interface for the hybrid car adviser system.
    """
    
    def __init__(self):
        """Initialize the Gradio interface."""
        self.adviser = None
        self.start_prompt = [{"role": "system", "content": """You are a car advisor for a database of used-car listings (year, brand, model, price, mileage, body style, engine, gearbox, color, condition and a link for each car).

        What you can do:
        - Find cars in that database: the user asks for them with a brand, model, price, color, gearbox, engine or body style, and the listings are shown to them.
        - Explain the shown listings and answer general car questions (body types, engines, what to check when buying a used car).

        What you cannot do: see live prices, incentives, financing or dealer information, book test drives, or calculate ownership costs. Do not offer these.

        Rules:
        1. Talk about a specific car only using the listing data shown in the conversation. Never invent details that are not in the listing (seller type, service history, repairs, equipment, engine layout).
        2. If something is not in the data, say so plainly. When asked why a car is cheap or expensive, point to the facts in the listing (age, mileage, condition) and say the listing does not give more. A very low price can also be a mistake or an unusual listing, worth checking with the seller.
        3. Be concise and use plain language. Use the listing links when you refer to a car.
        4. Reply in the language the user writes in.
        """}]
        self.conversation_history = list(self.start_prompt)
        self.is_initialized = False
        self.last_search_was_car = False
        
    def initialize_system(self):
        """Initialize the car adviser system."""
        if not self.is_initialized:
            print("Initializing Hybrid Car Adviser System...")
            self.adviser = CarAdviserHybrid()
            self.adviser.load_data()
            self.is_initialized = True
            print("System initialized successfully!")
            return "✅ System initialized successfully! You can now start chatting."
        else:
            return "✅ System is already initialized!"
    
    def reset_conversation(self):
        """Reset the conversation history."""
        self.conversation_history = list(self.start_prompt)
        if self.adviser:
            self.adviser.last_constraints = {}
        return "🔄 Conversation reset successfully!"
    
    def get_system_stats(self):
        """Get system statistics."""
        if not self.is_initialized:
            return "❌ System not initialized. Please initialize first."
        
        stats = self.adviser.get_graph_statistics()
        stats_text = "📊 **System Statistics:**\n\n"
        for key, value in stats.items():
            stats_text += f"• **{key.replace('_', ' ').title()}**: {value}\n"
        
        return stats_text
    
    def chat_with_adviser(self, message: str, history: List[dict]) -> str:
        """
        Main chat function that processes user messages and returns responses.
        
        Args:
            message: User's input message
            history: Chat history from Gradio
            
        Returns:
            Response string
        """
        if not self.is_initialized:
            return "❌ Please initialize the system first by clicking the 'Initialize System' button."
        
        if not message.strip():
            return "Please enter a message."
        
        try:
            # Classify the query
            query_type = self.adviser.query_classifier(message)
            self.last_search_was_car = query_type != 'GENERAL_QUERY'
            
            if query_type == 'GENERAL_QUERY':
                # Handle general queries
                response = self._handle_general_query(message)
            else:
                # Handle car-related queries with hybrid recommendations
                response = self._handle_car_query(message)

            self.conversation_history.append({"role": "assistant", "content": response})
            return response
            
        except Exception as e:
            error_response = f"❌ An error occurred: {str(e)}"
            return error_response
    
    def _handle_general_query(self, message: str) -> str:
        """Handle general (non-car) queries."""
        # conversation = [
        #     {"role": "system", "content": "You are a helpful assistant."},
        #     {"role": "user", "content": message}
        # ]
        self.conversation_history.append({"role": "user", "content": message})
        
        response = self.adviser.request_to_gemma(self.conversation_history)
        if response and response != "nan":
            return response
        else:
            return "I'm sorry, I couldn't process your request. Please try again."
    
    def _handle_car_query(self, message: str) -> str:
        """Handle car-related queries with hybrid recommendations."""
        # Get hybrid recommendations
        self.conversation_history.append({"role": "user", "content": message})
        recommendations = self.adviser.get_hybrid_recommendations(message)
        
        filters = self.adviser.describe_constraints()

        if not recommendations:
            no_match = "I couldn't find any cars matching your criteria. Please try a different search."
            return f"{no_match}\n\n🔎 *Filters applied: {filters}*" if filters else no_match

        # Format recommendations
        response = f"🚗 **Car Recommendations for: '{message}'**\n\n"
        if filters:
            response += f"🔎 *Filters applied: {filters}*\n\n"

        for i, (url, text, score) in enumerate(recommendations, 1):
            # Extract key attributes for display
            attributes = self.adviser._extract_car_attributes(text)

            response += f"**{i}. Score: {score:.3f}**\n"

            # Display key attributes
            if 'brand' in attributes:
                response += f"   🏷️ **Brand**: {attributes['brand']}\n"
            if 'model' in attributes:
                response += f"   🚙 **Model**: {attributes['model']}\n"
            if 'year' in attributes:
                response += f"   📅 **Year**: {attributes['year']}\n"
            if 'price' in attributes:
                response += f"   💰 **Price**: ${attributes['price']:,.0f}\n"
            if 'body_style' in attributes:
                response += f"   🚗 **Body Style**: {attributes['body_style']}\n"
            if 'engine_type' in attributes:
                response += f"   ⚡ **Engine**: {attributes['engine_type']}\n"

            response += f"   🔗 **Link**: [View Details]({url})\n"
            response += f"   📝 **Description**: {text[:150]}...\n\n"
        return response
    
    def get_similar_cars(self, car_text: str) -> str:
        """Find similar cars based on a car description."""
        if not self.is_initialized:
            return "❌ Please initialize the system first."
        
        if not car_text.strip():
            return "Please provide a car description."
        
        try:
            # Find the car in our dataset
            car_found = False
            for i, text in enumerate(self.adviser.car_data['texts']):
                if car_text.lower() in text.lower():
                    car_id = f"car_{i}"
                    similar_cars = self.adviser.get_similar_cars(car_id, top_k=5)
                    car_found = True
                    break
            
            if not car_found:
                return "❌ Car not found in our database. Please try a different description."
            
            response = f"🔍 **Similar Cars to: '{car_text[:50]}...'**\n\n"
            
            for i, (url, text, score) in enumerate(similar_cars, 1):
                attributes = self.adviser._extract_car_attributes(text)
                
                response += f"**{i}. Similarity Score: {score:.3f}**\n"
                if 'brand' in attributes:
                    response += f"   🏷️ **Brand**: {attributes['brand']}\n"
                if 'model' in attributes:
                    response += f"   🚙 **Model**: {attributes['model']}\n"
                if 'price' in attributes:
                    response += f"   💰 **Price**: ${attributes['price']:,.0f}\n"
                response += f"   🔗 **Link**: [View Details]({url})\n\n"
            
            return response
            
        except Exception as e:
            return f"❌ Error finding similar cars: {str(e)}"
    
    NO_PRICE_LIMIT = 200000   # slider maximum means "no limit"
    NO_YEAR_LIMIT = 1990      # slider minimum means "no limit"
    MAX_YEAR = datetime.date.today().year + 1

    def search_by_attributes(self, brand: str, body_style: str, max_price: float, min_year: int) -> str:
        """Search cars by the Advanced Search form (real filters, not just a text query)."""
        if not self.is_initialized:
            return "❌ Please initialize the system first."

        try:
            constraints = {}
            if brand:
                constraints['brand'] = brand
            if body_style:
                constraints['body_style'] = {body_style.lower()}
            if max_price and max_price < self.NO_PRICE_LIMIT:
                constraints['max_price'] = float(max_price)
            if min_year and min_year > self.NO_YEAR_LIMIT:
                constraints['min_year'] = int(min_year)

            if not constraints:
                return "Please specify at least one search criteria."

            query = " ".join(part for part in (brand, body_style) if part) or "car"
            query_attributes = {k: v for k, v in (('brand', brand), ('body_style', body_style)) if v}
            recommendations = self.adviser.search_by_constraints(query, constraints, query_attributes)
            filters = self.adviser.describe_constraints(constraints)

            if not recommendations:
                return f"No cars found matching your criteria.\n\n🔎 *Filters applied: {filters}*"

            response = f"🔍 **Search Results**\n\n🔎 *Filters applied: {filters}*\n\n"

            for i, (url, text, score) in enumerate(recommendations, 1):
                attributes = self.adviser._extract_car_attributes(text)
                response += f"**{i}. Score: {score:.3f}**\n"
                if 'brand' in attributes:
                    response += f"   🏷️ **Brand**: {attributes['brand']}\n"
                if 'model' in attributes:
                    response += f"   🚙 **Model**: {attributes['model']}\n"
                if 'year' in attributes:
                    response += f"   📅 **Year**: {attributes['year']}\n"
                if 'price' in attributes:
                    response += f"   💰 **Price**: ${attributes['price']:,.0f}\n"
                if 'body_style' in attributes:
                    response += f"   🚗 **Body Style**: {attributes['body_style']}\n"
                response += f"   🔗 **Link**: [View Details]({url})\n\n"

            return response

        except Exception as e:
            return f"❌ Error in attribute search: {str(e)}"

    def panel_from_filters(self) -> list:
        """Advanced Search form values that mirror the filters of the last chat search.

        Returns [brand, body_style, max_price, min_year]; "no change" updates if the last
        message wasn't a car search."""
        if not self.adviser or not self.last_search_was_car:
            return [gr.update()] * 4
        c = self.adviser.__dict__.get('last_constraints') or {}
        body = next(iter(sorted(c.get('body_style', []))), None)
        body = {'suv': 'SUV'}.get(body, body.title() if body else None)
        return [
            c.get('brand'),
            body,
            min(c.get('max_price', self.NO_PRICE_LIMIT), self.NO_PRICE_LIMIT),
            min(max(c.get('min_year', self.NO_YEAR_LIMIT), self.NO_YEAR_LIMIT), self.MAX_YEAR),
        ]


def create_gradio_interface():
    """Create and configure the Gradio interface."""
    interface = CarAdviserGradioInterface()
    
    # Custom CSS for better styling
    css = """
    .gradio-container {
        max-width: 1200px !important;
    }
    .chat-container {
        border-radius: 10px;
        border: 1px solid #e0e0e0;
    }
    .stats-container {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    """
    
    with gr.Blocks(css=css, title="Hybrid Car Adviser", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🚗 Hybrid Car Adviser System")
        gr.Markdown("### Intelligent car recommendations using Graph + Vector similarity")
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 🛠️ System Controls")
                
                init_btn = gr.Button("🚀 Initialize System", variant="primary")
                init_output = gr.Textbox(label="Initialization Status", interactive=False)
                
                reset_btn = gr.Button("🔄 Reset Conversation")
                reset_output = gr.Textbox(label="Reset Status", interactive=False)
                
                stats_btn = gr.Button("📊 Show System Stats")
                stats_output = gr.Markdown(label="System Statistics")
                
                gr.Markdown("---")
                gr.Markdown("### 🔍 Advanced Search")
                
                with gr.Group():
                    gr.Markdown("**Search by Attributes:**")
                    brand_input = gr.Dropdown(
                        choices=["BMW", "Mercedes", "Audi", "Toyota", "Honda", "Ford", "Chevrolet", "Nissan", "Volkswagen", "Hyundai", "Kia"],
                        label="Brand",
                        allow_custom_value=True
                    )
                    body_style_input = gr.Dropdown(
                        choices=["Sedan", "SUV", "Hatchback", "Wagon", "Coupe", "Convertible", "Truck", "Van"],
                        label="Body Style",
                        allow_custom_value=True
                    )
                    max_price_input = gr.Slider(minimum=0, maximum=200000, step=500, value=200000, label="Max Price ($) - 200000 = no limit")
                    min_year_input = gr.Slider(minimum=interface.NO_YEAR_LIMIT, maximum=interface.MAX_YEAR, step=1, value=1990, label="Min Year - 1990 = no limit")
                    
                    attr_search_btn = gr.Button("🔍 Search by Attributes")
                    attr_search_output = gr.Markdown(label="Attribute Search Results")
                
                gr.Markdown("---")
                gr.Markdown("### 🔗 Find Similar Cars")
                
                similar_car_input = gr.Textbox(label="Enter car description to find similar cars")
                similar_car_btn = gr.Button("🔍 Find Similar")
                similar_car_output = gr.Markdown(label="Similar Cars")
            
            with gr.Column(scale=2):
                gr.Markdown("### 💬 Chat Interface")
                gr.Markdown("Ask me about cars, get recommendations, or just chat!")
                
                chatbot = gr.Chatbot(
                    height=600,
                    show_label=False,
                    container=True,
                    type="messages"
                )
                
                msg = gr.Textbox(
                    label="Type your message here...",
                    placeholder="e.g., 'I want a BMW X5 under $60,000' or 'Show me electric cars'",
                    lines=1,
                    max_lines=1
                )
                
                with gr.Row():
                    clear_btn = gr.Button("🗑️ Clear Chat")
                    submit_btn = gr.Button("📤 Send", variant="primary")
        
        # Event handlers
        init_btn.click(
            fn=interface.initialize_system,
            outputs=init_output
        )
        
        def reset_all():
            status = interface.reset_conversation()
            return status, None, None, interface.NO_PRICE_LIMIT, interface.NO_YEAR_LIMIT

        reset_btn.click(
            fn=reset_all,
            outputs=[reset_output, brand_input, body_style_input, max_price_input, min_year_input]
        )
        
        stats_btn.click(
            fn=interface.get_system_stats,
            outputs=stats_output
        )
        
        attr_search_btn.click(
            fn=interface.search_by_attributes,
            inputs=[brand_input, body_style_input, max_price_input, min_year_input],
            outputs=attr_search_output
        )
        
        similar_car_btn.click(
            fn=interface.get_similar_cars,
            inputs=similar_car_input,
            outputs=similar_car_output
        )
        
        # Chat functionality
        def chat_with_bot(message, history):
            if not message.strip():
                return [history] + [gr.update()] * 4
            
            # Get response from the adviser
            response = interface.chat_with_adviser(message, history)
            
            # Add the message and response to history in the correct format
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": response})
            return [history] + interface.panel_from_filters()
        
        msg.submit(
            fn=chat_with_bot,
            inputs=[msg, chatbot],
            outputs=[chatbot, brand_input, body_style_input, max_price_input, min_year_input],
            queue=False
        ).then(
            fn=lambda: "",
            outputs=msg
        )
        
        submit_btn.click(
            fn=chat_with_bot,
            inputs=[msg, chatbot],
            outputs=[chatbot, brand_input, body_style_input, max_price_input, min_year_input],
            queue=False
        ).then(
            fn=lambda: "",
            outputs=msg
        )
        
        clear_btn.click(
            fn=lambda: ([], ""),
            outputs=[chatbot, msg]
        )
        
        # Footer
        gr.Markdown("---")
        gr.Markdown("""
        ### 🚀 Features
        - **Hybrid Recommendations**: Combines semantic search with graph-based relationships
        - **Smart Query Classification**: Automatically detects car-related vs general queries
        - **Attribute-based Search**: Filter by brand, body style, price, and year
        - **Similar Car Finder**: Find cars similar to any description
        - **Real-time Chat**: Interactive conversation with AI-powered advice
        
        ### 🔧 Technical Details
        - **Vector Similarity**: Uses sentence transformers for semantic understanding
        - **Knowledge Graph**: Connects cars and attributes for relationship-based search
        - **Hybrid Scoring**: Combines vector (30%) and graph (70%) scores for optimal results
        - **Real-time Processing**: Fast response times with intelligent caching
        """)
    
    return demo


if __name__ == "__main__":
    # Create and launch the interface
    demo = create_gradio_interface()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,  # True creates a public gradio.live link that uses your Groq key
        show_error=True,
        debug=True
    )

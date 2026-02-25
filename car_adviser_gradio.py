import gradio as gr
import sys
import os
import json
from typing import List, Tuple
import time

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
        self.start_prompt = [{"role": "system", "content": "You are a car advisor."},
        {"role": "user", "content": """You are an expert car advisor. Your goal is to analyze a user's car request and evaluate the list of provided vehicles against that request.
        Instructions for your response:

        1. Start with a brief, friendly acknowledgment of the user's question.
        2. Give **factual, actionable advice** relevant to their query.
        3. Break down complex steps into simple explanations or numbered/bulleted lists.
        4. Avoid overly technical jargon unless the user shows technical knowledge.
        5. Give links from given car information.
        6. End by offering to help with follow-up questions or more detailed advice.
        """}]
        self.conversation_history = self.start_prompt
        self.is_initialized = False
        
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
        self.conversation_history = self.start_prompt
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
        recommendations = self.adviser.get_hybrid_recommendations(message, top_k=20)
        
        if not recommendations:
            return "I couldn't find any cars matching your criteria. Please try a different search."
        
        # Format recommendations
        response = f"🚗 **Car Recommendations for: '{message}'**\n\n"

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
        # Add AI-generated advice
#         conversation = [
#             {"role": "system", "content": "You are an expert car advisor."},
#             {"role": "user", "content": f"""Analyze this car request: "{message}"
#
# Here are the top recommendations:
# {response}
#
# Please provide brief, actionable advice about these recommendations."""}
#         ]
        prompt = f"""
                        The user's request is: "{message}"

                        Here are the vehicle listings to evaluate (ranked by hybrid similarity):
                        {recommendations}
                        """
        self.conversation_history.append({"role": "user", "content": prompt})
        
        ai_advice = self.adviser.request_to_gemma(self.conversation_history)
        # if ai_advice and ai_advice != "nan":
        #     response = f"**💡 Expert Advice:**\n{ai_advice}\n\n"
        
        # response += "---\n*Powered by Hybrid Graph-Vector Recommendation System*"
        
        return ai_advice
    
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
    
    def search_by_attributes(self, brand: str, body_style: str, max_price: float, min_year: int) -> str:
        """Search cars by specific attributes."""
        if not self.is_initialized:
            return "❌ Please initialize the system first."
        
        try:
            # Build query attributes
            query_attrs = {}
            if brand:
                query_attrs['brand'] = brand
            if body_style:
                query_attrs['body_style'] = body_style
            
            # Create a query string
            query_parts = []
            if brand:
                query_parts.append(brand)
            if body_style:
                query_parts.append(body_style)
            if max_price:
                query_parts.append(f"under ${max_price:,.0f}")
            if min_year:
                query_parts.append(f"from {min_year}")
            
            query = " ".join(query_parts)
            
            if not query:
                return "Please specify at least one search criteria."
            
            # Get recommendations
            recommendations = self.adviser.get_hybrid_recommendations(query, top_k=10)
            
            if not recommendations:
                return "No cars found matching your criteria."
            
            response = f"🔍 **Search Results for: {query}**\n\n"
            
            for i, (url, text, score) in enumerate(recommendations, 1):
                attributes = self.adviser._extract_car_attributes(text)
                
                # Filter by price and year if specified
                if max_price and 'price' in attributes:
                    if attributes['price'] > max_price:
                        continue
                if min_year and 'year' in attributes:
                    if attributes['year'] < min_year:
                        continue
                
                response += f"**{i}. Score: {score:.3f}**\n"
                if 'brand' in attributes:
                    response += f"   🏷️ **Brand**: {attributes['brand']}\n"
                if 'model' in attributes:
                    response += f"   🚙 **Model**: {attributes['model']}\n"
                if 'year' in attributes:
                    response += f"   📅 **Year**: {attributes['year']}\n"
                if 'price' in attributes:
                    response += f"   💰 **Price**: ${attributes['price']:,.0f}\n"
                response += f"   🔗 **Link**: [View Details]({url})\n\n"
            
            return response
            
        except Exception as e:
            return f"❌ Error in attribute search: {str(e)}"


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
                    max_price_input = gr.Slider(minimum=0, maximum=200000, step=5000, value=100000, label="Max Price ($)")
                    min_year_input = gr.Slider(minimum=1990, maximum=2024, step=1, value=2015, label="Min Year")
                    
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
                    bubble_full_width=False,
                    avatar_images=["👤", "🤖"],
                    type="messages"
                )
                
                msg = gr.Textbox(
                    label="Type your message here...",
                    placeholder="e.g., 'I want a BMW X5 under $60,000' or 'Show me electric cars'",
                    lines=2
                )
                
                with gr.Row():
                    clear_btn = gr.Button("🗑️ Clear Chat")
                    submit_btn = gr.Button("📤 Send", variant="primary")
        
        # Event handlers
        init_btn.click(
            fn=interface.initialize_system,
            outputs=init_output
        )
        
        reset_btn.click(
            fn=interface.reset_conversation,
            outputs=reset_output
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
                return history
            
            # Get response from the adviser
            response = interface.chat_with_adviser(message, history)
            
            # Add the message and response to history in the correct format
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": response})
            return history
        
        msg.submit(
            fn=chat_with_bot,
            inputs=[msg, chatbot],
            outputs=chatbot,
            queue=False
        ).then(
            fn=lambda: "",
            outputs=msg
        )
        
        submit_btn.click(
            fn=chat_with_bot,
            inputs=[msg, chatbot],
            outputs=chatbot,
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
        share=True,
        show_error=True,
        debug=True
    )

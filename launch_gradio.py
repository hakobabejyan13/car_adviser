#!/usr/bin/env python3
"""
Launcher script for the Hybrid Car Adviser Gradio Interface
"""

import subprocess
import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def check_dependencies():
    """Check if required dependencies are installed."""
    required_packages = [
        'gradio',
        'networkx', 
        'matplotlib',
        'numpy',
        'sklearn',
        'sentence_transformers',
        'requests',
        'torch',
        'transformers',
        'dotenv'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 Install missing packages with:")
        print("   pip install -r requirements.txt")
        return False
    
    print("✅ All required packages are installed!")
    return True

def check_data_files():
    """Check if required data files exist."""
    required_files = [
        'embeddings.npy',
        'texts.pkl',
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if not os.path.exists(os.path.join(BASE_DIR, file_path)):
            missing_files.append(file_path)
    
    if missing_files:
        print("❌ Missing required data files:")
        for file_path in missing_files:
            print(f"   - {file_path}")
        print("\n📁 Make sure all data files are in the current directory.")
        return False
    
    print("✅ All required data files are present!")
    if not os.path.isfile(os.path.join(BASE_DIR, 'saved_model', 'saved_model', 'model.safetensors')):
        print("ℹ️  Local model not found - it will be downloaded from Hugging Face on first start.")
    if not os.environ.get('GROQ_API_KEY') and not os.path.exists(os.path.join(BASE_DIR, '.env')):
        print("⚠️  No .env file found - copy .env.example to .env and put your Groq API key there.")
    return True

def main():
    """Main launcher function."""
    print("🚗 Hybrid Car Adviser - Gradio Interface Launcher")
    print("=" * 50)
    
    # Check dependencies
    print("\n🔍 Checking dependencies...")
    if not check_dependencies():
        return 1
    
    # Check data files
    print("\n📁 Checking data files...")
    if not check_data_files():
        return 1
    
    print("\n🚀 Starting Gradio interface...")
    print("📝 Instructions:")
    print("   1. The interface will open in your web browser")
    print("   2. Click 'Initialize System' to load the car adviser")
    print("   3. Start chatting or use the advanced search features")
    print("   4. Press Ctrl+C to stop the server")
    
    try:
        # Launch the Gradio interface
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "car_adviser_gradio.py")])
    except KeyboardInterrupt:
        print("\n👋 Interface stopped by user.")
    except Exception as e:
        print(f"\n❌ Error launching interface: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

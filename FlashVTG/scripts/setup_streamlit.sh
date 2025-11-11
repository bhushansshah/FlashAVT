#!/bin/bash

# Quick setup script for Streamlit Video Grounding App

echo "🎬 Setting up Streamlit Video Grounding App..."
echo ""

# Check if we're in the right directory
if [ ! -f "streamlit_app.py" ]; then
    echo "❌ Error: streamlit_app.py not found. Please run this from the FlashAVT directory."
    exit 1
fi

echo "📦 Installing Streamlit..."
pip install streamlit

echo ""
echo "✅ Setup complete!"
echo ""
echo "🚀 To run the app, execute:"
echo "   streamlit run streamlit_app.py"
echo ""
echo "📖 For more details, see STREAMLIT_SETUP.md"

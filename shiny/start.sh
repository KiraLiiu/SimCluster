#!/bin/bash
# File: clustering/shiny/start.sh
# Quick start script for the clustering visualizer

echo "======================================"
echo "🚀 Starting Clustering Visualizer"
echo "======================================"

# Check if we're in the shiny directory
if [ ! -d "api" ] || [ ! -d "frontend" ]; then
    echo "❌ Error: Please run this script from the clustering/shiny directory"
    echo "   cd clustering/shiny"
    echo "   ./start.sh"
    exit 1
fi

# Function to cleanup on exit
cleanup() {
    echo ""
    echo "🛑 Stopping servers..."
    kill $BACKEND_PID $FRONTEND_PID 2>/dev/null
    exit 0
}

trap cleanup SIGINT SIGTERM

# Check if Python backend dependencies are installed
echo "📦 Checking Python dependencies..."
python3 -c "import flask, flask_cors" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  Installing required Python packages..."
    pip install flask flask-cors pyyaml
fi

# Check if port 5001 is available
echo "🔍 Checking if port 5001 is available..."
if lsof -Pi :5001 -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "⚠️  Port 5001 is already in use. Attempting to free it..."
    lsof -ti:5001 | xargs kill -9 2>/dev/null
    sleep 1
fi

# Start backend
echo ""
echo "📡 Starting Backend API (http://localhost:5001)..."
cd api
python3 server.py > ../backend.log 2>&1 &
BACKEND_PID=$!
cd ..

# Wait for backend to start
echo "⏳ Waiting for backend to start..."
for i in {1..10}; do
    sleep 1
    if curl -s http://localhost:5001/api/health > /dev/null 2>&1; then
        echo "✅ Backend is running!"
        break
    fi
    if [ $i -eq 10 ]; then
        echo "❌ Backend failed to start. Check backend.log for errors:"
        tail -20 backend.log
        kill $BACKEND_PID 2>/dev/null
        exit 1
    fi
done

# Check if Node.js is installed
if ! command -v npm &> /dev/null; then
    echo "❌ Error: Node.js/npm is not installed"
    echo "   Please install Node.js from: https://nodejs.org"
    kill $BACKEND_PID 2>/dev/null
    exit 1
fi

# Check if frontend dependencies are installed
if [ ! -d "frontend/node_modules" ]; then
    echo "📦 Installing frontend dependencies (this may take a few minutes)..."
    cd frontend
    npm install
    cd ..
fi

# Start frontend
echo ""
echo "🎨 Starting Frontend (http://localhost:3000)..."
cd frontend
npm start > ../frontend.log 2>&1 &
FRONTEND_PID=$!
cd ..

echo ""
echo "======================================"
echo "✅ App Started Successfully!"
echo "======================================"
echo ""
echo "📱 Frontend: http://localhost:3000"
echo "📡 Backend:  http://localhost:5001"
echo ""
echo "📝 Logs:"
echo "   Backend:  tail -f shiny/backend.log"
echo "   Frontend: tail -f shiny/frontend.log"
echo ""
echo "💡 Note: Using port 5001 for backend"
echo "   (port 5000 often used by macOS AirPlay)"
echo ""
echo "Press Ctrl+C to stop both servers"
echo "======================================"

# Wait for processes
wait
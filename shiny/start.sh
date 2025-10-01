#!/bin/bash
# File: clustering/shiny/start.sh
# Quick start script for the clustering visualizer

echo "======================================"
echo "🚀 Starting Clustering Visualizer"
echo "======================================"

# Check if we're in the shiny directory
if [ ! -d "api" ] || [ ! -d "frontend" ]; then
    echo "❌ Error: Please run this script from the clustering/shiny directory"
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

# Start backend
echo ""
echo "📡 Starting Backend API (http://localhost:5000)..."
cd api
python server.py > ../backend.log 2>&1 &
BACKEND_PID=$!
cd ..

# Wait for backend to start
echo "⏳ Waiting for backend to start..."
sleep 3

# Check if backend is running
if ! curl -s http://localhost:5000/api/health > /dev/null; then
    echo "❌ Backend failed to start. Check backend.log for errors."
    kill $BACKEND_PID 2>/dev/null
    exit 1
fi

echo "✅ Backend is running!"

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
echo "📡 Backend:  http://localhost:5000"
echo ""
echo "📝 Logs:"
echo "   Backend:  tail -f shiny/backend.log"
echo "   Frontend: tail -f shiny/frontend.log"
echo ""
echo "Press Ctrl+C to stop both servers"
echo "======================================"

# Wait for processes
wait